from __future__ import annotations

import re
from decimal import Decimal
from functools import partial
from collections.abc import Callable

from utils.verify import VerifyResult, extract_boxed_answer, verify_gsm8k, verify_math


Verifier = Callable[[str, str], VerifyResult]


def _extract_complete_boxed_answers(text: str) -> list[str]:
    answers = []
    start = 0
    while (pos := text.find("\\boxed{", start)) >= 0:
        depth = 1
        end = pos + len("\\boxed{")
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth == 0:
            answers.append(text[pos + len("\\boxed{") : end - 1])
        start = end
    return answers


def final_channel(completion: str) -> str:
    _, close, final = completion.rpartition('</think>')
    return final if close and '<think>' not in final else ''


_SCALAR = re.compile(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:[eE]([+-]?\d{1,3})|(?:\\times|\\cdot|×)10\^(?:\{([+-]?\d{1,3})\}|([+-]?\d{1,3})))?')


def _scalar(text: str) -> Decimal | None:
    text = text.strip(' $\n').replace('−', '-').replace(r'\,', '').replace(' ', '')
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?', text):
        text = text.replace(',', '')
    m = _SCALAR.fullmatch(text)
    return Decimal(m[1] + 'e' + (m[2] or m[3] or m[4] or '0')) if m else None


def _literal(text: str) -> str:
    return re.sub(r'\s+', '', text.replace('$', '').replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac').replace(r'\left', '').replace(r'\right', ''))


def _grade_box(pred: str, solution: str) -> VerifyResult:
    gold = extract_boxed_answer(solution) or solution
    value, expected = _scalar(pred), _scalar(gold)
    if value is not None and expected is not None:
        ok = value == expected
        return VerifyResult(float(ok), ok, pred)
    if _literal(pred) and _literal(pred) == _literal(gold):
        return VerifyResult(1., True, pred)
    return verify_math(r'\boxed{' + pred + '}', solution)


def verify_boxed_math(completion: str, solution: str) -> VerifyResult:
    answers = _extract_complete_boxed_answers(final_channel(completion))
    if not answers:
        return VerifyResult(0., False, None)
    result = _grade_box(answers[-1], solution)
    if not result.acc and len(answers) > 1:
        combined = _grade_box(', '.join(answers), solution)
        if combined.acc:
            return combined
    return result


def _verify_minerva(completion: str, solution: str, *, index: int) -> VerifyResult:
    from evaluate.minerva import matches

    final = final_channel(completion)
    start = final.rfind(r'\boxed{')
    pred = extract_boxed_answer(final[start:]) if start >= 0 else None
    if pred is None or not pred.strip():
        return VerifyResult(0., False, None)
    pred = pred.strip()
    if matches(index, solution, pred):
        return VerifyResult(1., True, pred)
    return verify_math(r'\boxed{' + pred + '}', solution)


def _verify_choice(completion: str, solution: str) -> VerifyResult:
    final = final_channel(completion)
    boxed = extract_boxed_answer(final) or ''
    letter = re.search(r'(?<![a-zA-Z])([A-E])(?![a-zA-Z])', boxed)
    if not letter and re.fullmatch(r'[a-e]', boxed.strip()):
        pred = boxed.strip().upper()
    elif letter:
        pred = letter[1]
    else:
        markers = re.findall(r'(?i:\b(?:answer|choice)\s+(?:is\s+)|\b(?:answer|choice)\s*:\s*)\s*\(?([A-E])\b', final)
        pred = markers[-1] if markers else None
    ok = pred == solution.strip().upper()
    return VerifyResult(float(ok), ok, pred)


def _verify_gsm8k(completion: str, solution: str) -> VerifyResult:
    final = final_channel(completion)
    return verify_gsm8k(final, solution) if final.strip() else VerifyResult(0., False, None)


def select_verifier(dataset_name: str, index: int | None = None) -> Verifier:
    key = dataset_name.lower().replace('_', '-')
    if key in {'gpqa', 'lsat'}:
        return _verify_choice
    if key == 'minerva':
        if index is None:
            raise ValueError('Minerva grading requires the problem index')
        return partial(_verify_minerva, index=index)
    if key == 'gsm8k':
        return _verify_gsm8k
    return verify_boxed_math


def pass_at_k(correct: list[bool], k: int) -> float:
    if not correct:
        return 0.0
    return 1.0 if any(correct[: min(k, len(correct))]) else 0.0
