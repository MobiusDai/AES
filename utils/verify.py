# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from verl.utils.reward_score.

from __future__ import annotations

import multiprocessing
import re
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Optional

try:
    from math_verify.errors import TimeoutException
except ImportError:

    class TimeoutException(Exception):
        pass


_SOLUTION_CLIP_CHARS = 300
_MATH_VERIFY_POOL = None
_MATH_VERIFY_POOL_LOCK = threading.Lock()


@dataclass(frozen=True)
class VerifyResult:
    score: float
    acc: bool
    pred: Optional[str] = None


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed{")
    if idx < 0:
        idx = string.rfind("\\fbox{")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def remove_boxed(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    for left in ("\\boxed{", "\\fbox{"):
        if s.startswith(left) and s.endswith("}"):
            return s[len(left) : -1]
    return None


def extract_boxed_answer(text: str) -> Optional[str]:
    return remove_boxed(last_boxed_only_string(str(text)))


def normalize_final_answer(final_answer: str) -> str:
    final_answer = str(final_answer).strip().split("=")[-1]

    substitutions = [
        ("an ", ""),
        ("a ", ""),
        (".$", "$"),
        ("\\$", ""),
        (r"\ ", ""),
        (" ", ""),
        ("mbox", "text"),
        (",\\text{and}", ","),
        ("\\text{and}", ","),
        ("\\text{m}", "\\text{}"),
    ]
    removed_expressions = [
        "square",
        "ways",
        "integers",
        "dollars",
        "mph",
        "inches",
        "hours",
        "km",
        "units",
        "\\ldots",
        "points",
        "feet",
        "minutes",
        "digits",
        "cents",
        "degrees",
        "cm",
        "gm",
        "pounds",
        "meters",
        "meals",
        "edges",
        "students",
        "childrentickets",
        "multiples",
        "\\text{s}",
        "\\text{.}",
        "\\text{\ns}",
        "\\text{}^2",
        "\\text{}^3",
        "\\text{\n}",
        "\\text{}",
        r"\mathrm{th}",
        r"^\circ",
        r"^{\circ}",
        r"\;",
        r",\!",
        "{,}",
        '"',
        "\\dots",
    ]

    for before, after in substitutions:
        final_answer = final_answer.replace(before, after)
    for expr in removed_expressions:
        final_answer = final_answer.replace(expr, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", r"$\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(frac)([^{])(.)", r"frac{\2}{\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", r"sqrt{\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer.strip()


def _extract_gsm_ground_truth(solution_str: str, method: str = "strict") -> Optional[str]:
    assert method in {"strict", "flexible"}
    solution_str = str(solution_str)[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        matches = re.findall(r"#### (\-?[0-9\.\,]+)", solution_str)
        if not matches:
            return None
        return matches[-1].replace(",", "").replace("$", "")

    matches = re.findall(r"(\-?[0-9\.\,]+)", solution_str)
    for final_answer in reversed(matches):
        if final_answer not in {"", "."}:
            return final_answer
    return None


def _get_math_verify_pool():
    global _MATH_VERIFY_POOL
    if _MATH_VERIFY_POOL is None:
        with _MATH_VERIFY_POOL_LOCK:
            if _MATH_VERIFY_POOL is None:
                _MATH_VERIFY_POOL = ProcessPoolExecutor(
                    max_workers=4,
                    mp_context=multiprocessing.get_context("spawn"),
                )
    return _MATH_VERIFY_POOL


def _verify_math_in_subprocess(ground_truth_boxed: str, model_output: str) -> float:
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())

    extracted_gold = parse(ground_truth_boxed, gold_targets)
    extracted_pred = parse(model_output, pred_targets)
    if extracted_gold and extracted_pred:
        return max(1.0 if any(verify(g, p) for g in extracted_gold) else 0.0 for p in extracted_pred)
    return 0.0


def _compute_math_verify_score(model_output: str, ground_truth: str, timeout: float = 30.0) -> Optional[float]:
    ground_truth = extract_boxed_answer(ground_truth) if "\\boxed" in ground_truth else ground_truth
    ground_truth_boxed = "\\boxed{" + str(ground_truth) + "}"
    try:
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        if main_file in {None, "<stdin>"}:
            return _verify_math_in_subprocess(ground_truth_boxed, str(model_output))

        future = _get_math_verify_pool().submit(_verify_math_in_subprocess, ground_truth_boxed, str(model_output))
        return future.result(timeout=timeout)
    except (FuturesTimeoutError, TimeoutException):
        return 0.0
    except (ImportError, ModuleNotFoundError):
        return None
    except Exception as exc:
        try:
            return _verify_math_in_subprocess(ground_truth_boxed, str(model_output))
        except Exception:
            print(f"Error in math_verify compute_score: {exc}")
            return None


def _compute_local_math_score(model_output: str, ground_truth: str) -> VerifyResult:
    ground_truth = str(ground_truth)
    if "\\boxed" in ground_truth:
        ground_truth = extract_boxed_answer(ground_truth) or ground_truth

    pred = extract_boxed_answer(model_output)
    if pred is None:
        return VerifyResult(score=0.0, acc=False, pred=None)

    try:
        from utils.metric_utils import grade_answer_mathd, grade_answer_sympy

        is_correct = grade_answer_mathd(pred, ground_truth) or grade_answer_sympy(pred, ground_truth)
    except ModuleNotFoundError:
        is_correct = normalize_final_answer(pred) == normalize_final_answer(ground_truth)

    return VerifyResult(score=1.0 if is_correct else 0.0, acc=is_correct, pred=pred)


def verify_math(
    model_output: str,
    ground_truth: str,
    *,
    use_math_verify: bool = True,
    timeout: float = 30.0,
) -> VerifyResult:
    if use_math_verify:
        score = _compute_math_verify_score(model_output, ground_truth, timeout=timeout)
        if score is not None:
            return VerifyResult(score=float(score), acc=bool(score), pred=extract_boxed_answer(model_output))

    return _compute_local_math_score(model_output, ground_truth)


def verify_gsm8k(model_output: str, ground_truth: str) -> VerifyResult:
    ground_truth_answer = _extract_gsm_ground_truth(ground_truth)
    if ground_truth_answer is None:
        ground_truth_answer = str(ground_truth)

    result = verify_math(model_output, ground_truth_answer)
    if result.pred is not None:
        return result

    pred = _extract_gsm_ground_truth(model_output, method="flexible")
    is_correct = pred == ground_truth_answer
    return VerifyResult(score=1.0 if is_correct else 0.0, acc=is_correct, pred=pred)
