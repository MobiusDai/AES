from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "A conversation between user and assistant. The user asks a question, and the assistant solves it. The "
    "assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think></think> tags, i.e., <think>\nThis is my "
    "reasoning.\n</think>\nThis is my answer.\n"
)


def make_messages(problem: str, add_system_prompt: bool) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if add_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": problem})
    return messages


def render_prompt(tokenizer: Any, problem: str, add_system_prompt: bool) -> str:
    messages = make_messages(problem, add_system_prompt)
    try:
        # enable_thinking=True opens <think> for chat templates that gate thinking mode.
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
    except Exception:
        return problem


def build_prompts(tokenizer: Any, dataset: Any, add_system_prompt: bool) -> list[str]:
    return [render_prompt(tokenizer, str(example["problem"]), add_system_prompt) for example in dataset]
