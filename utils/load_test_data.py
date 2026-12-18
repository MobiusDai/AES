from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from datasets import Dataset, load_dataset

from evaluate.config import DEFAULT_DATA_ROOT

BOXED_SUFFIX_PROMPT = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHOICE_SUFFIX_PROMPT = "\n\nPlease reason step by step, and put your final answer choice within \\boxed{}."


@dataclass(frozen=True)
class TestDatasetConfig:
    name: str
    file_name: str
    formatter: Callable[[dict[str, Any]], dict[str, str]]


def _load_local_table(data_file: Path) -> Dataset:
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {data_file}")

    suffix = data_file.suffix.lower()
    if suffix == ".parquet":
        return load_dataset("parquet", data_files=str(data_file), split="train")
    if suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files=str(data_file), split="train")

    raise ValueError(f"Unsupported dataset file format: {data_file}")


def _extract_prompt_content(example: dict[str, Any], prompt_key: str = "prompt") -> str:
    prompt = example[prompt_key]
    if isinstance(prompt, list):
        if not prompt:
            raise ValueError("Encountered an empty prompt list.")
        first_turn = prompt[0]
        if isinstance(first_turn, dict):
            return str(first_turn["content"])
        return str(first_turn)
    if isinstance(prompt, dict):
        return str(prompt["content"])
    return str(prompt)


def _extract_ground_truth(example: dict[str, Any], reward_key: str = "reward_model") -> str:
    reward_model = example[reward_key]
    if isinstance(reward_model, dict):
        return str(reward_model["ground_truth"])
    raise ValueError(f"Expected '{reward_key}' to be a dict, got {type(reward_model).__name__}.")


def _format_verl_open_sample(example: dict[str, Any]) -> dict[str, str]:
    return {
        "problem": _extract_prompt_content(example) + BOXED_SUFFIX_PROMPT,
        "solution": _extract_ground_truth(example),
    }


def _format_problem_answer_sample(example: dict[str, Any]) -> dict[str, str]:
    return {
        "problem": str(example["problem"]) + BOXED_SUFFIX_PROMPT,
        "solution": str(example["answer"]).strip(),
    }


def _format_verl_choice_sample(example: dict[str, Any]) -> dict[str, str]:
    return {
        "problem": _extract_prompt_content(example) + CHOICE_SUFFIX_PROMPT,
        "solution": _extract_ground_truth(example).strip(),
    }


DATASET_REGISTRY: dict[str, TestDatasetConfig] = {
    "gsm8k": TestDatasetConfig("GSM8K", "GSM8K/test.parquet", _format_verl_open_sample),
    "GSM8K": TestDatasetConfig("GSM8K", "GSM8K/test.parquet", _format_verl_open_sample),
    "gpqa": TestDatasetConfig("GPQA", "GPQA/test.parquet", _format_verl_choice_sample),
    "GPQA": TestDatasetConfig("GPQA", "GPQA/test.parquet", _format_verl_choice_sample),
    "lsat": TestDatasetConfig("LSAT", "LSAT/test.parquet", _format_verl_choice_sample),
    "LSAT": TestDatasetConfig("LSAT", "LSAT/test.parquet", _format_verl_choice_sample),
    "math500": TestDatasetConfig("MATH-500", "MATH-500/test.parquet", _format_verl_open_sample),
    "math-500": TestDatasetConfig("MATH-500", "MATH-500/test.parquet", _format_verl_open_sample),
    "MATH-500": TestDatasetConfig("MATH-500", "MATH-500/test.parquet", _format_verl_open_sample),
    "aime": TestDatasetConfig("AIME25", "AIME25/test.parquet", _format_verl_open_sample),
    "aime25": TestDatasetConfig("AIME25", "AIME25/test.parquet", _format_verl_open_sample),
    "AIME25": TestDatasetConfig("AIME25", "AIME25/test.parquet", _format_verl_open_sample),
    "aime24": TestDatasetConfig("AIME24", "AIME24/test.parquet", _format_verl_open_sample),
    "AIME24": TestDatasetConfig("AIME24", "AIME24/test.parquet", _format_verl_open_sample),
    "amc": TestDatasetConfig("AMC23", "AMC23/test.parquet", _format_verl_open_sample),
    "amc23": TestDatasetConfig("AMC23", "AMC23/test.parquet", _format_verl_open_sample),
    "AMC23": TestDatasetConfig("AMC23", "AMC23/test.parquet", _format_verl_open_sample),
    "brumo25": TestDatasetConfig("BRUMO25", "BRUMO25/test.parquet", _format_problem_answer_sample),
    "BRUMO25": TestDatasetConfig("BRUMO25", "BRUMO25/test.parquet", _format_problem_answer_sample),
    "cmimc25": TestDatasetConfig("CMIMC25", "CMIMC25/test.parquet", _format_problem_answer_sample),
    "CMIMC25": TestDatasetConfig("CMIMC25", "CMIMC25/test.parquet", _format_problem_answer_sample),
    "hmmt25": TestDatasetConfig("HMMT25", "HMMT25/test.parquet", _format_problem_answer_sample),
    "HMMT25": TestDatasetConfig("HMMT25", "HMMT25/test.parquet", _format_problem_answer_sample),
    "minerva": TestDatasetConfig("Minerva", "Minerva/test.parquet", _format_verl_open_sample),
    "Minerva": TestDatasetConfig("Minerva", "Minerva/test.parquet", _format_verl_open_sample),
    "olympiad_bench": TestDatasetConfig(
        "Olympiad-Bench",
        "Olympiad-Bench/test.parquet",
        _format_verl_open_sample,
    ),
    "olympiad-bench": TestDatasetConfig(
        "Olympiad-Bench",
        "Olympiad-Bench/test.parquet",
        _format_verl_open_sample,
    ),
    "Olympiad-Bench": TestDatasetConfig(
        "Olympiad-Bench",
        "Olympiad-Bench/test.parquet",
        _format_verl_open_sample,
    ),
}


def load_test_data(
    dataset_name: str,
    data_path: str | Path = DEFAULT_DATA_ROOT,
    load_from_cache_file: bool = True,
) -> Dataset:
    if dataset_name not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Dataset '{dataset_name}' is not supported. Available datasets: {available}")

    config = DATASET_REGISTRY[dataset_name]
    data_file = Path(data_path).expanduser() / config.file_name
    dataset = _load_local_table(data_file)

    return dataset.map(
        config.formatter,
        remove_columns=dataset.column_names,
        load_from_cache_file=load_from_cache_file,
        desc=f"Formatting {config.name}",
    )
