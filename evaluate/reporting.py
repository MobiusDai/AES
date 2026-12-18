from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def dataset_summary_row(summary: dict[str, Any]) -> dict[str, Any]:
    accuracy = float(summary["accuracy"])
    average_length = float(summary["average_length_tokens"])
    return {
        "dataset": summary["dataset"],
        "num_examples": int(summary["num_examples"]),
        "num_completions": int(summary["num_completions"]),
        "mean_accuracy": accuracy,
        "dataset_accuracy": accuracy,
        "pass_at_k": float(summary["pass_at_k"]),
        "pass_k": int(summary["pass_k"]),
        "average_length_tokens": average_length,
        "dataset_average_length_tokens": average_length,
    }


def write_dataset_tables(dataset_dir: Path, summary: dict[str, Any]) -> None:
    write_json(dataset_dir / "summary.json", summary)


def summarize_checkpoint(checkpoint_dir: Path) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for summary_path in sorted(checkpoint_dir.glob("*/summary.json")):
        if summary_path.parent.name == "logs":
            continue
        with summary_path.open("r", encoding="utf-8") as handle:
            summaries.append(json.load(handle))

    rows = [dataset_summary_row(summary) for summary in summaries]
    if not rows:
        overview = {"checkpoint": checkpoint_dir.name, "datasets": [], "mean": {}}
        write_json(checkpoint_dir / "overview.json", overview)
        return overview

    total_examples = sum(int(row["num_examples"]) for row in rows)
    total_completions = sum(int(row["num_completions"]) for row in rows)
    mean_accuracy = sum(float(row["dataset_accuracy"]) for row in rows) / len(rows)
    mean_pass_at_k = sum(float(row["pass_at_k"]) for row in rows) / len(rows)
    mean_average_length = sum(float(row["dataset_average_length_tokens"]) for row in rows) / len(rows)

    mean_row = {
        "dataset": "MEAN",
        "num_examples": total_examples,
        "num_completions": total_completions,
        "mean_accuracy": mean_accuracy,
        "dataset_accuracy": mean_accuracy,
        "pass_at_k": mean_pass_at_k,
        "pass_k": "mixed" if len({row["pass_k"] for row in rows}) > 1 else rows[0]["pass_k"],
        "average_length_tokens": mean_average_length,
        "dataset_average_length_tokens": mean_average_length,
    }

    overview = {
        "checkpoint": checkpoint_dir.name,
        "datasets": summaries,
        "mean": mean_row,
    }
    write_json(checkpoint_dir / "overview.json", overview)
    return overview
