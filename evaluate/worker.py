from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evaluate.config import CheckpointSpec, str_to_bool
from evaluate.modeling import ModelRuntimeConfig, SamplingConfig, build_sampling_params, load_llm, load_tokenizer
from evaluate.prompts import build_prompts
from evaluate.reporting import write_dataset_tables
from evaluate.scoring import pass_at_k, select_verifier
from utils.load_test_data import load_test_data


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint on one dataset.")
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--weight-format", choices=["full", "lora"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-model-path", default=None)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-generations", type=int, required=True)
    parser.add_argument("--pass-k", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--add-system-prompt", type=str_to_bool, default=False)
    parser.add_argument("--tensor-parallel-size", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--trust-remote-code", type=str_to_bool, default=True)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-lora-rank", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--debug-mode", type=str_to_bool, default=False)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    return parser.parse_args()


def _checkpoint_from_args(args: argparse.Namespace) -> CheckpointSpec:
    return CheckpointSpec(
        name=args.checkpoint_name,
        weight_format=args.weight_format,
        model_path=args.model_path,
        base_model_path=args.base_model_path,
        lora_path=args.lora_path,
    )


def _candidate_text(candidate: object) -> str:
    return str(getattr(candidate, "text", ""))


def _candidate_token_count(candidate: object) -> int:
    token_ids = getattr(candidate, "token_ids", None)
    return len(token_ids) if token_ids is not None else 0


def evaluate_one_dataset(args: argparse.Namespace) -> dict[str, object]:
    started_at = time.time()
    checkpoint = _checkpoint_from_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_max_tokens = 1024 if args.debug_mode else args.max_tokens
    pass_k = args.pass_k or args.num_generations
    pass_k = min(pass_k, args.num_generations)

    print(
        json.dumps(
            {
                "event": "start",
                "checkpoint": checkpoint.name,
                "weight_format": checkpoint.weight_format,
                "dataset": args.dataset_name,
                "num_generations": args.num_generations,
                "pass_k": pass_k,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    tokenizer = load_tokenizer(checkpoint, trust_remote_code=args.trust_remote_code)
    dataset = load_test_data(args.dataset_name, data_path=args.data_root)
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    prompts = build_prompts(tokenizer, dataset, args.add_system_prompt)

    runtime_config = ModelRuntimeConfig(
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        max_model_len=args.max_model_len,
        max_lora_rank=args.max_lora_rank,
        max_num_seqs=args.max_num_seqs,
    )
    sampling_config = SamplingConfig(
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=effective_max_tokens,
    )
    llm, lora_request = load_llm(checkpoint, runtime_config)
    sampling_params = build_sampling_params(sampling_config)

    generation_started_at = time.time()
    if lora_request is not None:
        outputs = llm.generate(prompts, sampling_params=sampling_params, lora_request=lora_request)
    else:
        outputs = llm.generate(prompts, sampling_params=sampling_params)
    generation_seconds = time.time() - generation_started_at

    results_path = output_dir / "result.jsonl"
    total_correct = 0.0
    total_completions = 0
    total_tokens = 0
    total_pass = 0.0

    with results_path.open("w", encoding="utf-8") as handle:
        for index, (example, generated) in enumerate(zip(dataset, outputs)):
            candidates = list(generated.outputs)
            completions = [_candidate_text(candidate) for candidate in candidates]
            token_counts = [_candidate_token_count(candidate) for candidate in candidates]
            verifier = select_verifier(args.dataset_name, index)
            verify_results = [verifier(completion, str(example["solution"])) for completion in completions]
            scores = [float(result.score) for result in verify_results]
            correct = [bool(result.acc) for result in verify_results]
            predictions = [result.pred for result in verify_results]

            total_correct += sum(scores)
            total_completions += len(scores)
            total_tokens += sum(token_counts)
            total_pass += pass_at_k(correct, pass_k)

            record = {
                "dataset": args.dataset_name,
                "index": index,
                "problem": example["problem"],
                "solution": example["solution"],
                "completions": completions,
                "completion_token_counts": token_counts,
                "scores": scores,
                "is_correct": correct,
                "predictions": predictions,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            if (index + 1) % 10 == 0 or index + 1 == len(dataset):
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "dataset": args.dataset_name,
                            "done": index + 1,
                            "total": len(dataset),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    if total_completions == 0:
        raise ValueError("No completions generated; cannot compute metrics.")

    num_examples = len(dataset)
    summary = {
        "checkpoint": checkpoint.name,
        "dataset": args.dataset_name,
        "num_examples": num_examples,
        "num_completions": total_completions,
        "num_generations": args.num_generations,
        "pass_k": pass_k,
        "accuracy": total_correct / total_completions,
        "pass_at_k": total_pass / num_examples if num_examples else 0.0,
        "average_length_tokens": total_tokens / total_completions,
        "total_correct": total_correct,
        "total_tokens": total_tokens,
        "elapsed_seconds": time.time() - started_at,
        # throughput: wall time of llm.generate over all prompts (prefill + decode, excludes load and grading)
        "generation_seconds": generation_seconds,
        "output_tokens_per_second": total_tokens / generation_seconds,
        "completions_per_second": total_completions / generation_seconds,
        "kv_cache_pages": llm.llm_engine.vllm_config.cache_config.num_gpu_blocks,
        "max_num_seqs": args.max_num_seqs,
        "results_path": str(results_path),
    }
    write_dataset_tables(output_dir, summary)
    print(json.dumps({"event": "done", "summary": summary}, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    args = _parse_args()
    evaluate_one_dataset(args)


if __name__ == "__main__":
    main()
