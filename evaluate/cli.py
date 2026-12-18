from __future__ import annotations

import argparse
import os
from pathlib import Path

from evaluate.config import (
    DEFAULT_DATA_ROOT,
    build_full_checkpoint,
    build_lora_pair,
    parse_dataset_spec,
    str_to_bool,
)
from evaluate.scheduler import EvalSettings, run_schedule


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule AES evaluations across checkpoints and GPU groups.")
    parser.add_argument("--checkpoint", action="append", default=[], help="Full model checkpoint path or name=/path.")
    parser.add_argument(
        "--lora-pair",
        action="append",
        default=[],
        help="LoRA pair as base_model_path|lora_path or name|base_model_path|lora_path.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset name, optionally dataset:num_generations. Can be repeated.",
    )
    parser.add_argument("--default-num-generations", type=int, default=4)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--gpu-groups", nargs="+", default=["0"], help='GPU groups, e.g. --gpu-groups "0" "1" "2,3".')
    parser.add_argument("--max-concurrent", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--trust-remote-code", type=str_to_bool, default=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-lora-rank", type=int, default=128)
    parser.add_argument("--add-system-prompt", type=str_to_bool, default=False)
    parser.add_argument("--pass-k", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--debug-mode", type=str_to_bool, default=False)
    parser.add_argument("--vllm-cache-base", default="/tmp/vllm_cache/aes_eval")
    parser.add_argument("--num-nodes", type=int, default=_env_int("WORLD_SIZE", 1))
    parser.add_argument("--node-rank", type=int, default=_env_int("RANK", 0))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-num-seqs", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    checkpoint_specs = [build_full_checkpoint(raw) for raw in args.checkpoint]
    if args.lora_pair:
        checkpoint_specs.extend(build_lora_pair(raw) for raw in args.lora_pair)
    if not checkpoint_specs:
        raise ValueError("Specify --checkpoint or --lora-pair.")

    dataset_specs = [
        parse_dataset_spec(raw, args.default_num_generations)
        for raw in (
            args.dataset
            or [
                "AIME24:16",
                "AIME25:16",
                "AMC23:16",
                "BRUMO25:16",
                "CMIMC25:16",
                "HMMT25:16",
                "GPQA:8",
                "LSAT:8",
                "GSM8K:4",
                "MATH-500:4",
                "Minerva:4",
                "Olympiad-Bench:4",
            ]
        )
    ]

    project_root = Path(__file__).resolve().parents[1]
    max_concurrent = args.max_concurrent or len(args.gpu_groups)
    settings = EvalSettings(
        project_root=project_root,
        results_root=Path(args.results_root).expanduser(),
        data_root=Path(args.data_root).expanduser(),
        gpu_groups=args.gpu_groups,
        max_concurrent=max_concurrent,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        max_model_len=args.max_model_len,
        max_lora_rank=args.max_lora_rank,
        add_system_prompt=args.add_system_prompt,
        pass_k=args.pass_k,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        limit=args.limit,
        debug_mode=args.debug_mode,
        vllm_cache_base=Path(args.vllm_cache_base).expanduser(),
        num_nodes=args.num_nodes,
        node_rank=args.node_rank,
        skip_existing=args.skip_existing,
        max_num_seqs=args.max_num_seqs,
    )
    run_schedule(checkpoint_specs, dataset_specs, settings)


if __name__ == "__main__":
    main()
