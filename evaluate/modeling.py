from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evaluate.config import CheckpointSpec


@dataclass(frozen=True)
class ModelRuntimeConfig:
    tensor_parallel_size: int
    gpu_memory_utilization: float
    trust_remote_code: bool
    max_model_len: int | None = None
    max_lora_rank: int = 128
    max_num_seqs: int = 256
    seed: int | None = None
    disable_log_stats: bool = True


@dataclass(frozen=True)
class SamplingConfig:
    num_generations: int
    temperature: float
    top_p: float
    max_tokens: int


def load_tokenizer(checkpoint: CheckpointSpec, trust_remote_code: bool) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(checkpoint.tokenizer_path, trust_remote_code=trust_remote_code)


def build_sampling_params(config: SamplingConfig) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        temperature=config.temperature,
        top_p=config.top_p,
        n=config.num_generations,
        max_tokens=config.max_tokens,
    )


def load_llm(checkpoint: CheckpointSpec, config: ModelRuntimeConfig) -> tuple[Any, Any | None]:
    from vllm import LLM

    llm_kwargs: dict[str, Any] = {
        "model": checkpoint.model_path,
        "tensor_parallel_size": config.tensor_parallel_size,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "trust_remote_code": config.trust_remote_code,
        "max_num_seqs": config.max_num_seqs,
        "seed": config.seed,
        "disable_log_stats": config.disable_log_stats,
    }
    if config.max_model_len is not None:
        llm_kwargs["max_model_len"] = config.max_model_len

    if checkpoint.weight_format == "lora":
        if not checkpoint.lora_path:
            raise ValueError("LoRA checkpoint requires lora_path.")
        from vllm.lora.request import LoRARequest

        llm_kwargs.update(
            {
                "enable_lora": True,
                "max_lora_rank": config.max_lora_rank,
            }
        )
        llm = LLM(**llm_kwargs)
        return llm, LoRARequest(checkpoint.name, 1, checkpoint.lora_path)

    return LLM(**llm_kwargs), None
