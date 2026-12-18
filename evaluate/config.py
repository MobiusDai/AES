from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_generations: int

    @property
    def output_name(self) -> str:
        return slugify(self.name)


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    weight_format: str
    model_path: str
    base_model_path: str | None = None
    lora_path: str | None = None

    @property
    def tokenizer_path(self) -> str:
        return self.base_model_path if self.weight_format == "lora" and self.base_model_path else self.model_path


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got: {value}")


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    slug = slug.strip("._-")
    return slug or "unnamed"


def default_name_for_path(path: str) -> str:
    raw = path.rstrip("/")
    path_obj = Path(raw)
    base = path_obj.name or "checkpoint"
    parent = path_obj.parent.name
    if base.startswith("checkpoint-") and parent:
        return slugify(f"{parent}_{base}")
    return slugify(base)


def default_lora_name(base_model_path: str, lora_path: str) -> str:
    base_name = default_name_for_path(base_model_path)
    lora_name = default_name_for_path(lora_path)
    return slugify(f"{base_name}__{lora_name}")


def split_named_path(raw: str) -> tuple[str | None, str]:
    if "=" not in raw:
        return None, raw
    name, path = raw.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Invalid named path: {raw!r}. Use name=/path/to/checkpoint.")
    return slugify(name), path


def parse_dataset_spec(raw: str, default_num_generations: int) -> DatasetSpec:
    parts = raw.split(":")
    if len(parts) == 1:
        return DatasetSpec(name=parts[0], num_generations=default_num_generations)
    if len(parts) == 2:
        name, num_generations = parts
        return DatasetSpec(name=name, num_generations=int(num_generations))
    raise ValueError(f"Invalid dataset spec: {raw!r}. Use dataset[:num_generations].")


def build_full_checkpoint(raw: str) -> CheckpointSpec:
    name, path = split_named_path(raw)
    path = str(Path(path).expanduser()) if path.startswith(("~", "/")) else path
    return CheckpointSpec(
        name=name or default_name_for_path(path),
        weight_format="full",
        model_path=path,
    )


def build_lora_pair(raw: str) -> CheckpointSpec:
    parts = [part.strip() for part in raw.split("|")]
    if len(parts) == 2:
        name = None
        base_model_path, lora_path = parts
    elif len(parts) == 3:
        name, base_model_path, lora_path = parts
        name = slugify(name)
    else:
        raise ValueError(
            "Invalid LoRA pair. Use 'base_model_path|lora_path' or "
            "'name|base_model_path|lora_path'."
        )

    if not base_model_path or not lora_path:
        raise ValueError(f"Invalid LoRA pair with empty path: {raw!r}")

    base_model_path = str(Path(base_model_path).expanduser()) if base_model_path.startswith(("~", "/")) else base_model_path
    lora_path = str(Path(lora_path).expanduser()) if lora_path.startswith(("~", "/")) else lora_path
    return CheckpointSpec(
        name=name or default_lora_name(base_model_path, lora_path),
        weight_format="lora",
        model_path=base_model_path,
        base_model_path=base_model_path,
        lora_path=lora_path,
    )
