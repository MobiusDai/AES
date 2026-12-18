from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from evaluate.config import CheckpointSpec, DatasetSpec
from evaluate.reporting import summarize_checkpoint


@dataclass(frozen=True)
class EvalSettings:
    project_root: Path
    results_root: Path
    data_root: Path
    gpu_groups: list[str]
    max_concurrent: int
    tensor_parallel_size: int
    gpu_memory_utilization: float
    trust_remote_code: bool
    max_model_len: int | None
    max_lora_rank: int
    add_system_prompt: bool
    pass_k: int | None
    max_tokens: int
    temperature: float
    top_p: float
    limit: int | None
    debug_mode: bool
    vllm_cache_base: Path
    num_nodes: int = 1
    node_rank: int = 0
    skip_existing: bool = False
    max_num_seqs: int = 256


@dataclass(frozen=True)
class EvalJob:
    checkpoint: CheckpointSpec
    dataset: DatasetSpec

    @property
    def key(self) -> str:
        return f"{self.checkpoint.name}/{self.dataset.name}"


@dataclass
class RunningJob:
    job: EvalJob
    slot: int
    process: subprocess.Popen[str]
    log_handle: IO[str]
    log_path: Path


def _checkpoint_dir(settings: EvalSettings, checkpoint: CheckpointSpec) -> Path:
    return settings.results_root / checkpoint.name


def _dataset_dir(settings: EvalSettings, job: EvalJob) -> Path:
    return _checkpoint_dir(settings, job.checkpoint) / job.dataset.output_name


def _log_path(settings: EvalSettings, job: EvalJob) -> Path:
    return _checkpoint_dir(settings, job.checkpoint) / "logs" / f"{job.dataset.output_name}.log"


def _worker_command(settings: EvalSettings, job: EvalJob) -> list[str]:
    checkpoint = job.checkpoint
    command = [
        sys.executable,
        "-m",
        "evaluate.worker",
        "--checkpoint-name",
        checkpoint.name,
        "--weight-format",
        checkpoint.weight_format,
        "--model-path",
        checkpoint.model_path,
        "--dataset-name",
        job.dataset.name,
        "--data-root",
        str(settings.data_root),
        "--output-dir",
        str(_dataset_dir(settings, job)),
        "--num-generations",
        str(job.dataset.num_generations),
        "--max-tokens",
        str(settings.max_tokens),
        "--temperature",
        str(settings.temperature),
        "--top-p",
        str(settings.top_p),
        "--add-system-prompt",
        str(settings.add_system_prompt),
        "--tensor-parallel-size",
        str(settings.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(settings.gpu_memory_utilization),
        "--trust-remote-code",
        str(settings.trust_remote_code),
        "--max-lora-rank",
        str(settings.max_lora_rank),
        "--debug-mode",
        str(settings.debug_mode),
        "--max-num-seqs",
        str(settings.max_num_seqs),
    ]
    if checkpoint.base_model_path:
        command.extend(["--base-model-path", checkpoint.base_model_path])
    if checkpoint.lora_path:
        command.extend(["--lora-path", checkpoint.lora_path])
    if settings.pass_k is not None:
        command.extend(["--pass-k", str(settings.pass_k)])
    if settings.max_model_len is not None:
        command.extend(["--max-model-len", str(settings.max_model_len)])
    if settings.limit is not None:
        command.extend(["--limit", str(settings.limit)])
    return command


def _job_exists(settings: EvalSettings, job: EvalJob) -> bool:
    return (_dataset_dir(settings, job) / "summary.json").exists()


def _launch_job(settings: EvalSettings, job: EvalJob, slot: int) -> RunningJob:
    gpu_group = settings.gpu_groups[slot]
    log_path = _log_path(settings, job)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_group
    env["PYTHONUNBUFFERED"] = "1"
    env["VLLM_CACHE_ROOT"] = str(settings.vllm_cache_base / f"slot_{slot}")
    Path(env["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)

    log_handle = log_path.open("w", encoding="utf-8", buffering=1)
    log_handle.write(f"[{time.strftime('%F %T')}] Launch {job.key} on CUDA_VISIBLE_DEVICES={gpu_group}\n")
    log_handle.flush()

    process = subprocess.Popen(
        _worker_command(settings, job),
        cwd=settings.project_root,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return RunningJob(job=job, slot=slot, process=process, log_handle=log_handle, log_path=log_path)


def _terminate_running(running: list[RunningJob]) -> None:
    for item in running:
        if item.process.poll() is None:
            item.process.send_signal(signal.SIGTERM)
    for item in running:
        if item.process.poll() is None:
            try:
                item.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                item.process.kill()
        item.log_handle.close()


def _build_jobs(checkpoints: list[CheckpointSpec], datasets: list[DatasetSpec], settings: EvalSettings) -> list[EvalJob]:
    jobs = [EvalJob(checkpoint=checkpoint, dataset=dataset) for checkpoint in checkpoints for dataset in datasets]
    if settings.num_nodes > 1:
        jobs = [job for index, job in enumerate(jobs) if index % settings.num_nodes == settings.node_rank]
    return jobs


def run_schedule(checkpoints: list[CheckpointSpec], datasets: list[DatasetSpec], settings: EvalSettings) -> None:
    if not settings.gpu_groups:
        raise ValueError("At least one GPU group is required.")
    if settings.max_concurrent < 1:
        raise ValueError("max_concurrent must be positive.")
    if settings.max_concurrent > len(settings.gpu_groups):
        raise ValueError("max_concurrent cannot exceed the number of GPU groups.")

    settings.results_root.mkdir(parents=True, exist_ok=True)
    jobs = _build_jobs(checkpoints, datasets, settings)
    pending = [job for job in jobs if not (settings.skip_existing and _job_exists(settings, job))]
    skipped = len(jobs) - len(pending)
    print(
        f"Total jobs: {len(jobs)}; pending: {len(pending)}; skipped: {skipped}; "
        f"node={settings.node_rank}/{settings.num_nodes}",
        flush=True,
    )

    running: list[RunningJob] = []
    next_job = 0
    completed_by_checkpoint: dict[str, set[str]] = {checkpoint.name: set() for checkpoint in checkpoints}
    expected_by_checkpoint: dict[str, set[str]] = {
        checkpoint.name: {dataset.output_name for dataset in datasets} for checkpoint in checkpoints
    }

    try:
        while next_job < len(pending) or running:
            while next_job < len(pending) and len(running) < settings.max_concurrent:
                busy_slots = {item.slot for item in running}
                free_slots = [slot for slot in range(len(settings.gpu_groups)) if slot not in busy_slots]
                if not free_slots:
                    break
                slot = free_slots[0]
                job = pending[next_job]
                next_job += 1
                running_job = _launch_job(settings, job, slot)
                running.append(running_job)
                print(f"Launched {job.key} on GPU group {settings.gpu_groups[slot]} -> {running_job.log_path}", flush=True)

            made_progress = False
            for item in list(running):
                return_code = item.process.poll()
                if return_code is None:
                    continue
                item.log_handle.close()
                running.remove(item)
                made_progress = True
                if return_code != 0:
                    raise RuntimeError(f"Evaluation failed for {item.job.key}; see log: {item.log_path}")

                completed_by_checkpoint[item.job.checkpoint.name].add(item.job.dataset.output_name)
                print(f"Finished {item.job.key}", flush=True)
                if completed_by_checkpoint[item.job.checkpoint.name] >= expected_by_checkpoint[item.job.checkpoint.name]:
                    checkpoint_dir = _checkpoint_dir(settings, item.job.checkpoint)
                    summarize_checkpoint(checkpoint_dir)
                    print(f"Wrote overview for {item.job.checkpoint.name}: {checkpoint_dir / 'overview.json'}", flush=True)

            if not made_progress:
                time.sleep(5)
    except BaseException:
        _terminate_running(running)
        raise

    for checkpoint in checkpoints:
        checkpoint_dir = _checkpoint_dir(settings, checkpoint)
        summarize_checkpoint(checkpoint_dir)
