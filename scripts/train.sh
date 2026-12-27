#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
export PYTHONPATH="$PWD/trl"

MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
DATASET="${DATASET:-BytedTsinghua-SIA/DAPO-Math-17k}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/AES-1.5B}"

# 7B on 8 GPUs: BATCH_SIZE=4, GRAD_ACCUM=16, VLLM_MEMORY=0.5
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
STEPS_PER_GENERATION="${STEPS_PER_GENERATION:-32}"
VLLM_MEMORY="${VLLM_MEMORY:-0.6}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
LORA_R="${LORA_R:-0}"
SAVE_STEPS="${SAVE_STEPS:-100}"

LEARNING_RATE="${LEARNING_RATE:-1e-6}"
MAX_STEPS="${MAX_STEPS:-1500}"
GROUP_SIZE=8
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-12000}"
BETA_KL=0.001
BETA_AES=2.0
Q=0.9  # Entropy quantile

accelerate launch --config_file adaptive_entropy/zero2.yaml --num_processes "$NUM_GPUS" -m adaptive_entropy \
  --model_name_or_path "$MODEL" \
  --dataset_name "$DATASET" \
  --output_dir "$OUTPUT_DIR" \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --steps_per_generation "$STEPS_PER_GENERATION" \
  --vllm_gpu_memory_utilization "$VLLM_MEMORY" \
  --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
  --lora_r "$LORA_R" \
  --save_steps "$SAVE_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --max_steps "$MAX_STEPS" \
  --num_generations "$GROUP_SIZE" \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --beta "$BETA_KL" \
  --beta_aes "$BETA_AES" \
  --q "$Q"
