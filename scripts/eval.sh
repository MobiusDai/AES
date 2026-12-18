#!/bin/bash
set -euo pipefail

# Single-dataset evaluation example.
# Edit the parameters below and run: bash scripts/eval.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$PROJECT_ROOT"

# Model
CHECKPOINT_PATH="path/to/AES-7B"          # Local checkpoint directory or HuggingFace repo ID
CHECKPOINT_NAME="AES-7B"                  # Output subfolder name under RESULTS_ROOT

# Dataset (format: <name>:<num_generations>)
# Available: AIME24, AIME25, AMC23, BRUMO25, CMIMC25, HMMT25,
#            GPQA, LSAT, GSM8K, MATH-500, Minerva, Olympiad-Bench
DATASET="MATH-500:4"                      # Dataset name and samples per problem (k)

# Decoding
TEMPERATURE=0.6                           # Sampling temperature
TOP_P=0.95                                # Nucleus sampling threshold
MAX_TOKENS=32768                          # Maximum generated tokens per response
MAX_MODEL_LEN=32768                       # vLLM maximum context length

# Hardware and runtime
GPU_GROUP="0"                             # GPU IDs for this run (e.g. "0" or "0,1")
TP_SIZE=1                                 # Tensor parallel size (matches GPU count in GPU_GROUP)
GPU_MEMORY_UTILIZATION=0.90               # Fraction of GPU memory allocated to vLLM
MAX_NUM_SEQS=64                           # Maximum concurrent sequences in vLLM

# Paths
DATA_ROOT="${PROJECT_ROOT}/data"          # Directory containing <dataset>/test.parquet
RESULTS_ROOT="${PROJECT_ROOT}/results"    # Output directory for result.jsonl and summary.json

export PYTHONPATH="$PROJECT_ROOT"

python -m evaluate \
  --checkpoint "${CHECKPOINT_NAME}=${CHECKPOINT_PATH}" \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --results-root "$RESULTS_ROOT" \
  --gpu-groups "$GPU_GROUP" \
  --tensor-parallel-size "$TP_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-tokens "$MAX_TOKENS" \
  --temperature "$TEMPERATURE" \
  --top-p "$TOP_P"
