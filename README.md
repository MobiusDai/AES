# Adaptive Entropy-Sparing for Efficient Reasoning

NeurIPS 2026 | [arXiv](https://arxiv.org/abs/2611.11901) | [OpenReview](https://openreview.net/forum?id=s9CM1Mf5CE) | [AES-1.5B](https://huggingface.co/jerryjiang-hit/AES-1.5B) | [AES-7B](https://huggingface.co/jerryjiang-hit/AES-7B)

## Overview

Slow-thinking reasoning models often overthink by looping into redundant verification and backtracking. Uniform length penalties shorten responses but cause credit confounding, penalizing necessary reasoning steps alongside superfluous ones. Adaptive Entropy-Sparing (AES) targets this problem during GRPO post-training by using token-level entropy as a proxy for branching points. Within each sampling group, AES takes the shortest correct response length as the reference boundary and penalizes only high-entropy tokens in the overlength suffix of longer correct responses, leaving concise correct responses, incorrect responses, and earlier high-entropy tokens untouched.

![AES method overview](assets/aes-method.png)

## Installation for inference and evaluation

```bash
pip install vllm transformers datasets sympy math-verify latex2sympy2-extended
```

## Training

Train DeepSeek-R1-Distill-Qwen-1.5B on DAPO-Math-17k (Python 3.10, CUDA 12.8):

```bash
pip install -r requirements.txt
bash scripts/train.sh
```

## Inference

```python
from vllm import LLM, SamplingParams
from evaluate.prompts import render_prompt

llm = LLM(model="jerryjiang-hit/AES-1.5B", max_model_len=8192)
problem = (
    "What is the remainder when 7^100 is divided by 13?"
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
prompt = render_prompt(llm.get_tokenizer(), problem, add_system_prompt=False)
params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=4096)
print(llm.generate([prompt], params)[0].outputs[0].text)
```

## Evaluation

All 12 test sets are under `data/<benchmark>/test.parquet`. 

Running `python -m evaluate` without `--dataset` evaluates all of them with `temperature=0.6`, `top_p=0.95`, and `max_tokens=32768`. 


```bash
python -m evaluate \
  --checkpoint jerryjiang-hit/AES-7B \
  --gpu-groups 0 1 2 3 \
  --max-num-seqs 64
```

To run specific benchmarks (`<dataset>:<num_generations>`):

```bash
python -m evaluate \
  --checkpoint jerryjiang-hit/AES-7B \
  --dataset MATH-500:4 \
  --dataset AIME24:16 \
  --gpu-groups 0 1
```

Or run a single benchmark via [scripts/eval.sh](scripts/eval.sh).

## Citation

```bibtex
@inproceedings{jiang2026adaptive,
  title     = {Adaptive Entropy-Sparing for Efficient Reasoning},
  author    = {Cong Jiang and Xiaofeng Zhang and Tom Ko and Zheng Zhang},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=s9CM1Mf5CE}
}
```
