from pathlib import Path

from datasets import load_dataset
from trl.rewards import accuracy_reward


PREFIX = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n"
)
SUFFIX = r" Let's think step by step and output the final answer within \boxed{}."


def format_batch(batch):
    problems = [prompt[0]["content"].removeprefix(PREFIX) for prompt in batch["prompt"]]
    return {
        "prompt": [
            [{"role": "user", "content": problem + SUFFIX}] for problem in problems
        ],
        "solution": [reward["ground_truth"] for reward in batch["reward_model"]],
    }


def load_train_data(name):
    if Path(name).is_file():
        dataset = load_dataset("parquet", data_files=name, split="train")
    else:
        dataset = load_dataset(name, split="train")
    return dataset.with_transform(format_batch, columns=["prompt", "reward_model"])


def correctness_reward(completions, solution, **kwargs):
    scores = accuracy_reward(completions, solution)
    return [1.0 if score == 1.0 else -1.0 for score in scores]
