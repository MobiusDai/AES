from pathlib import Path

from peft import LoraConfig
from transformers import HfArgumentParser
from transformers.trainer_utils import get_last_checkpoint
from vllm.device_allocator.cumem import CuMemAllocator
from vllm.distributed import cleanup_dist_env_and_memory

from .data import correctness_reward, load_train_data
from .trainer import AESConfig, AESTrainer


def main():
    (args,) = HfArgumentParser(AESConfig).parse_args_into_dataclasses()
    peft_config = None
    if args.lora_r > 0:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
    trainer = AESTrainer(
        model=args.model_name_or_path,
        args=args,
        reward_funcs=correctness_reward,
        train_dataset=load_train_data(args.dataset_name),
        peft_config=peft_config,
    )
    checkpoint = None
    if Path(args.output_dir).is_dir():
        checkpoint = get_last_checkpoint(args.output_dir)
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(args.output_dir)
    if args.use_vllm and args.vllm_mode == "colocate":
        del trainer
        cleanup_dist_env_and_memory()
        if args.vllm_enable_sleep_mode:
            # vLLM 0.10.2 pools must be mapped and freed before their CUDA allocators.
            allocator = CuMemAllocator.get_instance()
            allocator.wake_up()
            while allocator.allocator_and_pools:
                pool, owner = allocator.allocator_and_pools.popitem()[1]
                del pool, owner


if __name__ == "__main__":
    main()
