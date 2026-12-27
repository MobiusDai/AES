from dataclasses import dataclass, field

import torch
from accelerate.utils import is_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from trl import GRPOConfig, GRPOTrainer

from .shaping import group_scaling, shape_advantages


@dataclass
class AESConfig(GRPOConfig):
    model_name_or_path: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    dataset_name: str = "BytedTsinghua-SIA/DAPO-Math-17k"
    model_init_kwargs: dict = field(default_factory=lambda: {"dtype": "bfloat16"})
    beta_aes: float = 2.0
    q: float = 0.9
    lora_r: int = 0  # 0 trains all weights.
    lora_alpha: int = 32
    beta: float = 0.001
    epsilon_high: float = 0.28
    loss_type: str = "grpo"
    max_steps: int = 1500
    lr_scheduler_type: str = "constant"
    gradient_checkpointing_kwargs: dict = field(
        default_factory=lambda: {"use_reentrant": False}
    )
    gradient_accumulation_steps: int = 8
    steps_per_generation: int = 32
    max_prompt_length: int = 1024
    max_completion_length: int = 12000
    use_vllm: bool = True
    vllm_mode: str = "colocate"
    vllm_enable_sleep_mode: bool = True
    vllm_gpu_memory_utilization: float = 0.6
    logging_steps: float = 1
    logging_nan_inf_filter: bool = False
    report_to: str = "none"


def _batch_widths(prompt_mask, completion_mask):
    prompt = prompt_mask.sum(dim=1).max()
    completion = completion_mask.sum(dim=1).max().clamp_min(1)
    return torch.stack((prompt, completion)).tolist()


class AESTrainer(GRPOTrainer):
    @torch.no_grad()
    def _move_model_to_vllm(self):
        if not is_peft_model(self.model):
            return super()._move_model_to_vllm()

        # A bf16 merge followed by an unmerge is not bit-exact.
        weights = [
            layer.get_base_layer().weight
            for layer in self.model.modules()
            if isinstance(layer, BaseTunerLayer)
        ]
        originals = [weight.clone() for weight in weights]
        try:
            super()._move_model_to_vllm()
        finally:
            for weight, original in zip(weights, originals):
                weight.copy_(original)

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        **kwargs,
    ):
        # TRL scores the rollout policy before the reference model under no_grad.
        capture = (
            model is self.model
            and not torch.is_grad_enabled()
            and self._rollout_entropy is None
        )
        compute_entropy = compute_entropy or capture
        prompt_width = input_ids.size(1) - logits_to_keep
        prompt_mask, mask = attention_mask.split([prompt_width, logits_to_keep], dim=1)
        order = attention_mask.sum(dim=1).argsort()
        logps = torch.zeros_like(mask, dtype=torch.float32)
        entropy = torch.zeros_like(logps) if compute_entropy else None
        for rows in order.split(batch_size or len(order)):
            p, c = _batch_widths(prompt_mask[rows], mask[rows])
            span = slice(prompt_width - p, prompt_width + c)
            chunk_logps, chunk_entropy = super()._get_per_token_logps_and_entropies(
                model,
                input_ids[rows, span],
                attention_mask[rows, span],
                c,
                compute_entropy=compute_entropy,
                **kwargs,
            )
            logps[rows, :c] = chunk_logps.float()
            if compute_entropy:
                entropy[rows, :c] = chunk_entropy.float()

        logps.masked_fill_(~mask.bool(), 0)
        if compute_entropy:
            entropy.masked_fill_(~mask.bool(), 0)
        if capture:
            self._rollout_entropy = entropy
        return logps, entropy

    def _calculate_rewards(self, *args, **kwargs):
        rewards = super()._calculate_rewards(*args, **kwargs)
        self._correct = rewards[:, 0] > 0  # Already gathered in rank order by TRL.
        return rewards

    def _generate_and_score_completions(self, inputs):
        self._rollout_entropy = None
        batch = super()._generate_and_score_completions(inputs)
        if self._rollout_entropy is None or "old_per_token_logps" not in batch:
            raise RuntimeError(
                "AES requires rollout entropies. Enable vLLM with vllm_importance_sampling_correction."
            )

        batch["rollout_entropy"] = self._rollout_entropy
        mask = batch["completion_mask"]
        lengths = self.accelerator.gather(mask.sum(dim=1))
        groups = (-1, self.num_generations)
        t_ref, eta = group_scaling(lengths.view(groups), self._correct.view(groups))
        start = self.accelerator.process_index * len(mask)
        local = slice(start, start + len(mask))
        advantages = batch["advantages"]
        batch["advantages"] = shape_advantages(
            advantages,
            self._rollout_entropy,
            mask,
            t_ref.expand_as(eta).flatten()[local],
            eta.flatten()[local],
            self.args.beta_aes,
            self.args.q,
        )

        penalized = (batch["advantages"] < advantages[:, None]).sum(dim=1)
        counts = self.accelerator.gather(penalized)
        active = counts.view(groups).sum(dim=1) > 0
        metrics = self._metrics["train" if self.model.training else "eval"]
        metrics["aes/penalized_tokens"].append((counts.sum() / lengths.sum()).item())
        metrics["aes/active_groups"].append(active.float().mean().item())
        metrics["aes/t_ref"].append(
            (t_ref.sum() / (t_ref > 0).sum().clamp_min(1)).item()
        )
        return batch

    def _compute_loss(self, model, inputs):
        # TRL 0.24 expects scalar advantages. AES uses a different advantage at each token.
        p, c = _batch_widths(inputs["prompt_mask"], inputs["completion_mask"])
        mask = inputs["completion_mask"][:, :c]
        logps, _ = super()._get_per_token_logps_and_entropies(
            model,
            torch.cat(
                [inputs["prompt_ids"][:, -p:], inputs["completion_ids"][:, :c]], dim=1
            ),
            torch.cat([inputs["prompt_mask"][:, -p:], mask], dim=1),
            c,
        )
        logps = logps.float().masked_fill(~mask.bool(), 0)
        ratio = (logps - inputs["old_per_token_logps"][:, :c].float()).exp()
        clipped = ratio.clamp(1 - self.epsilon_low, 1 + self.epsilon_high)
        advantages = inputs["advantages"][:, :c]
        loss = -torch.minimum(ratio * advantages, clipped * advantages)
        if self.use_vllm and self.vllm_importance_sampling_correction:
            loss = loss * inputs["importance_sampling_ratio"][:, :c]

        metrics = self._metrics["train" if self.model.training else "eval"]
        token_count = mask.sum().clamp_min(1)
        entropy = (inputs["rollout_entropy"][:, :c] * mask).sum() / token_count
        metrics["entropy"].append(self.accelerator.gather(entropy).mean().item())
        if self.beta != 0:
            log_ratio = inputs["ref_per_token_logps"][:, :c].float() - logps
            kl = log_ratio.expm1() - log_ratio
            loss = loss + self.beta * kl
            mean_kl = (kl.detach() * mask).sum() / token_count
            metrics["kl"].append(self.accelerator.gather(mean_kl).mean().item())

        sequence_loss = (loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return sequence_loss.mean() / self.current_gradient_accumulation_steps
