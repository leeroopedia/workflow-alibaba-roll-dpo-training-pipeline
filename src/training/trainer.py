"""DPO Trainer.

Orchestrates the DPO training loop: computing reference log probabilities,
calculating the DPO loss, performing gradient updates, and running validation.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.dpo_loss import dpo_loss, get_log_probs

logger = logging.getLogger(__name__)


def get_per_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log probabilities from a model.

    Args:
        model: Causal language model.
        input_ids: Input token IDs, shape (batch, seq_len).
        attention_mask: Attention mask, shape (batch, seq_len).

    Returns:
        Per-token log probs, shape (batch, seq_len-1).
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(2)
    return per_token_logps


def _get_constant_schedule_with_warmup(optimizer: torch.optim.Optimizer, warmup_steps: int) -> LambdaLR:
    """Create a constant LR schedule with linear warmup."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0
    return LambdaLR(optimizer, lr_lambda)


def _get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> LambdaLR:
    """Create a cosine LR schedule with linear warmup."""
    import math

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


class DPOTrainer:
    """Trainer for Direct Preference Optimization.

    Manages the full training loop: reference model forward passes,
    policy optimization with DPO loss, validation, and checkpointing.

    Args:
        policy_model: The model being optimized.
        reference_model: Frozen reference model for KL regularization.
        tokenizer: Tokenizer (used for saving).
        train_dataloader: Training data loader.
        val_dataloader: Optional validation data loader.
        config: Training configuration dict.
    """

    def __init__(
        self,
        policy_model: torch.nn.Module,
        reference_model: torch.nn.Module,
        tokenizer: Any,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        config: Dict[str, Any],
    ):
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_model.to(self.device)
        self.reference_model.to(self.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # DPO parameters
        self.beta = config.get("beta", 0.1)
        self.ipo = config.get("ipo", False)
        self.label_smoothing = config.get("label_smoothing", 0.0)

        # Training parameters
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.num_epochs = config.get("num_epochs", 3)
        self.max_steps = config.get("max_steps", -1)
        self.gradient_accumulation_steps = config.get("gradient_accumulation_steps", 1)

        # Eval / logging
        self.eval_steps = config.get("eval_steps", 100)
        self.logging_steps = config.get("logging_steps", 1)
        self.save_steps = config.get("save_steps", 500)
        self.output_dir = Path(config.get("output_dir", "./output"))
        self.max_checkpoints = config.get("max_checkpoints", 3)

        # Optimizer and scheduler
        self.optimizer = AdamW(
            self.policy_model.parameters(),
            lr=config.get("learning_rate", 1e-6),
            weight_decay=config.get("weight_decay", 0.0),
        )

        total_steps = self._compute_total_steps()
        warmup_steps = config.get("warmup_steps", 20)
        scheduler_type = config.get("lr_scheduler", "constant")

        if scheduler_type == "cosine":
            self.scheduler = _get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, total_steps)
        else:
            self.scheduler = _get_constant_schedule_with_warmup(self.optimizer, warmup_steps)

        logger.info(f"DPO Trainer initialized: beta={self.beta}, ipo={self.ipo}, "
                     f"label_smoothing={self.label_smoothing}, device={self.device}")

    def _compute_total_steps(self) -> int:
        """Compute total training steps based on epochs or max_steps."""
        steps_per_epoch = len(self.train_dataloader) // self.gradient_accumulation_steps
        if self.max_steps > 0:
            return self.max_steps
        return steps_per_epoch * self.num_epochs

    @torch.no_grad()
    def _compute_reference_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log probabilities under the frozen reference model.

        Args:
            input_ids: Input token IDs (2*B, seq_len).
            attention_mask: Attention mask (2*B, seq_len).

        Returns:
            Per-token log probs from the reference model (2*B, seq_len-1).
        """
        return get_per_token_logps(self.reference_model, input_ids, attention_mask)

    def _training_step(
        self,
        batch: Dict[str, torch.Tensor],
        global_step: int,
    ) -> Dict[str, float]:
        """Execute a single training step.

        Args:
            batch: Dict with input_ids, attention_mask, prompt_id_lens.
            global_step: Current global step count.

        Returns:
            Dict of training metrics.
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prompt_id_lens = batch["prompt_id_lens"].to(self.device)

        # Reference model forward pass
        ref_per_token_logps = self._compute_reference_log_probs(input_ids, attention_mask)
        ref_chosen_logps, ref_rejected_logps = get_log_probs(ref_per_token_logps, attention_mask, prompt_id_lens)

        # Policy model forward pass
        self.policy_model.train()
        policy_per_token_logps = get_per_token_logps(self.policy_model, input_ids, attention_mask)
        policy_chosen_logps, policy_rejected_logps = get_log_probs(
            policy_per_token_logps, attention_mask, prompt_id_lens
        )

        # DPO loss
        loss, chosen_rewards, rejected_rewards = dpo_loss(
            policy_chosen_logps=policy_chosen_logps,
            policy_rejected_logps=policy_rejected_logps,
            reference_chosen_logps=ref_chosen_logps,
            reference_rejected_logps=ref_rejected_logps,
            beta=self.beta,
            ipo=self.ipo,
            label_smoothing=self.label_smoothing,
        )

        # Scale loss for gradient accumulation
        scaled_loss = loss / self.gradient_accumulation_steps
        scaled_loss.backward()

        acc = (chosen_rewards > rejected_rewards).float().mean().item()

        return {
            "actor/loss": loss.item(),
            "actor/acc": acc,
            "actor/chosen_reward": chosen_rewards.mean().item(),
            "actor/reject_reward": rejected_rewards.mean().item(),
        }

    def _optimizer_step(self) -> None:
        """Perform optimizer step with gradient clipping."""
        torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation over the full validation set.

        Returns:
            Dict of validation metrics prefixed with 'val/'.
        """
        if self.val_dataloader is None:
            return {}

        self.policy_model.eval()
        all_metrics: Dict[str, List[float]] = {}

        for batch in tqdm(self.val_dataloader, desc="Validation"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            prompt_id_lens = batch["prompt_id_lens"].to(self.device)

            ref_logps = self._compute_reference_log_probs(input_ids, attention_mask)
            ref_chosen, ref_rejected = get_log_probs(ref_logps, attention_mask, prompt_id_lens)

            policy_logps = get_per_token_logps(self.policy_model, input_ids, attention_mask)
            policy_chosen, policy_rejected = get_log_probs(policy_logps, attention_mask, prompt_id_lens)

            loss, chosen_rewards, rejected_rewards = dpo_loss(
                policy_chosen, policy_rejected, ref_chosen, ref_rejected,
                beta=self.beta, ipo=self.ipo, label_smoothing=self.label_smoothing,
            )

            acc = (chosen_rewards > rejected_rewards).float().mean().item()

            metrics = {
                "actor/loss": loss.item(),
                "actor/acc": acc,
                "actor/chosen_reward": chosen_rewards.mean().item(),
                "actor/reject_reward": rejected_rewards.mean().item(),
            }

            for k, v in metrics.items():
                all_metrics.setdefault(k, []).append(v)

        # Average metrics across batches
        avg_metrics = {f"val/{k}": sum(v) / len(v) for k, v in all_metrics.items()}
        return avg_metrics

    def save_checkpoint(self, global_step: int) -> None:
        """Save a model checkpoint.

        Args:
            global_step: Current training step for naming the checkpoint.
        """
        ckpt_dir = self.output_dir / f"checkpoint-{global_step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.policy_model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        logger.info(f"Checkpoint saved: {ckpt_dir}")

        # Clean up old checkpoints
        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints exceeding max_checkpoints."""
        if not self.output_dir.exists():
            return
        ckpts = sorted(
            [d for d in self.output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda d: int(d.name.split("-")[-1]),
        )
        while len(ckpts) > self.max_checkpoints:
            old_ckpt = ckpts.pop(0)
            import shutil
            shutil.rmtree(old_ckpt)
            logger.info(f"Removed old checkpoint: {old_ckpt}")

    def train(self) -> Dict[str, Any]:
        """Run the full DPO training loop.

        Returns:
            Dict with final training metrics and history.
        """
        global_step = 0
        total_steps = self._compute_total_steps()
        log_history: List[Dict[str, float]] = []

        logger.info(f"Starting DPO training: {total_steps} total steps, {self.num_epochs} epochs")

        self.optimizer.zero_grad()

        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")

            for batch_idx, batch in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}")):
                # Validation
                if self.val_dataloader and global_step > 0 and global_step % self.eval_steps == 0:
                    val_metrics = self.validate()
                    if val_metrics:
                        logger.info(f"Step {global_step} validation: {val_metrics}")
                        log_history.append({"step": global_step, **val_metrics})

                # Training step
                metrics = self._training_step(batch, global_step)

                # Gradient accumulation
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self._optimizer_step()

                # Logging
                if global_step % self.logging_steps == 0:
                    lr = self.scheduler.get_last_lr()[0]
                    metrics["actor/lr"] = lr
                    logger.info(
                        f"Step {global_step}: loss={metrics['actor/loss']:.4f}, "
                        f"acc={metrics['actor/acc']:.4f}, lr={lr:.2e}"
                    )
                    log_history.append({"step": global_step, **metrics})

                # Checkpointing
                if global_step > 0 and global_step % self.save_steps == 0:
                    self.save_checkpoint(global_step)

                global_step += 1
                if self.max_steps > 0 and global_step >= self.max_steps:
                    break

            if self.max_steps > 0 and global_step >= self.max_steps:
                break

        # Final checkpoint
        self.save_checkpoint(global_step)

        # Final validation
        if self.val_dataloader:
            final_val = self.validate()
            logger.info(f"Final validation: {final_val}")
            log_history.append({"step": global_step, **final_val})

        logger.info("DPO training complete!")
        return {"global_step": global_step, "log_history": log_history}
