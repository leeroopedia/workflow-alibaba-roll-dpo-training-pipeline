#!/usr/bin/env python3
"""DPO Evaluation Script.

Evaluate a DPO-trained model on a preference validation set, computing
loss, preference accuracy, and implicit reward margins.

Usage:
    python scripts/evaluate.py --config config/default.yaml --checkpoint output/checkpoint-500
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.data.collator import DPODataCollator
from src.data.dataset import load_preference_dataset
from src.models.model_loader import load_model_and_tokenizer
from src.training.dpo_loss import dpo_loss, get_log_probs
from src.training.trainer import get_per_token_logps
from src.utils.config import load_config
from src.utils.helpers import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a DPO-trained model on a preference dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint directory")
    parser.add_argument("--reference_model", type=str, default=None,
                        help="Path to reference model (defaults to config model)")
    parser.add_argument("--eval_files", type=str, nargs="+", default=None, help="Override evaluation data files")
    parser.add_argument("--output_file", type=str, default=None, help="Save results to JSON file")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    policy_model: torch.nn.Module,
    reference_model: torch.nn.Module,
    dataloader: DataLoader,
    beta: float,
    ipo: bool,
    label_smoothing: float,
    device: torch.device,
) -> dict:
    """Run evaluation over a full dataloader.

    Args:
        policy_model: Trained policy model.
        reference_model: Frozen reference model.
        dataloader: Evaluation data loader.
        beta: DPO beta parameter.
        ipo: Whether to use IPO loss variant.
        label_smoothing: Label smoothing value.
        device: Computation device.

    Returns:
        Dict of averaged evaluation metrics.
    """
    policy_model.eval()
    reference_model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_chosen_reward = 0.0
    total_rejected_reward = 0.0
    num_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        prompt_id_lens = batch["prompt_id_lens"].to(device)

        ref_logps = get_per_token_logps(reference_model, input_ids, attention_mask)
        ref_chosen, ref_rejected = get_log_probs(ref_logps, attention_mask, prompt_id_lens)

        policy_logps = get_per_token_logps(policy_model, input_ids, attention_mask)
        policy_chosen, policy_rejected = get_log_probs(policy_logps, attention_mask, prompt_id_lens)

        loss, chosen_rewards, rejected_rewards = dpo_loss(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected,
            beta=beta, ipo=ipo, label_smoothing=label_smoothing,
        )

        acc = (chosen_rewards > rejected_rewards).float().mean().item()
        total_loss += loss.item()
        total_acc += acc
        total_chosen_reward += chosen_rewards.mean().item()
        total_rejected_reward += rejected_rewards.mean().item()
        num_batches += 1

    return {
        "eval/loss": total_loss / max(num_batches, 1),
        "eval/accuracy": total_acc / max(num_batches, 1),
        "eval/chosen_reward": total_chosen_reward / max(num_batches, 1),
        "eval/rejected_reward": total_rejected_reward / max(num_batches, 1),
        "eval/reward_margin": (total_chosen_reward - total_rejected_reward) / max(num_batches, 1),
        "eval/num_batches": num_batches,
    }


def main() -> None:
    """Main evaluation entry point."""
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading policy model from checkpoint: {args.checkpoint}")
    policy_model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=args.checkpoint,
        dtype=config["model"]["dtype"],
        trust_remote_code=config["model"].get("trust_remote_code", True),
    )
    policy_model.to(device)

    ref_path = args.reference_model or config["model"]["name_or_path"]
    logger.info(f"Loading reference model from: {ref_path}")
    reference_model, _ = load_model_and_tokenizer(
        model_name_or_path=ref_path,
        dtype=config["model"]["dtype"],
        trust_remote_code=config["model"].get("trust_remote_code", True),
    )
    reference_model.to(device)
    reference_model.eval()

    data_cfg = config["data"]
    eval_files = args.eval_files or data_cfg.get("val_files") or data_cfg["train_files"]

    eval_dataset = load_preference_dataset(
        file_paths=eval_files,
        tokenizer=tokenizer,
        max_length=data_cfg["max_length"],
        prompt_key=data_cfg["prompt_key"],
        chosen_key=data_cfg["chosen_key"],
        rejected_key=data_cfg["rejected_key"],
        num_proc=data_cfg["num_workers"],
    )

    collator = DPODataCollator(tokenizer=tokenizer, max_length=data_cfg["max_length"])
    eval_dataloader = DataLoader(
        dataset=eval_dataset,
        batch_size=config["training"]["val_batch_size"],
        shuffle=False,
        drop_last=False,
        collate_fn=collator,
    )

    results = evaluate(
        policy_model=policy_model,
        reference_model=reference_model,
        dataloader=eval_dataloader,
        beta=config["dpo"]["beta"],
        ipo=config["dpo"]["ipo"],
        label_smoothing=config["dpo"]["label_smoothing"],
        device=device,
    )

    logger.info("Evaluation Results:")
    for key, value in results.items():
        logger.info(f"  {key}: {value:.4f}")

    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
