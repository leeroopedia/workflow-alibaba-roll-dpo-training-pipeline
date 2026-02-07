#!/usr/bin/env python3
"""DPO Training Script.

Train a language model using Direct Preference Optimization (DPO) to align
it with human preferences from chosen/rejected response pairs.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --beta 0.2 --ipo
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.collator import DPODataCollator
from src.data.dataset import load_preference_dataset
from src.models.model_loader import load_model_and_tokenizer
from src.training.trainer import DPOTrainer
from src.utils.config import flatten_config, load_config
from src.utils.helpers import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a language model with DPO (Direct Preference Optimization).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default config
  python scripts/train.py --config config/default.yaml

  # Override DPO beta parameter
  python scripts/train.py --config config/default.yaml --beta 0.2

  # Use IPO variant
  python scripts/train.py --config config/default.yaml --ipo

  # Custom model and data
  python scripts/train.py --config config/default.yaml \\
      --model_name_or_path meta-llama/Llama-3-8B \\
      --train_files data/my_preferences.json
        """,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    parser.add_argument("--model_name_or_path", type=str, default=None, help="Override model path")
    parser.add_argument("--train_files", type=str, nargs="+", default=None, help="Override training data files")
    parser.add_argument("--val_files", type=str, nargs="+", default=None, help="Override validation data files")
    parser.add_argument("--beta", type=float, default=None, help="Override DPO beta parameter")
    parser.add_argument("--ipo", action="store_true", default=None, help="Use IPO variant")
    parser.add_argument("--label_smoothing", type=float, default=None, help="Override label smoothing")
    parser.add_argument("--learning_rate", type=float, default=None, help="Override learning rate")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps")
    parser.add_argument("--num_epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    return parser.parse_args()


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides to the configuration."""
    if args.model_name_or_path:
        config["model"]["name_or_path"] = args.model_name_or_path
    if args.train_files:
        config["data"]["train_files"] = args.train_files
    if args.val_files:
        config["data"]["val_files"] = args.val_files
    if args.beta is not None:
        config["dpo"]["beta"] = args.beta
    if args.ipo is not None:
        config["dpo"]["ipo"] = args.ipo
    if args.label_smoothing is not None:
        config["dpo"]["label_smoothing"] = args.label_smoothing
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.num_epochs is not None:
        config["training"]["num_epochs"] = args.num_epochs
    if args.output_dir:
        config["checkpoint"]["output_dir"] = args.output_dir
    if args.seed is not None:
        config["seed"] = args.seed
    return config


def main() -> None:
    """Main training entry point."""
    args = parse_args()

    # Load and merge config
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)

    logger.info("DPO Training Pipeline starting")
    logger.info(f"Model: {config['model']['name_or_path']}")
    logger.info(f"DPO params: beta={config['dpo']['beta']}, ipo={config['dpo']['ipo']}, "
                f"label_smoothing={config['dpo']['label_smoothing']}")

    # Set seed
    set_seed(config["seed"])

    # Load model and tokenizer
    policy_model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=config["model"]["name_or_path"],
        dtype=config["model"]["dtype"],
        trust_remote_code=config["model"].get("trust_remote_code", True),
        gradient_checkpointing=True,
    )

    # Load frozen reference model (same weights, no gradients)
    reference_model, _ = load_model_and_tokenizer(
        model_name_or_path=config["model"]["name_or_path"],
        dtype=config["model"]["dtype"],
        trust_remote_code=config["model"].get("trust_remote_code", True),
        gradient_checkpointing=False,
    )

    # Load datasets
    data_cfg = config["data"]
    train_dataset = load_preference_dataset(
        file_paths=data_cfg["train_files"],
        tokenizer=tokenizer,
        max_length=data_cfg["max_length"],
        prompt_key=data_cfg["prompt_key"],
        chosen_key=data_cfg["chosen_key"],
        rejected_key=data_cfg["rejected_key"],
        num_proc=data_cfg["num_workers"],
    )

    collator = DPODataCollator(tokenizer=tokenizer, max_length=data_cfg["max_length"])
    from torch.utils.data import DataLoader

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=config["training"]["train_batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=data_cfg["num_workers"],
        collate_fn=collator,
    )

    val_dataloader = None
    if data_cfg.get("val_files"):
        val_dataset = load_preference_dataset(
            file_paths=data_cfg["val_files"],
            tokenizer=tokenizer,
            max_length=data_cfg["max_length"],
            prompt_key=data_cfg["prompt_key"],
            chosen_key=data_cfg["chosen_key"],
            rejected_key=data_cfg["rejected_key"],
            num_proc=data_cfg["num_workers"],
        )
        val_dataloader = DataLoader(
            dataset=val_dataset,
            batch_size=config["training"]["val_batch_size"],
            shuffle=False,
            drop_last=True,
            num_workers=data_cfg["num_workers"],
            collate_fn=collator,
        )

    # Create trainer and run
    trainer_config = flatten_config(config)
    trainer = DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=trainer_config,
    )

    result = trainer.train()
    logger.info(f"Training completed at step {result['global_step']}")


if __name__ == "__main__":
    main()
