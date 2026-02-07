"""Configuration loading and validation.

Loads YAML configuration files and merges with CLI overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "model": {
        "name_or_path": "Qwen/Qwen2.5-3B-Instruct",
        "dtype": "bf16",
        "trust_remote_code": True,
    },
    "data": {
        "train_files": [],
        "val_files": [],
        "chosen_key": "chosen",
        "rejected_key": "rejected",
        "prompt_key": "instruction",
        "max_length": 512,
        "num_workers": 4,
    },
    "dpo": {
        "beta": 0.1,
        "ipo": False,
        "label_smoothing": 0.0,
    },
    "training": {
        "train_batch_size": 16,
        "val_batch_size": 32,
        "learning_rate": 1e-6,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "num_epochs": 3,
        "max_steps": -1,
        "warmup_steps": 20,
        "lr_scheduler": "constant",
        "gradient_accumulation_steps": 1,
    },
    "eval": {
        "eval_steps": 100,
        "logging_steps": 1,
    },
    "checkpoint": {
        "save_steps": 500,
        "output_dir": "./output",
        "max_checkpoints": 3,
    },
    "seed": 42,
}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file, merged with defaults.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info(f"Loading config from: {config_path}")
    with open(path) as f:
        user_config = yaml.safe_load(f) or {}

    config = _deep_merge(DEFAULT_CONFIG, user_config)
    return config


def flatten_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a nested config into a single-level dict for the trainer.

    Args:
        config: Nested configuration dictionary.

    Returns:
        Flat dict with trainer-compatible keys.
    """
    flat = {}

    # DPO params
    flat["beta"] = config["dpo"]["beta"]
    flat["ipo"] = config["dpo"]["ipo"]
    flat["label_smoothing"] = config["dpo"]["label_smoothing"]

    # Training params
    for key in ["train_batch_size", "val_batch_size", "learning_rate", "weight_decay",
                "max_grad_norm", "num_epochs", "max_steps", "warmup_steps",
                "lr_scheduler", "gradient_accumulation_steps"]:
        flat[key] = config["training"][key]

    # Eval params
    flat["eval_steps"] = config["eval"]["eval_steps"]
    flat["logging_steps"] = config["eval"]["logging_steps"]

    # Checkpoint params
    flat["save_steps"] = config["checkpoint"]["save_steps"]
    flat["output_dir"] = config["checkpoint"]["output_dir"]
    flat["max_checkpoints"] = config["checkpoint"]["max_checkpoints"]

    return flat
