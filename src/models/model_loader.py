"""Model and tokenizer loading for DPO training.

Loads a pretrained causal language model and tokenizer, with support
for different precision modes and optional gradient checkpointing.
"""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def load_model_and_tokenizer(
    model_name_or_path: str,
    dtype: str = "bf16",
    trust_remote_code: bool = True,
    gradient_checkpointing: bool = False,
    device_map: Optional[str] = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a pretrained model and tokenizer.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        dtype: Model precision ('bf16', 'fp16', 'fp32').
        trust_remote_code: Whether to trust remote code in model config.
        gradient_checkpointing: Enable gradient checkpointing to save memory.
        device_map: Device mapping strategy (e.g., 'auto', 'cpu', None).

    Returns:
        Tuple of (model, tokenizer).
    """
    torch_dtype = DTYPE_MAP.get(dtype, torch.bfloat16)
    logger.info(f"Loading model from: {model_name_or_path} (dtype={dtype})")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        device_map=device_map,
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model loaded: {num_params:,} total params, {trainable_params:,} trainable")

    return model, tokenizer
