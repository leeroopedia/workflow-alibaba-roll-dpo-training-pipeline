"""Dataset loading and preprocessing for DPO preference data.

Handles loading JSON preference datasets, tokenizing chosen and rejected
response pairs, and filtering by sequence length.
"""

import logging
from typing import Callable, Dict, List, Optional

import datasets
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def build_conversation(instruction: str, response: Optional[str] = None) -> List[Dict[str, str]]:
    """Build a chat conversation from instruction and optional response.

    Args:
        instruction: The user instruction/prompt.
        response: Optional assistant response.

    Returns:
        List of message dicts with 'role' and 'content' keys.
    """
    conversation = [{"role": "user", "content": instruction}]
    if response is not None:
        conversation.append({"role": "assistant", "content": response})
    return conversation


def get_encode_function(
    tokenizer: PreTrainedTokenizer,
    prompt_key: str = "instruction",
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
) -> Callable:
    """Create an encoding function for DPO preference data.

    The encoding function tokenizes each example into chosen and rejected
    sequences, computing prompt lengths for loss masking.

    Args:
        tokenizer: HuggingFace tokenizer with chat template support.
        prompt_key: Dataset key for the prompt/instruction field.
        chosen_key: Dataset key for the preferred response.
        rejected_key: Dataset key for the rejected response.

    Returns:
        A callable that encodes batched dataset examples.
    """
    def apply_chat_template(conversation: List[Dict[str, str]]) -> str:
        """Apply the tokenizer's chat template to a conversation."""
        return tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=(len(conversation) == 1)
        )

    def encode_function(examples: Dict[str, List]) -> Dict[str, List]:
        instructions = examples[prompt_key]
        chosens = examples[chosen_key]
        rejecteds = examples[rejected_key]

        prompt_texts = []
        chosen_texts = []
        rejected_texts = []

        for inst, chosen, rejected in zip(instructions, chosens, rejecteds):
            prompt_conv = build_conversation(inst)
            chosen_conv = build_conversation(inst, chosen)
            rejected_conv = build_conversation(inst, rejected)

            prompt_texts.append(apply_chat_template(prompt_conv))
            chosen_texts.append(apply_chat_template(chosen_conv))
            rejected_texts.append(apply_chat_template(rejected_conv))

        prompt_encodings = tokenizer(prompt_texts)
        prompt_ids_lens = [len(ids) for ids in prompt_encodings["input_ids"]]

        chosen_encodings = tokenizer(chosen_texts)
        rejected_encodings = tokenizer(rejected_texts)

        return {
            "chosen_ids": chosen_encodings["input_ids"],
            "c_mask": chosen_encodings["attention_mask"],
            "reject_ids": rejected_encodings["input_ids"],
            "r_mask": rejected_encodings["attention_mask"],
            "prompt_ids_lens": prompt_ids_lens,
        }

    return encode_function


def preprocess_dataset(
    dataset: datasets.Dataset,
    max_length: int,
    encode_function: Callable,
    num_proc: int = 4,
) -> datasets.Dataset:
    """Preprocess a preference dataset by tokenizing and filtering.

    Args:
        dataset: Raw HuggingFace dataset with preference pairs.
        max_length: Maximum sequence length for filtering.
        encode_function: Encoding function from get_encode_function().
        num_proc: Number of parallel workers for processing.

    Returns:
        Preprocessed dataset with tokenized chosen/rejected pairs.
    """
    logger.info(f"Encoding dataset: {dataset}")
    dataset = dataset.map(
        encode_function,
        batched=True,
        num_proc=num_proc,
        desc="Encoding dataset",
        load_from_cache_file=False,
    )
    dataset = dataset.filter(
        lambda x: len(x["chosen_ids"]) <= max_length and len(x["reject_ids"]) <= max_length,
        num_proc=num_proc,
        desc="Filtering by sequence length",
    )
    logger.info(f"After filtering: {dataset}")
    return dataset


def load_preference_dataset(
    file_paths: List[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    prompt_key: str = "instruction",
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
    num_proc: int = 4,
) -> datasets.Dataset:
    """Load and preprocess a preference dataset from JSON files.

    Args:
        file_paths: List of paths to JSON data files.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length for filtering.
        prompt_key: Dataset key for prompts.
        chosen_key: Dataset key for preferred responses.
        rejected_key: Dataset key for rejected responses.
        num_proc: Number of parallel workers.

    Returns:
        Preprocessed HuggingFace Dataset ready for training.
    """
    logger.info(f"Loading dataset from: {file_paths}")
    dataset = datasets.load_dataset("json", data_files=file_paths)["train"]

    encode_fn = get_encode_function(
        tokenizer=tokenizer,
        prompt_key=prompt_key,
        chosen_key=chosen_key,
        rejected_key=rejected_key,
    )
    dataset = preprocess_dataset(dataset, max_length, encode_fn, num_proc)
    return dataset
