"""Data collator for DPO preference pairs.

Pads and interleaves chosen/rejected sequences into batches suitable
for the DPO training loop, where batch dimension alternates between
chosen and rejected examples.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class DPODataCollator:
    """Collator that pads and interleaves chosen/rejected pairs for DPO.

    For a batch of B preference pairs, produces tensors of shape (2*B, seq_len)
    where even indices are chosen and odd indices are rejected.

    Args:
        tokenizer: Tokenizer for pad token ID.
        max_length: Maximum sequence length for padding.
    """

    tokenizer: PreTrainedTokenizerBase
    max_length: Optional[int] = None

    def pad_sequences(self, sequences: List[List[int]], pad_value: int = 0) -> torch.Tensor:
        """Pad a list of variable-length sequences to max_length.

        Args:
            sequences: List of token ID lists.
            pad_value: Value to use for padding.

        Returns:
            Padded tensor of shape (batch_size, max_length).
        """
        padded = [seq + [pad_value] * (self.max_length - len(seq)) for seq in sequences]
        return torch.tensor(padded)

    def concatenated_inputs(
        self,
        chosen_ids: torch.Tensor,
        c_mask: torch.Tensor,
        reject_ids: torch.Tensor,
        r_mask: torch.Tensor,
        prompt_id_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Interleave chosen and rejected sequences.

        Args:
            chosen_ids: Chosen token IDs (B, seq_len).
            c_mask: Chosen attention mask (B, seq_len).
            reject_ids: Rejected token IDs (B, seq_len).
            r_mask: Rejected attention mask (B, seq_len).
            prompt_id_lens: Prompt lengths (B,).

        Returns:
            Tuple of (input_ids, attention_mask, prompt_id_lens) each with
            batch dimension 2*B, alternating chosen/rejected.
        """
        batch_size = len(prompt_id_lens)
        input_ids = torch.stack((chosen_ids, reject_ids), dim=1).view(2 * batch_size, -1)
        att_masks = torch.stack((c_mask, r_mask), dim=1).view(2 * batch_size, -1)
        prompt_lens = torch.stack((prompt_id_lens, prompt_id_lens), dim=1).view(2 * batch_size)
        return input_ids, att_masks, prompt_lens

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate a batch of preference examples.

        Args:
            batch: List of dicts with chosen_ids, c_mask, reject_ids, r_mask, prompt_ids_lens.

        Returns:
            Dict with input_ids, attention_mask, prompt_id_lens, position_ids tensors.
        """
        chosen_ids = [item["chosen_ids"] for item in batch]
        c_mask = [item["c_mask"] for item in batch]
        reject_ids = [item["reject_ids"] for item in batch]
        r_mask = [item["r_mask"] for item in batch]
        prompt_ids_lens = [item["prompt_ids_lens"] for item in batch]

        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        chosen_ids = self.pad_sequences(chosen_ids, pad_value=pad_token_id)
        c_mask = self.pad_sequences(c_mask)
        reject_ids = self.pad_sequences(reject_ids, pad_value=pad_token_id)
        r_mask = self.pad_sequences(r_mask)
        prompt_ids_lens = torch.tensor(prompt_ids_lens)

        input_ids, attention_mask, prompt_id_lens = self.concatenated_inputs(
            chosen_ids, c_mask, reject_ids, r_mask, prompt_ids_lens
        )
        position_ids = torch.clip(torch.cumsum(attention_mask, dim=-1) - 1, min=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "prompt_id_lens": prompt_id_lens,
            "position_ids": position_ids,
        }
