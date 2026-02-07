"""Tests for data loading and collation."""

import torch

from src.data.collator import DPODataCollator


class MockTokenizer:
    """Minimal tokenizer mock for testing."""
    pad_token_id = 0


def test_collator_shapes():
    """Test that DPODataCollator produces correct output shapes."""
    collator = DPODataCollator(tokenizer=MockTokenizer(), max_length=8)

    batch = [
        {
            "chosen_ids": [1, 2, 3, 4, 5],
            "c_mask": [1, 1, 1, 1, 1],
            "reject_ids": [1, 2, 6, 7],
            "r_mask": [1, 1, 1, 1],
            "prompt_ids_lens": 2,
        },
        {
            "chosen_ids": [1, 3, 4, 5, 6, 7],
            "c_mask": [1, 1, 1, 1, 1, 1],
            "reject_ids": [1, 3, 8],
            "r_mask": [1, 1, 1],
            "prompt_ids_lens": 2,
        },
    ]

    result = collator(batch)

    assert result["input_ids"].shape == (4, 8)  # 2 pairs * 2 = 4, padded to 8
    assert result["attention_mask"].shape == (4, 8)
    assert result["prompt_id_lens"].shape == (4,)
    assert result["position_ids"].shape == (4, 8)


def test_collator_interleaving():
    """Test that chosen and rejected are properly interleaved."""
    collator = DPODataCollator(tokenizer=MockTokenizer(), max_length=4)

    batch = [
        {
            "chosen_ids": [10, 20],
            "c_mask": [1, 1],
            "reject_ids": [30, 40],
            "r_mask": [1, 1],
            "prompt_ids_lens": 1,
        },
    ]

    result = collator(batch)

    # Even indices = chosen, odd indices = rejected
    assert result["input_ids"][0, 0].item() == 10  # chosen
    assert result["input_ids"][1, 0].item() == 30  # rejected
