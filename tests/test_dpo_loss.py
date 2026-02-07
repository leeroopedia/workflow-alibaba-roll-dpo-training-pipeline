"""Tests for DPO loss computation."""

import torch

from src.training.dpo_loss import dpo_loss, get_log_probs


def test_dpo_loss_basic():
    """Test that DPO loss produces valid output shapes and values."""
    batch_size = 4
    policy_chosen = torch.randn(batch_size)
    policy_rejected = torch.randn(batch_size) - 1.0  # Lower than chosen
    ref_chosen = torch.randn(batch_size)
    ref_rejected = torch.randn(batch_size) - 1.0

    loss, chosen_rewards, rejected_rewards = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1,
    )

    assert loss.shape == ()
    assert chosen_rewards.shape == (batch_size,)
    assert rejected_rewards.shape == (batch_size,)
    assert loss.item() >= 0, "DPO loss should be non-negative"


def test_dpo_loss_ipo():
    """Test IPO variant produces valid loss."""
    batch_size = 4
    policy_chosen = torch.randn(batch_size)
    policy_rejected = torch.randn(batch_size)
    ref_chosen = torch.randn(batch_size)
    ref_rejected = torch.randn(batch_size)

    loss, chosen_rewards, rejected_rewards = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected,
        beta=0.1, ipo=True,
    )

    assert loss.shape == ()
    assert loss.item() >= 0, "IPO loss should be non-negative"


def test_dpo_loss_label_smoothing():
    """Test that label smoothing modifies the loss."""
    batch_size = 4
    torch.manual_seed(42)
    policy_chosen = torch.randn(batch_size)
    policy_rejected = torch.randn(batch_size)
    ref_chosen = torch.randn(batch_size)
    ref_rejected = torch.randn(batch_size)

    loss_no_smooth, _, _ = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected,
        beta=0.1, label_smoothing=0.0,
    )
    loss_with_smooth, _, _ = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected,
        beta=0.1, label_smoothing=0.1,
    )

    # Losses should differ when label smoothing is applied
    assert not torch.isclose(loss_no_smooth, loss_with_smooth), \
        "Label smoothing should change the loss value"


def test_get_log_probs():
    """Test log prob extraction from interleaved chosen/rejected."""
    batch_size = 2  # 2 preference pairs -> 4 sequences
    seq_len = 10
    per_token_logps = torch.randn(2 * batch_size, seq_len - 1)
    attention_mask = torch.ones(2 * batch_size, seq_len)
    prompt_id_lens = torch.tensor([3, 3, 4, 4])

    chosen_logps, rejected_logps = get_log_probs(per_token_logps, attention_mask, prompt_id_lens)

    assert chosen_logps.shape == (batch_size,)
    assert rejected_logps.shape == (batch_size,)


def test_perfect_policy_low_loss():
    """Test that a policy strongly preferring chosen has low loss."""
    batch_size = 8
    # Policy strongly prefers chosen over rejected
    policy_chosen = torch.ones(batch_size) * 10.0
    policy_rejected = torch.ones(batch_size) * -10.0
    # Reference is neutral
    ref_chosen = torch.zeros(batch_size)
    ref_rejected = torch.zeros(batch_size)

    loss, chosen_rewards, rejected_rewards = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1,
    )

    assert loss.item() < 0.1, "Loss should be low when policy strongly prefers chosen"
    assert (chosen_rewards > rejected_rewards).all(), "Chosen rewards should exceed rejected rewards"
