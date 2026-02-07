"""DPO loss computation.

Implements the core DPO loss function from "Direct Preference Optimization:
Your Language Model is Secretly a Reward Model" (Rafailov et al., 2023),
along with the IPO variant (Azar et al., 2023) and conservative DPO with
label smoothing (Mitchell, 2023).
"""

import torch
import torch.nn.functional as F


def get_log_probs(
    per_token_logps: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_id_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-example log probabilities for chosen and rejected responses.

    Given interleaved chosen/rejected token-level log probs, masks out prompt
    tokens and sums over response tokens to get per-example log probabilities.

    Args:
        per_token_logps: Per-token log probs, shape (2*B, seq_len-1).
        attention_mask: Attention mask, shape (2*B, seq_len).
        prompt_id_lens: Prompt lengths, shape (2*B,).

    Returns:
        Tuple of (chosen_logps, rejected_logps), each shape (B,).
    """
    loss_masks = attention_mask.clone().bool()
    for mask, source_len in zip(loss_masks, prompt_id_lens):
        mask[:source_len] = False
    loss_masks = loss_masks[:, 1:]

    logprobs_sums = (per_token_logps * loss_masks).sum(-1)

    chosen_logps = logprobs_sums[0::2]
    rejected_logps = logprobs_sums[1::2]

    return chosen_logps, rejected_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    ipo: bool = False,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the DPO loss.

    Standard DPO: L = -log(sigmoid(beta * (log(pi(y_w|x)/pi(y_l|x)) - log(pi_ref(y_w|x)/pi_ref(y_l|x)))))
    IPO variant: L = (logits - 1/(2*beta))^2
    cDPO: adds label smoothing for noisy preference labels.

    Args:
        policy_chosen_logps: Policy log probs for chosen responses (B,).
        policy_rejected_logps: Policy log probs for rejected responses (B,).
        reference_chosen_logps: Reference log probs for chosen responses (B,).
        reference_rejected_logps: Reference log probs for rejected responses (B,).
        beta: Temperature parameter controlling deviation from reference.
        ipo: Whether to use IPO (Identity Preference Optimization) variant.
        label_smoothing: Label smoothing for cDPO (0 = standard DPO).

    Returns:
        Tuple of (loss, chosen_rewards, rejected_rewards):
            - loss: Scalar DPO loss.
            - chosen_rewards: Implicit reward for chosen responses (B,).
            - rejected_rewards: Implicit reward for rejected responses (B,).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    logits = pi_logratios - ref_logratios

    if ipo:
        # IPO: Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
        losses = (logits - 1 / (2 * beta)) ** 2
    else:
        # Standard DPO / cDPO: Eq. 3 of https://ericmitchell.ai/cdpo.pdf
        losses = (
            -F.logsigmoid(beta * logits) * (1 - label_smoothing)
            - F.logsigmoid(-beta * logits) * label_smoothing
        )

    loss = losses.mean()
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return loss, chosen_rewards, rejected_rewards
