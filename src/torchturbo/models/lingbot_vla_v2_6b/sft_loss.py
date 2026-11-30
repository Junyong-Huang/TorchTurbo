"""Combined SFT loss for LingBot-VLA-V2 6B.

The VLA policy is not a plain causal language model: the SFT objective adds the
language cross-entropy over the supervised answer tokens and the flow-matching
action loss over the supervised action elements. Both masks come from the SFT
collator:

* ``labels`` is ``-100`` on prompt, image and padding tokens and holds the
  answer token ids everywhere else.
* ``actions_mask`` is ``False`` on padded action steps and padded action
  dimensions.

The reduction mirrors the official policy: the language term averages over the
supervised tokens, the action term averages over the supervised action
elements, and the two means are combined with explicit weights. Action-only
samples keep a valid total loss because a completely masked language term
contributes a differentiable zero.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .action_head import FlowMatchingActionHead
from .sft_data import IGNORE_INDEX

DEFAULT_LANGUAGE_LOSS_WEIGHT = 1.0
DEFAULT_ACTION_LOSS_WEIGHT = 1.0


def language_cross_entropy(
    logits: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor]:
    """Compute the masked causal language loss.

    Args:
        logits: Backbone logits ``[batch, seq, vocab]``.
        labels: Supervised token ids ``[batch, seq]``; ``-100`` marks tokens
            that do not contribute to the loss.

    Returns:
        A tuple of the mean loss over supervised tokens and the number of
        supervised targets. With no supervised target the loss is a
        differentiable zero and the count is zero, so the combined objective
        still reduces to the action term.

    Raises:
        ValueError: If the logits or labels have an incompatible shape.
    """
    if logits.ndim != 3:
        raise ValueError(
            f"logits must be [batch, seq, vocab], got shape {tuple(logits.shape)}"
        )
    if tuple(labels.shape) != tuple(logits.shape[:2]):
        raise ValueError(
            f"labels must be shaped {tuple(logits.shape[:2])}, got "
            f"{tuple(labels.shape)}"
        )
    # A causal LM predicts token t from position t-1; the shift also drops the
    # prompt token at position 0, which is never supervised.
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    supervised = shift_labels != IGNORE_INDEX
    count = supervised.sum()
    if int(count) == 0:
        return logits.sum() * 0.0, count
    loss = F.cross_entropy(
        shift_logits.reshape(-1, logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    return loss / count, count


class LingbotVLAV2SFTLoss:
    """Combine the language loss and the flow-matching action loss.

    Args:
        action_head: Flow-matching head owned by the VLA model.
        language_loss_weight: Weight of the language cross-entropy.
        action_loss_weight: Weight of the flow-matching action loss.

    Raises:
        ValueError: If a weight is negative or both weights are zero.
    """

    def __init__(
        self,
        action_head: FlowMatchingActionHead,
        *,
        language_loss_weight: float = DEFAULT_LANGUAGE_LOSS_WEIGHT,
        action_loss_weight: float = DEFAULT_ACTION_LOSS_WEIGHT,
    ) -> None:
        if language_loss_weight < 0:
            raise ValueError(
                "language_loss_weight must be non-negative, got "
                f"{language_loss_weight}"
            )
        if action_loss_weight < 0:
            raise ValueError(
                "action_loss_weight must be non-negative, got "
                f"{action_loss_weight}"
            )
        if language_loss_weight == 0 and action_loss_weight == 0:
            raise ValueError(
                "at least one SFT loss weight must be positive"
            )
        self.action_head = action_head
        self.language_loss_weight = language_loss_weight
        self.action_loss_weight = action_loss_weight

    def __call__(
        self,
        logits: Tensor,
        labels: Tensor,
        state: Tensor,
        actions: Tensor,
        actions_mask: Tensor,
        *,
        hidden_states: Tensor | None = None,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> dict[str, Any]:
        """Compute the combined SFT loss.

        Args:
            logits: Backbone logits ``[batch, seq, vocab]``.
            labels: Language loss mask and targets ``[batch, seq]``.
            state: Padded joint state ``[batch, max_state_dim]``.
            actions: Padded ground-truth action chunk
                ``[batch, chunk_size, max_action_dim]``.
            actions_mask: Boolean action loss mask with the action shape.
            hidden_states: Optional action-expert output; when omitted the head
                uses its suffix embeddings, the CPU projection-only path.
            noise: Optional flow-matching noise for determinism.
            time: Optional flow-matching time for determinism.

        Returns:
            ``loss`` (differentiable total), ``language_loss``,
            ``action_loss`` and detached ``metrics`` with both mask counts.
        """
        language_loss, language_count = language_cross_entropy(logits, labels)
        action_output = self.action_head(
            state,
            actions,
            noise=noise,
            time=time,
            hidden_states=hidden_states,
            actions_mask=actions_mask,
        )
        action_loss = action_output["loss"]
        total_loss = (
            self.language_loss_weight * language_loss
            + self.action_loss_weight * action_loss
        )
        return {
            "loss": total_loss,
            "language_loss": language_loss,
            "action_loss": action_loss,
            "metrics": {
                "loss": total_loss.detach(),
                "language_loss": language_loss.detach(),
                "action_loss": action_loss.detach(),
                "language_token_count": language_count.detach(),
                "action_element_count": action_output["metrics"][
                    "valid_action_count"
                ],
            },
        }


__all__ = [
    "DEFAULT_ACTION_LOSS_WEIGHT",
    "DEFAULT_LANGUAGE_LOSS_WEIGHT",
    "LingbotVLAV2SFTLoss",
    "language_cross_entropy",
]
