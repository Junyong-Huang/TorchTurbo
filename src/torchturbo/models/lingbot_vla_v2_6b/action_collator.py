"""Action collator for LingBot-VLA-V2 6B SFT batches.

The VLA batch has three action-side fields outside the packed text contract:
the padded joint state, the action chunk and the action loss mask. The
collator pads state/action tensors to the checkpoint widths
(``max_state_dim=55``, ``max_action_dim=55``, ``chunk_size=50``) and builds the
boolean ``actions_mask`` consumed by the flow-matching head.

Official reference: ``lingbotvla/data/vla_data/utils.py`` pads the state and
actions with ``F.pad`` and derives ``chunk_joint_mask`` by repeating the
per-dimension ``action_joint_mask`` over the chunk. The official policy
forward consumes that dim-only mask; the per-step ``action_is_pad`` field is
computed but not applied to the loss. This collator folds both signals into
``actions_mask`` so that action steps past the episode end are excluded too.
For fully valid chunks -- the common case -- the two masks are identical.

The collator only owns the action fields. Text and media fields are padded by
the multimodal/text collators and travel alongside.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from .configuration_lingbot_vla_v2_6b import LingbotVLAV2Config


class LingbotVLAV2ActionCollator:
    """Pad VLA state/action samples and build the flow-matching loss mask.

    Args:
        config: VLA config fixing ``max_state_dim``, ``max_action_dim`` and
            ``chunk_size``.
        dtype: Floating dtype of the collated state and action tensors.

    Sample contract:

    * ``state``: ``[state_dim]`` float tensor, ``1 <= state_dim <=
      max_state_dim``.
    * ``actions``: ``[n_steps, action_dim]`` float tensor, ``1 <= n_steps <=
      chunk_size`` and ``1 <= action_dim <= max_action_dim``.
    * ``action_is_pad``: optional ``[n_steps]`` bool tensor, True for steps
      past the episode end.

    Batch contract (the model's ``VLA_INPUT_KEYS``):

    * ``state``: ``[batch, max_state_dim]``, zero padded.
    * ``actions``: ``[batch, chunk_size, max_action_dim]``, zero padded.
    * ``actions_mask``: ``[batch, chunk_size, max_action_dim]`` bool, True
      where the action element is supervised: its dimension is a real joint
      dimension and its step is inside the episode.
    """

    def __init__(
        self,
        config: LingbotVLAV2Config,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.dtype = dtype

    def __call__(
        self, samples: Sequence[Mapping[str, Any]]
    ) -> dict[str, Tensor]:
        """Pad a list of VLA samples into one action batch.

        Args:
            samples: Per-sample mappings with ``state``, ``actions`` and an
                optional ``action_is_pad`` entry.

        Returns:
            The padded ``state`` / ``actions`` tensors and the
            ``actions_mask`` loss mask.

        Raises:
            ValueError: If the batch is empty, a sample violates the input
                contract, or no action element is supervised.
        """
        if len(samples) == 0:
            raise ValueError("the action collator needs at least one sample")

        batch_size = len(samples)
        max_state_dim = self.config.max_state_dim
        max_action_dim = self.config.max_action_dim
        chunk_size = self.config.chunk_size

        state = torch.zeros(batch_size, max_state_dim, dtype=self.dtype)
        actions = torch.zeros(
            batch_size, chunk_size, max_action_dim, dtype=self.dtype
        )
        actions_mask = torch.zeros(
            batch_size, chunk_size, max_action_dim, dtype=torch.bool
        )

        for index, sample in enumerate(samples):
            sample_state = self._check_state(sample["state"], index)
            sample_actions, action_is_pad = self._check_actions(
                sample["actions"], sample.get("action_is_pad"), index
            )
            num_steps, action_dim = sample_actions.shape
            step_mask = torch.ones(num_steps, dtype=torch.bool)
            if action_is_pad is not None:
                step_mask = ~action_is_pad

            state[index, : sample_state.numel()] = sample_state.to(
                device="cpu", dtype=self.dtype
            )
            actions[index, :num_steps, :action_dim] = sample_actions.to(
                device="cpu", dtype=self.dtype
            )
            actions_mask[index, :num_steps, :action_dim] = step_mask[:, None]

        if not actions_mask.any():
            raise ValueError(
                "the action batch supervises no action element; check "
                "actions/action_is_pad"
            )
        return {
            "state": state,
            "actions": actions,
            "actions_mask": actions_mask,
        }

    def _check_state(self, state: Tensor, index: int) -> Tensor:
        if not isinstance(state, Tensor) or state.ndim != 1:
            raise ValueError(
                f"sample {index}: state must be a 1-D tensor, got "
                f"{type(state).__name__} with shape "
                f"{tuple(state.shape) if isinstance(state, Tensor) else '?'}"
            )
        if not state.is_floating_point():
            raise ValueError(
                f"sample {index}: state must be floating point, got "
                f"{state.dtype}"
            )
        if state.numel() == 0 or state.numel() > self.config.max_state_dim:
            raise ValueError(
                f"sample {index}: state dimension must be in "
                f"[1, max_state_dim={self.config.max_state_dim}], got "
                f"{state.numel()}"
            )
        return state

    def _check_actions(
        self,
        actions: Tensor,
        action_is_pad: Tensor | None,
        index: int,
    ) -> tuple[Tensor, Tensor | None]:
        if not isinstance(actions, Tensor) or actions.ndim != 2:
            raise ValueError(
                f"sample {index}: actions must be a 2-D [chunk, action_dim] "
                f"tensor, got {type(actions).__name__} with shape "
                f"{tuple(actions.shape) if isinstance(actions, Tensor) else '?'}"
            )
        if not actions.is_floating_point():
            raise ValueError(
                f"sample {index}: actions must be floating point, got "
                f"{actions.dtype}"
            )
        num_steps, action_dim = actions.shape
        if num_steps == 0 or num_steps > self.config.chunk_size:
            raise ValueError(
                f"sample {index}: action steps must be in "
                f"[1, chunk_size={self.config.chunk_size}], got {num_steps}"
            )
        if action_dim == 0 or action_dim > self.config.max_action_dim:
            raise ValueError(
                f"sample {index}: action dimension must be in "
                f"[1, max_action_dim={self.config.max_action_dim}], got "
                f"{action_dim}"
            )

        if action_is_pad is None:
            return actions, None
        if not isinstance(action_is_pad, Tensor):
            raise ValueError(
                f"sample {index}: action_is_pad must be a bool tensor, got "
                f"{type(action_is_pad).__name__}"
            )
        if action_is_pad.dtype != torch.bool:
            raise ValueError(
                f"sample {index}: action_is_pad must be bool, got "
                f"{action_is_pad.dtype}"
            )
        if tuple(action_is_pad.shape) != (num_steps,):
            raise ValueError(
                f"sample {index}: action_is_pad must be shaped "
                f"[{num_steps}], got {tuple(action_is_pad.shape)}"
            )
        return actions, action_is_pad


__all__ = ["LingbotVLAV2ActionCollator"]
