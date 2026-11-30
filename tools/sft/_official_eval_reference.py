"""Official reference for the LingBot-VLA-V2 downstream evaluation.

Transcribed from ``Robbyant/lingbot-vla-v2`` at commit
``be969b8fd117fb70550c5d4bf4bc328211b5b1b6``:

* ``lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py``
  (``FlowMatchingV2.sample_actions``, ``FlowMatchingV2.predict_velocity``,
  and the flow-matching reduction in ``FlowMatchingV2.forward``)
* ``lingbotvla/models/vla/lingbot_vla/utils.py``
  (``create_sinusoidal_pos_embedding``)

The official sampler integrates the velocity field from ``t = 1`` to
``t = 0`` with ``num_steps`` Euler steps of size ``dt = -1 / num_steps``:

    dt = -1.0 / num_steps
    x_t = noise
    time = 1.0
    while time >= -dt / 2:
        v_t = predict_velocity(state, x_t, time)
        x_t = x_t + dt * v_t
        time = time + dt

This module reproduces the loop and the suffix embedding composition with
plain tensor operations over the projection weights, without importing the
TorchTurbo action head, so the verification script compares two independent
code paths.

CPU scope: the token-MoE action expert stack is not built, so both paths feed
the suffix embeddings to ``action_out_proj`` (the head's projection-only
branch) instead of the expert output. The official sampler also reuses the
Qwen3-VL prefix KV cache; the reference reproduces only the suffix half.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

TIME_EMBEDDING_MIN_PERIOD = 4e-3
TIME_EMBEDDING_MAX_PERIOD = 4.0
IGNORE_INDEX = -100


def sinusoidal_time_embedding(
    time: Tensor,
    dimension: int,
    *,
    min_period: float = TIME_EMBEDDING_MIN_PERIOD,
    max_period: float = TIME_EMBEDDING_MAX_PERIOD,
) -> Tensor:
    """Build the official sine-cosine flow-matching time embedding.

    Args:
        time: Flow-matching time shaped ``[batch]``.
        dimension: Embedding width; must be even.
        min_period: Shortest sine period.
        max_period: Longest sine period.

    Returns:
        Embedding shaped ``[batch, dimension]`` in float32.

    Raises:
        ValueError: If ``dimension`` is odd or ``time`` is not one-dimensional.
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError(
            "the time tensor is expected to be shaped [batch], got "
            f"{tuple(time.shape)}"
        )
    fraction = torch.linspace(
        0.0, 1.0, dimension // 2, dtype=torch.float32, device=time.device
    )
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time.float()[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def suffix_velocity(
    state: Tensor,
    noisy_actions: Tensor,
    time: Tensor,
    projections: Any,
    *,
    chunk_size: int,
) -> Tensor:
    """Predict the flow-matching velocity from the suffix embeddings.

    Args:
        state: Padded joint state ``[batch, max_state_dim]``.
        noisy_actions: Flow-matching interpolant
            ``[batch, chunk_size, max_action_dim]``.
        time: Flow-matching time ``[batch]``.
        projections: The five action-head projections
            (``state_proj``, ``action_in_proj``, ``action_out_proj``,
            ``action_time_mlp_in``, ``action_time_mlp_out``).
        chunk_size: Action horizon; the output projection consumes the last
            ``chunk_size`` suffix positions.

    Returns:
        Velocity shaped ``[batch, chunk_size, max_action_dim]``.
    """
    state_embedding = projections.state_proj(state)
    time_embedding = sinusoidal_time_embedding(
        time, projections.action_in_proj.out_features
    ).to(dtype=noisy_actions.dtype)
    action_embedding = projections.action_in_proj(noisy_actions)
    time_tokens = time_embedding[:, None, :].expand(
        -1, action_embedding.shape[1], -1
    )
    action_time = torch.cat([action_embedding, time_tokens], dim=-1)
    action_time = F.silu(projections.action_time_mlp_in(action_time))
    action_time = projections.action_time_mlp_out(action_time)
    suffix = torch.cat([state_embedding[:, None, :], action_time], dim=1)
    return projections.action_out_proj(suffix[:, -chunk_size:])


def sample_actions(
    state: Tensor,
    noise: Tensor,
    projections: Any,
    *,
    num_steps: int,
    chunk_size: int,
) -> tuple[Tensor, int]:
    """Integrate the velocity field with the official Euler loop.

    Args:
        state: Padded joint state ``[batch, max_state_dim]``.
        noise: Initial action noise ``[batch, chunk_size, max_action_dim]``.
        projections: The five action-head projections.
        num_steps: Official ``config.num_steps`` Euler steps.
        chunk_size: Action horizon.

    Returns:
        A tuple of the integrated action chunk and the number of Euler steps
        the loop executed, which must equal ``num_steps``.

    Raises:
        ValueError: If ``num_steps`` is not positive or the shapes disagree.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if noise.ndim != 3:
        raise ValueError(
            "noise must be shaped [batch, chunk_size, max_action_dim], got "
            f"{tuple(noise.shape)}"
        )
    dt = torch.tensor(
        -1.0 / num_steps, dtype=noise.dtype, device=noise.device
    )
    x_t = noise
    time = torch.tensor(1.0, dtype=noise.dtype, device=noise.device)
    steps = 0
    while time >= -dt / 2:
        steps += 1
        velocity = suffix_velocity(
            state,
            x_t,
            time.expand(noise.shape[0]),
            projections,
            chunk_size=chunk_size,
        )
        x_t = x_t + dt * velocity
        time = time + dt
    return x_t, steps


def flow_matching_mse(
    velocity: Tensor,
    noise: Tensor,
    actions: Tensor,
    *,
    action_dim: int,
    actions_mask: Tensor | None = None,
) -> Tensor:
    """Compute the official flow-matching velocity loss.

    Args:
        velocity: Predicted velocity ``[batch, chunk, max_action_dim]``.
        noise: Flow-matching noise with the action shape.
        actions: Ground-truth action chunk with the action shape.
        action_dim: Loss-bearing leading dimensions used when no mask is
            supplied.
        actions_mask: Optional boolean mask over the action elements.

    Returns:
        The official mean loss: the leading ``action_dim`` dimensions of the
        per-element MSE, or the mask-weighted mean when a mask is supplied.
    """
    velocity_target = noise - actions
    elementwise = F.mse_loss(velocity_target, velocity, reduction="none")
    if actions_mask is None:
        return elementwise[:, :, :action_dim].mean()
    mask = actions_mask.to(dtype=elementwise.dtype)
    return (elementwise * mask).sum() / mask.sum().clamp(min=1)


def language_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> Tensor:
    """Compute the standard masked causal language cross-entropy.

    Args:
        logits: Backbone logits ``[batch, seq, vocab]``.
        labels: Supervised token ids ``[batch, seq]``; ``ignore_index`` marks
            masked positions.
        ignore_index: Label value excluded from the loss.

    Returns:
        The mean cross-entropy over the supervised shifted positions.

    Raises:
        ValueError: If the logits or labels have an incompatible shape.
    """
    if logits.ndim != 3:
        raise ValueError(
            "logits must be [batch, seq, vocab], got shape "
            f"{tuple(logits.shape)}"
        )
    if tuple(labels.shape) != tuple(logits.shape[:2]):
        raise ValueError(
            f"labels must be shaped {tuple(logits.shape[:2])}, got "
            f"{tuple(labels.shape)}"
        )
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(
        shift_logits, shift_labels, ignore_index=ignore_index
    )


__all__ = [
    "IGNORE_INDEX",
    "TIME_EMBEDDING_MAX_PERIOD",
    "TIME_EMBEDDING_MIN_PERIOD",
    "flow_matching_mse",
    "language_cross_entropy",
    "sample_actions",
    "sinusoidal_time_embedding",
    "suffix_velocity",
]
