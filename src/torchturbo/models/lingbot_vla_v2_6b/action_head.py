"""Flow-matching action head for LingBot-VLA-V2 6B.

The VLA policy is not a causal LM: the loss lives on an action chunk predicted
by a flow-matching head. The head has two halves:

``embed_suffix``
    Projects the padded joint state and the noisy action chunk, fuses the
    flow-matching time embedding into every action token, and returns the
    suffix token sequence that the action expert consumes. The first suffix
    token is the state token; the remaining ``chunk_size`` tokens are the
    action tokens.
``forward``
    Samples noise/time (unless supplied), builds the flow-matching
    interpolant, takes the action-expert hidden states over the suffix span,
    projects the last ``chunk_size`` positions back to ``max_action_dim``, and
    returns the action dictionary with the flow-matching loss against the
    ``noise - actions`` velocity target.

Shapes mirror the checkpoint and the official implementation in
``lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py``
(``FlowMatchingV2.forward`` and ``LingbotVlaV2Policy.forward``):

* state: ``[batch, max_state_dim]`` (55 for the released checkpoint).
* action chunk: ``[batch, chunk_size, max_action_dim]`` (50 x 55).
* suffix embeddings: ``[batch, 1 + chunk_size, expert_hidden_size]`` (768).
* predicted velocity: ``[batch, chunk_size, max_action_dim]``.

``action_dim`` only slices the loss-bearing action dimensions (8 for an
8-dimension embodiment). The projections stay ``max_action_dim`` wide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .configuration_lingbot_vla_v2_6b import LingbotVLAV2Config

# Flow-matching time embedding periods, matching the official head.
TIME_EMBEDDING_MIN_PERIOD = 4e-3
TIME_EMBEDDING_MAX_PERIOD = 4.0

# Beta distribution used by the official ``sample_time``. The sampled value is
# squeezed away from the endpoints so ``log(1 - t)`` style terms stay finite.
TIME_BETA_ALPHA = 1.5
TIME_BETA_BETA = 1.0
TIME_EPSILON = 0.001

# Flow-matching objectives accepted by the official policy: MSE (``fm``) and
# L1 (``L1_fm``).
FLOW_MATCHING_LOSS_TYPES = ("fm", "L1_fm")


def sample_beta(alpha: float, beta: float, batch_size: int, device: Any) -> Tensor:
    """Draw a batch from a Beta distribution with the official sampling scheme.

    Args:
        alpha: First shape parameter.
        beta: Second shape parameter.
        batch_size: Number of samples.
        device: Torch device of the returned tensor.

    Returns:
        Tensor shaped ``[batch_size]`` with values in ``(0, 1)``.
    """
    gamma1 = torch.rand((batch_size,), device=device).pow(1 / alpha)
    gamma2 = torch.rand((batch_size,), device=device).pow(1 / beta)
    return gamma1 / (gamma1 + gamma2)


def sinusoidal_time_embedding(
    time: Tensor,
    dimension: int,
    *,
    min_period: float = TIME_EMBEDDING_MIN_PERIOD,
    max_period: float = TIME_EMBEDDING_MAX_PERIOD,
) -> Tensor:
    """Build the sine-cosine flow-matching time embedding.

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
        raise ValueError(f"time embedding dimension ({dimension}) must be even")
    if time.ndim != 1:
        raise ValueError(
            "flow-matching time must be one-dimensional [batch], got shape "
            f"{tuple(time.shape)}"
        )

    fraction = torch.linspace(
        0.0, 1.0, dimension // 2, dtype=torch.float32, device=time.device
    )
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time.float()[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


@dataclass(frozen=True)
class ActionHeadProjections:
    """The five flow-matching projection modules.

    The released checkpoint stores them as ``model.state_proj``,
    ``model.action_in_proj``, ``model.action_out_proj``,
    ``model.action_time_mlp_in`` and ``model.action_time_mlp_out``. Keeping the
    modules in this container lets the head run without the 4B backbone while
    ``LingbotVLAV2Model`` still registers them under the checkpoint names.

    Attributes:
        state_proj: Joint-state projection, ``[max_state_dim, expert]``.
        action_in_proj: Noisy-action projection, ``[max_action_dim, expert]``.
        action_out_proj: Velocity projection, ``[expert, max_action_dim]``.
        action_time_mlp_in: Fused action/time MLP input, ``[2 * expert, expert]``.
        action_time_mlp_out: Fused action/time MLP output, ``[expert, expert]``.
    """

    state_proj: nn.Linear
    action_in_proj: nn.Linear
    action_out_proj: nn.Linear
    action_time_mlp_in: nn.Linear
    action_time_mlp_out: nn.Linear

    @classmethod
    def build(cls, config: LingbotVLAV2Config) -> "ActionHeadProjections":
        """Create the projections with the checkpoint shapes.

        Args:
            config: VLA config supplying the state/action widths.

        Returns:
            The five freshly initialized projection modules.
        """
        hidden_size = config.expert_hidden_size
        return cls(
            state_proj=nn.Linear(config.max_state_dim, hidden_size),
            action_in_proj=nn.Linear(config.max_action_dim, hidden_size),
            action_out_proj=nn.Linear(hidden_size, config.max_action_dim),
            action_time_mlp_in=nn.Linear(2 * hidden_size, hidden_size),
            action_time_mlp_out=nn.Linear(hidden_size, hidden_size),
        )


@dataclass(frozen=True)
class SuffixEmbeddings:
    """Suffix token sequence fed to the action expert.

    Attributes:
        time_emb: Flow-matching time embedding, ``[batch, expert_hidden]``.
        embs: Suffix tokens ``[batch, 1 + chunk_size, expert_hidden]``. The
            first token is the state token.
        pad_masks: Validity mask ``[batch, 1 + chunk_size]``; all True because
            the collator always pads the state and action chunk to the fixed
            checkpoint widths.
        att_masks: Attention boundary mask ``[batch, 1 + chunk_size]``. The
            first two positions are True so the state token and the first
            action token start a new attention block, matching the official
            prefix-LM layout.
    """

    time_emb: Tensor
    embs: Tensor
    pad_masks: Tensor
    att_masks: Tensor


class FlowMatchingActionHead:
    """Flow-matching projections and objective over the action-expert output.

    The head is stateless with respect to the module tree: it holds references
    to the checkpoint projection modules owned by ``LingbotVLAV2Model`` instead
    of registering new parameters, so the checkpoint paths stay
    ``model.state_proj`` and friends.

    The loss is the official ``FlowMatchingV2`` objective: the velocity target
    is ``noise - actions``, the prediction is ``action_out_proj`` applied to
    the action-token outputs, and the reduction averages the leading
    ``action_dim`` action dimensions or, when ``actions_mask`` is supplied, the
    mask-selected elements. Auxiliary MoE / distillation terms are owned by
    their own modules, not by this head.

    Args:
        config: VLA config with the action widths and flow-matching knobs.
        projections: Projection modules built by
            :meth:`ActionHeadProjections.build`.

    Raises:
        ValueError: If the projection widths do not match the config, or if
            ``loss_type`` is not a supported flow-matching objective.
    """

    def __init__(
        self,
        config: LingbotVLAV2Config,
        projections: ActionHeadProjections,
    ) -> None:
        self.config = config
        self.projections = projections
        self._validate_projection_shapes()
        if config.loss_type not in FLOW_MATCHING_LOSS_TYPES:
            raise ValueError(
                f"unsupported loss_type {config.loss_type!r}; expected one of "
                f"{FLOW_MATCHING_LOSS_TYPES}"
            )

    @property
    def chunk_size(self) -> int:
        return self.config.chunk_size

    @property
    def action_dim(self) -> int:
        return self.config.action_dim

    @property
    def max_action_dim(self) -> int:
        return self.config.max_action_dim

    @property
    def max_state_dim(self) -> int:
        return self.config.max_state_dim

    @property
    def expert_hidden_size(self) -> int:
        return self.config.expert_hidden_size

    @property
    def loss_type(self) -> str:
        return self.config.loss_type

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias of :meth:`forward` so the head is used like a module."""
        return self.forward(*args, **kwargs)

    def sample_time(self, batch_size: int, device: Any) -> Tensor:
        """Sample flow-matching time with the official Beta(1.5, 1.0) scheme.

        Args:
            batch_size: Number of samples.
            device: Torch device of the returned tensor.

        Returns:
            Time shaped ``[batch_size]`` in ``(TIME_EPSILON, 1)``.
        """
        time = sample_beta(TIME_BETA_ALPHA, TIME_BETA_BETA, batch_size, device)
        return time * (1 - TIME_EPSILON) + TIME_EPSILON

    def embed_suffix(
        self,
        state: Tensor,
        noisy_actions: Tensor,
        time: Tensor,
    ) -> SuffixEmbeddings:
        """Embed the state token and the noisy action/time tokens.

        Args:
            state: Padded joint state ``[batch, max_state_dim]``.
            noisy_actions: Flow-matching interpolant
                ``[batch, chunk_size, max_action_dim]``.
            time: Flow-matching time ``[batch]``.

        Returns:
            The suffix token sequence and its attention masks.

        Raises:
            ValueError: If any input has an incompatible shape.
        """
        self._check_state_shape(state)
        self._check_action_shape(noisy_actions)
        if noisy_actions.shape[0] != state.shape[0]:
            raise ValueError(
                "state and actions must share the batch dimension, got "
                f"{state.shape[0]} and {noisy_actions.shape[0]}"
            )
        if tuple(time.shape) != (state.shape[0],):
            raise ValueError(
                f"time must be shaped [{(state.shape[0],)}], got "
                f"{tuple(time.shape)}"
            )

        dtype = noisy_actions.dtype
        state_emb = self.projections.state_proj(state)
        time_emb = sinusoidal_time_embedding(
            time, self.expert_hidden_size
        ).to(dtype=dtype)
        action_emb = self.projections.action_in_proj(noisy_actions)
        time_tokens = time_emb[:, None, :].expand(-1, action_emb.shape[1], -1)
        action_time_emb = torch.cat([action_emb, time_tokens], dim=-1)
        action_time_emb = F.silu(
            self.projections.action_time_mlp_in(action_time_emb)
        )
        action_time_emb = self.projections.action_time_mlp_out(action_time_emb)

        embs = torch.cat([state_emb[:, None, :], action_time_emb], dim=1)
        batch_size, suffix_len = embs.shape[0], embs.shape[1]
        pad_masks = torch.ones(
            (batch_size, suffix_len), device=embs.device, dtype=torch.bool
        )
        att_masks = torch.zeros(
            (batch_size, suffix_len), device=embs.device, dtype=torch.bool
        )
        # The state token and the first action token open new attention blocks;
        # every later action token is bidirectional with its predecessors.
        att_masks[:, :2] = True
        return SuffixEmbeddings(
            time_emb=time_emb,
            embs=embs,
            pad_masks=pad_masks,
            att_masks=att_masks,
        )

    def forward(
        self,
        state: Tensor,
        actions: Tensor,
        *,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        hidden_states: Tensor | None = None,
        actions_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run one flow-matching head step and return the action dictionary.

        Args:
            state: Padded joint state ``[batch, max_state_dim]``.
            actions: Ground-truth action chunk
                ``[batch, chunk_size, max_action_dim]`` padded to
                ``max_action_dim``.
            noise: Optional flow-matching noise with the action shape. Sampled
                from a standard normal when omitted.
            time: Optional flow-matching time ``[batch]``. Sampled with
                :meth:`sample_time` when omitted.
            hidden_states: Action-expert hidden states over the suffix span
                ``[batch, >=chunk_size, expert_hidden_size]``. When omitted the
                suffix embeddings are used directly as the projection input;
                that projection-only path isolates the head from the action
                expert for CPU shape checks.
            actions_mask: Optional boolean loss mask
                ``[batch, chunk_size, max_action_dim]``, True where the action
                element is supervised. When omitted the loss averages the
                leading ``action_dim`` dimensions, matching the official
                no-joint-mask branch.

        Returns:
            Action dictionary:

            * ``actions``: predicted action chunk ``[batch, chunk, action_dim]``.
            * ``velocity``: predicted velocity ``[batch, chunk, max_action_dim]``.
            * ``noisy_actions``: flow-matching interpolant
              ``[batch, chunk, max_action_dim]``.
            * ``time``: flow-matching time ``[batch]``.
            * ``noise``: flow-matching noise ``[batch, chunk, max_action_dim]``.
            * ``loss``: mean flow-matching loss over the supervised action
              elements, a differentiable scalar.
            * ``metrics``: detached auxiliary values for logging:
              ``loss`` (scalar copy), ``batch_mean_loss`` (``[batch]``
              per-sample means) and ``valid_action_count`` (number of
              supervised elements, a scalar).

        Raises:
            ValueError: If any input has an incompatible shape, or if the mask
                supervises no action element.
        """
        self._check_state_shape(state)
        self._check_action_shape(actions)
        batch_size = actions.shape[0]
        if state.shape[0] != batch_size:
            raise ValueError(
                "state and actions must share the batch dimension, got "
                f"{state.shape[0]} and {batch_size}"
            )

        if noise is None:
            noise = torch.randn(
                actions.shape, device=actions.device, dtype=actions.dtype
            )
        elif tuple(noise.shape) != tuple(actions.shape):
            raise ValueError(
                f"noise must match the action shape {tuple(actions.shape)}, "
                f"got {tuple(noise.shape)}"
            )
        if time is None:
            time = self.sample_time(batch_size, actions.device).to(actions.dtype)
        elif tuple(time.shape) != (batch_size,):
            raise ValueError(
                f"time must be shaped [{(batch_size,)}], got {tuple(time.shape)}"
            )

        time_expanded = time[:, None, None]
        noisy_actions = time_expanded * noise + (1 - time_expanded) * actions
        suffix = self.embed_suffix(state, noisy_actions, time)

        if hidden_states is None:
            suffix_hidden_states = suffix.embs
        else:
            self._check_hidden_states_shape(hidden_states)
            if hidden_states.shape[0] != batch_size:
                raise ValueError(
                    "hidden_states batch dimension must match actions, got "
                    f"{hidden_states.shape[0]} and {batch_size}"
                )
            suffix_hidden_states = hidden_states

        # The state token precedes the action tokens, so the last chunk_size
        # positions are the action-token outputs (official
        # ``suffix_out[:, -n_action_steps:]``).
        action_hidden_states = suffix_hidden_states[:, -self.chunk_size :]
        velocity = self.projections.action_out_proj(action_hidden_states)

        # Official flow-matching target: the velocity field that transports the
        # noise to the ground-truth action chunk.
        velocity_target = noise - actions
        elementwise_loss = self._elementwise_loss(velocity, velocity_target)
        if actions_mask is None:
            # Padded action dimensions carry no supervision; the official
            # policy averages only the leading ``action_dim`` dimensions when
            # no joint mask is supplied.
            elementwise_loss = elementwise_loss[:, :, : self.action_dim]
            batch_mean_loss = elementwise_loss.mean(dim=(1, 2))
            loss = elementwise_loss.mean()
            valid_action_count = loss.new_tensor(float(elementwise_loss.numel()))
        else:
            self._check_actions_mask_shape(actions_mask, batch_size)
            mask = actions_mask.to(dtype=elementwise_loss.dtype)
            masked_loss = elementwise_loss * mask
            # Official masked reduction: per-sample mean over valid elements,
            # and a global mean over the mask count.
            valid_counts = mask.sum(dim=(1, 2)).clamp(min=1)
            batch_mean_loss = masked_loss.sum(dim=(1, 2)) / valid_counts
            loss = masked_loss.sum() / mask.sum().clamp(min=1)
            valid_action_count = actions_mask.sum().detach().to(
                device=loss.device, dtype=loss.dtype
            )

        return {
            "actions": velocity[:, :, : self.action_dim],
            "velocity": velocity,
            "noisy_actions": noisy_actions,
            "time": time,
            "noise": noise,
            "loss": loss,
            "metrics": {
                "loss": loss.detach(),
                "batch_mean_loss": batch_mean_loss.detach(),
                "valid_action_count": valid_action_count,
            },
        }

    def _elementwise_loss(
        self, velocity: Tensor, velocity_target: Tensor
    ) -> Tensor:
        if self.loss_type == "fm":
            return F.mse_loss(velocity_target, velocity, reduction="none")
        return F.l1_loss(velocity_target, velocity, reduction="none")

    def _validate_projection_shapes(self) -> None:
        hidden_size = self.expert_hidden_size
        expected = {
            "state_proj": (self.max_state_dim, hidden_size),
            "action_in_proj": (self.max_action_dim, hidden_size),
            "action_out_proj": (hidden_size, self.max_action_dim),
            "action_time_mlp_in": (2 * hidden_size, hidden_size),
            "action_time_mlp_out": (hidden_size, hidden_size),
        }
        for name, (in_features, out_features) in expected.items():
            module = getattr(self.projections, name)
            actual = (module.in_features, module.out_features)
            if actual != (in_features, out_features):
                raise ValueError(
                    f"{name} must be shaped [in={in_features}, "
                    f"out={out_features}], got [in={actual[0]}, out={actual[1]}]"
                )
        if self.action_dim > self.max_action_dim:
            raise ValueError(
                f"action_dim ({self.action_dim}) cannot exceed max_action_dim "
                f"({self.max_action_dim})"
            )

    def _check_state_shape(self, state: Tensor) -> None:
        if state.ndim != 2 or state.shape[-1] != self.max_state_dim:
            raise ValueError(
                "state must be shaped [batch, max_state_dim="
                f"{self.max_state_dim}], got {tuple(state.shape)}"
            )

    def _check_action_shape(self, actions: Tensor) -> None:
        if actions.ndim != 3 or tuple(actions.shape[1:]) != (
            self.chunk_size,
            self.max_action_dim,
        ):
            raise ValueError(
                "actions must be shaped [batch, chunk_size="
                f"{self.chunk_size}, max_action_dim={self.max_action_dim}], "
                f"got {tuple(actions.shape)}"
            )

    def _check_hidden_states_shape(self, hidden_states: Tensor) -> None:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must be shaped [batch, seq, expert_hidden_size="
                f"{self.expert_hidden_size}], got {tuple(hidden_states.shape)}"
            )
        if hidden_states.shape[-1] != self.expert_hidden_size:
            raise ValueError(
                "hidden_states last dimension must be expert_hidden_size="
                f"{self.expert_hidden_size}, got {hidden_states.shape[-1]}"
            )
        if hidden_states.shape[1] < self.chunk_size:
            raise ValueError(
                "hidden_states must cover at least chunk_size="
                f"{self.chunk_size} positions, got {hidden_states.shape[1]}"
            )

    def _check_actions_mask_shape(
        self, actions_mask: Tensor, batch_size: int
    ) -> None:
        expected_tail = (self.chunk_size, self.max_action_dim)
        if actions_mask.ndim != 3 or tuple(actions_mask.shape[1:]) != expected_tail:
            raise ValueError(
                "actions_mask must be shaped [batch, chunk_size="
                f"{self.chunk_size}, max_action_dim={self.max_action_dim}], "
                f"got {tuple(actions_mask.shape)}"
            )
        if actions_mask.shape[0] != batch_size:
            raise ValueError(
                "actions_mask batch dimension must match actions, got "
                f"{actions_mask.shape[0]} and {batch_size}"
            )
        if actions_mask.dtype != torch.bool:
            raise ValueError(
                f"actions_mask must be bool, got {actions_mask.dtype}"
            )
        if not actions_mask.any():
            raise ValueError(
                "actions_mask supervises no action element; check the "
                "collated action chunk and action_is_pad"
            )


__all__ = [
    "ActionHeadProjections",
    "FLOW_MATCHING_LOSS_TYPES",
    "FlowMatchingActionHead",
    "SuffixEmbeddings",
    "TIME_EMBEDDING_MAX_PERIOD",
    "TIME_EMBEDDING_MIN_PERIOD",
    "sample_beta",
    "sinusoidal_time_embedding",
]
