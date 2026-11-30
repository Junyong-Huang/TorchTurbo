"""Shape-contract tests for the LingBot-VLA-V2 flow-matching action head.

The tests run on tiny random-initialized configs; the 28 GB checkpoint is
never downloaded. They pin the shapes and masks that the action expert, the
action collator and the checkpoint converter rely on.
"""

from __future__ import annotations

import pytest
import torch

from torchturbo.models.lingbot_vla_v2_6b.action_collator import (
    LingbotVLAV2ActionCollator,
)
from torchturbo.models.lingbot_vla_v2_6b.action_head import (
    ActionHeadProjections,
    FlowMatchingActionHead,
    sample_beta,
    sinusoidal_time_embedding,
)
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (
    LingbotVLAV2Config,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)

TEXT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 5000000.0,
    "rope_scaling": {
        "rope_type": "default",
        "mrope_section": [4, 3, 3],
        "mrope_interleaved": True,
    },
    "dtype": "float32",
}
VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 32,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [0],
    "dtype": "float32",
}


def _vla_config(**overrides) -> LingbotVLAV2Config:
    """Return a tiny VLA config with the checkpoint action widths."""
    values = {
        "text_config": dict(TEXT_CONFIG),
        "vision_config": dict(VISION_CONFIG),
        "dtype": "float32",
        "expert_hidden_size": 16,
        "chunk_size": 6,
        "max_state_dim": 55,
        "max_action_dim": 55,
        "action_dim": 8,
    }
    values.update(overrides)
    return LingbotVLAV2Config(**values)


@pytest.fixture(scope="module")
def config() -> LingbotVLAV2Config:
    return _vla_config()


@pytest.fixture(scope="module")
def head(config) -> FlowMatchingActionHead:
    torch.manual_seed(0)
    return FlowMatchingActionHead(config, ActionHeadProjections.build(config))


@pytest.fixture(scope="module")
def model() -> TurboLingbotVLAV2ForConditionalGeneration:
    torch.manual_seed(0)
    return TurboLingbotVLAV2ForConditionalGeneration(_vla_config())


def _head_inputs(head: FlowMatchingActionHead, batch_size: int = 2):
    actions = torch.randn(batch_size, head.chunk_size, head.max_action_dim)
    # Padded action dimensions carry no supervision; the collator zeroes them.
    actions[:, :, head.action_dim :] = 0
    state = torch.randn(batch_size, head.max_state_dim)
    noise = torch.randn_like(actions)
    time = torch.rand(batch_size)
    return state, actions, noise, time


def test_projection_shapes_match_checkpoint_contract(head):
    projections = head.projections
    assert projections.state_proj.in_features == head.max_state_dim
    assert projections.state_proj.out_features == head.expert_hidden_size
    assert projections.action_in_proj.in_features == head.max_action_dim
    assert projections.action_in_proj.out_features == head.expert_hidden_size
    assert projections.action_out_proj.in_features == head.expert_hidden_size
    assert projections.action_out_proj.out_features == head.max_action_dim
    assert projections.action_time_mlp_in.in_features == 2 * head.expert_hidden_size
    assert projections.action_time_mlp_in.out_features == head.expert_hidden_size
    assert projections.action_time_mlp_out.in_features == head.expert_hidden_size
    assert projections.action_time_mlp_out.out_features == head.expert_hidden_size


def test_head_reads_action_widths_from_config(head):
    assert head.action_dim == 8
    assert head.max_action_dim == 55
    assert head.max_state_dim == 55
    assert head.chunk_size == 6
    assert head.expert_hidden_size == 16


def test_sinusoidal_time_embedding_is_batched_and_bounded():
    time = torch.tensor([0.0, 0.5, 1.0])
    embedding = sinusoidal_time_embedding(time, dimension=16)
    assert embedding.shape == (3, 16)
    assert torch.isfinite(embedding).all()
    assert embedding.abs().max() <= 1.0
    # The first half is sin(0) == 0 for t == 0; the cosine half is 1.
    assert torch.allclose(embedding[0, :8], torch.zeros(8), atol=1e-6)
    assert torch.allclose(embedding[0, 8:], torch.ones(8), atol=1e-6)

    with pytest.raises(ValueError, match="must be even"):
        sinusoidal_time_embedding(time, dimension=15)
    with pytest.raises(ValueError, match="one-dimensional"):
        sinusoidal_time_embedding(torch.zeros(3, 1), dimension=16)


def test_sample_time_stays_inside_the_open_unit_interval(head):
    torch.manual_seed(1)
    time = head.sample_time(1024, torch.device("cpu"))
    assert time.shape == (1024,)
    assert time.dtype == torch.float32
    assert (time > 0).all()
    assert (time < 1).all()
    # Beta(1.5, 1.0) is biased towards 1.
    assert time.mean() > 0.5
    beta = sample_beta(1.5, 1.0, 8, torch.device("cpu"))
    assert beta.shape == (8,)
    assert (beta > 0).all() and (beta < 1).all()


def test_embed_suffix_shapes_and_attention_masks(head):
    state, actions, _, time = _head_inputs(head, batch_size=3)
    suffix = head.embed_suffix(state, actions, time)

    suffix_len = 1 + head.chunk_size
    assert suffix.embs.shape == (3, suffix_len, head.expert_hidden_size)
    assert suffix.time_emb.shape == (3, head.expert_hidden_size)
    assert suffix.pad_masks.shape == (3, suffix_len)
    assert suffix.pad_masks.dtype == torch.bool
    assert suffix.pad_masks.all()
    assert suffix.att_masks.shape == (3, suffix_len)
    assert suffix.att_masks.dtype == torch.bool
    assert suffix.att_masks[:, :2].all()
    assert not suffix.att_masks[:, 2:].any()
    assert torch.isfinite(suffix.embs).all()

    # The first suffix token is the projected state.
    expected_state = head.projections.state_proj(state)
    assert torch.allclose(suffix.embs[:, 0], expected_state, atol=1e-6)


def test_embed_suffix_rejects_incompatible_shapes(head):
    state, actions, _, time = _head_inputs(head)
    with pytest.raises(ValueError, match="max_state_dim"):
        head.embed_suffix(state[:, :-1], actions, time)
    with pytest.raises(ValueError, match="max_action_dim"):
        head.embed_suffix(state, actions[:, :, :-1], time)
    with pytest.raises(ValueError, match="chunk_size"):
        head.embed_suffix(state, actions[:, :-1], time)
    with pytest.raises(ValueError, match="batch dimension"):
        head.embed_suffix(state[:1], actions, time)
    with pytest.raises(ValueError, match="time must be shaped"):
        head.embed_suffix(state, actions, time[:1])


def test_forward_returns_action_and_velocity_shapes(head):
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    out = head(state, actions, noise=noise, time=time)

    assert out["actions"].shape == (2, head.chunk_size, head.action_dim)
    assert out["velocity"].shape == (2, head.chunk_size, head.max_action_dim)
    assert out["noisy_actions"].shape == (2, head.chunk_size, head.max_action_dim)
    assert out["time"].shape == (2,)
    assert out["noise"] is noise
    assert torch.allclose(out["actions"], out["velocity"][:, :, : head.action_dim])
    assert torch.isfinite(out["velocity"]).all()

    expected_noisy = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    assert torch.allclose(out["noisy_actions"], expected_noisy, atol=1e-6)


def test_forward_projects_only_the_last_chunk_positions(head):
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    context_len = 5
    hidden_states = torch.randn(
        2, context_len + head.chunk_size, head.expert_hidden_size
    )
    out = head(
        state, actions, noise=noise, time=time, hidden_states=hidden_states
    )
    expected = head.projections.action_out_proj(hidden_states[:, -head.chunk_size :])
    assert torch.allclose(out["velocity"], expected, atol=1e-6)


def test_forward_falls_back_to_suffix_embeddings_without_hidden_states(head):
    state, actions, noise, time = _head_inputs(head, batch_size=1)
    out = head(state, actions, noise=noise, time=time)

    suffix = head.embed_suffix(state, out["noisy_actions"], time)
    expected = head.projections.action_out_proj(suffix.embs[:, -head.chunk_size :])
    assert torch.allclose(out["velocity"], expected, atol=1e-6)


def test_forward_rejects_bad_hidden_states(head):
    state, actions, noise, time = _head_inputs(head)
    with pytest.raises(ValueError, match="expert_hidden_size"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            hidden_states=torch.randn(2, head.chunk_size, head.expert_hidden_size + 1),
        )
    with pytest.raises(ValueError, match="at least chunk_size"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            hidden_states=torch.randn(2, head.chunk_size - 1, head.expert_hidden_size),
        )
    with pytest.raises(ValueError, match="batch dimension"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            hidden_states=torch.randn(1, head.chunk_size, head.expert_hidden_size),
        )


def test_forward_rejects_mismatched_noise_and_time(head):
    state, actions, noise, time = _head_inputs(head)
    with pytest.raises(ValueError, match="noise must match"):
        head(state, actions, noise=noise[:, :2], time=time)
    with pytest.raises(ValueError, match="time must be shaped"):
        head(state, actions, noise=noise, time=time[:1])


def test_head_rejects_inconsistent_projections(config):
    projections = ActionHeadProjections.build(config)
    inconsistent = ActionHeadProjections(
        state_proj=projections.state_proj,
        action_in_proj=projections.action_in_proj,
        action_out_proj=torch.nn.Linear(
            config.expert_hidden_size, config.max_action_dim + 1
        ),
        action_time_mlp_in=projections.action_time_mlp_in,
        action_time_mlp_out=projections.action_time_mlp_out,
    )
    with pytest.raises(ValueError, match="action_out_proj"):
        FlowMatchingActionHead(config, inconsistent)


def test_model_exposes_the_head_over_checkpoint_projections(model):
    head = model.model.action_head
    assert isinstance(head, FlowMatchingActionHead)
    assert head.projections.state_proj is model.model.state_proj
    assert head.projections.action_in_proj is model.model.action_in_proj
    assert head.projections.action_out_proj is model.model.action_out_proj
    assert head.projections.action_time_mlp_in is model.model.action_time_mlp_in
    assert head.projections.action_time_mlp_out is model.model.action_time_mlp_out

    state, actions, noise, time = _head_inputs(head, batch_size=1)
    out = head(state, actions, noise=noise, time=time)
    assert out["velocity"].shape == (1, head.chunk_size, head.max_action_dim)


def test_forward_loss_matches_the_official_formula(head):
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    out = head(state, actions, noise=noise, time=time)

    expected = torch.nn.functional.mse_loss(
        noise - actions, out["velocity"], reduction="none"
    )[:, :, : head.action_dim]
    expected_loss = expected.mean()
    expected_batch_mean = expected.mean(dim=(1, 2))

    assert out["loss"].shape == ()
    assert out["loss"].requires_grad
    assert torch.isfinite(out["loss"])
    assert out["loss"].item() > 0
    assert torch.allclose(out["loss"], expected_loss, atol=1e-6)

    metrics = out["metrics"]
    assert metrics["loss"].shape == ()
    assert not metrics["loss"].requires_grad
    assert metrics["batch_mean_loss"].shape == (2,)
    assert not metrics["batch_mean_loss"].requires_grad
    assert torch.allclose(metrics["loss"], expected_loss.detach())
    assert torch.allclose(metrics["batch_mean_loss"], expected_batch_mean.detach())


def test_forward_loss_ignores_padded_action_dimensions(head):
    state, actions, noise, time = _head_inputs(head, batch_size=1)
    # Fixed hidden states make the prediction independent of the action
    # values, so only the supervised slice can move the loss.
    hidden_states = torch.randn(1, head.chunk_size, head.expert_hidden_size)
    baseline = head(
        state, actions, noise=noise, time=time, hidden_states=hidden_states
    )

    padded_actions = actions.clone()
    padded_actions[:, :, head.action_dim :] = 7.0
    perturbed = head(
        state, padded_actions, noise=noise, time=time, hidden_states=hidden_states
    )
    assert torch.equal(baseline["loss"], perturbed["loss"])

    valid_actions = actions.clone()
    valid_actions[:, :, : head.action_dim] += 1.0
    changed = head(
        state, valid_actions, noise=noise, time=time, hidden_states=hidden_states
    )
    assert not torch.equal(baseline["loss"], changed["loss"])


def test_forward_supports_the_l1_flow_matching_objective():
    l1_config = _vla_config(loss_type="L1_fm")
    head = FlowMatchingActionHead(
        l1_config, ActionHeadProjections.build(l1_config)
    )
    assert head.loss_type == "L1_fm"

    state, actions, noise, time = _head_inputs(head, batch_size=2)
    out = head(state, actions, noise=noise, time=time)
    expected = torch.nn.functional.l1_loss(
        noise - actions, out["velocity"], reduction="none"
    )[:, :, : head.action_dim].mean()
    assert torch.isfinite(out["loss"])
    assert torch.allclose(out["loss"], expected, atol=1e-6)


def test_head_rejects_unknown_loss_type():
    bad_config = _vla_config(loss_type="mse")
    with pytest.raises(ValueError, match="loss_type"):
        FlowMatchingActionHead(
            bad_config, ActionHeadProjections.build(bad_config)
        )


def _collator_samples():
    return [
        {
            "state": torch.arange(1.0, 4.0),
            "actions": torch.randn(4, 3),
        },
        {
            "state": torch.arange(1.0, 3.0),
            "actions": torch.randn(2, 2),
        },
    ]


def test_action_collator_pads_to_checkpoint_widths(config):
    collator = LingbotVLAV2ActionCollator(config)
    samples = _collator_samples()
    batch = collator(samples)

    assert batch["state"].shape == (2, config.max_state_dim)
    assert batch["actions"].shape == (2, config.chunk_size, config.max_action_dim)
    assert batch["actions_mask"].shape == (
        2,
        config.chunk_size,
        config.max_action_dim,
    )
    assert batch["actions_mask"].dtype == torch.bool

    assert torch.equal(batch["state"][0, :3], samples[0]["state"])
    assert torch.equal(batch["state"][1, :2], samples[1]["state"])
    assert torch.equal(batch["actions"][1, :2, :2], samples[1]["actions"])
    assert batch["state"][1, 2:].eq(0).all()
    assert batch["actions"][0, 4:].eq(0).all()
    assert batch["actions"][1, 2:].eq(0).all()

    first_mask = batch["actions_mask"][0]
    assert first_mask[:4, :3].all()
    assert not first_mask[4:].any()
    assert not first_mask[:, 3:].any()
    second_mask = batch["actions_mask"][1]
    assert second_mask[:2, :2].all()
    assert not second_mask[2:].any()
    assert not second_mask[:, 2:].any()


def test_action_collator_folds_action_is_pad_into_the_mask(config):
    collator = LingbotVLAV2ActionCollator(config)
    sample = {
        "state": torch.zeros(3),
        "actions": torch.randn(5, 3),
        "action_is_pad": torch.tensor([False, False, False, True, True]),
    }
    batch = collator([sample])
    mask = batch["actions_mask"][0]
    assert mask[:3, :3].all()
    assert not mask[3:].any()
    # Padded steps keep the dataset values; only the mask excludes them.
    assert torch.equal(batch["actions"][0, :5, :3], sample["actions"])


def test_action_collator_casts_the_configured_dtype(config):
    collator = LingbotVLAV2ActionCollator(config, dtype=torch.float32)
    samples = [
        {
            "state": torch.zeros(2, dtype=torch.float64),
            "actions": torch.zeros(1, 2, dtype=torch.float64),
        }
    ]
    batch = collator(samples)
    assert batch["state"].dtype == torch.float32
    assert batch["actions"].dtype == torch.float32


def test_action_collator_rejects_invalid_samples(config):
    collator = LingbotVLAV2ActionCollator(config)
    valid_state = torch.zeros(2)
    valid_actions = torch.zeros(1, 2)

    with pytest.raises(ValueError, match="at least one sample"):
        collator([])
    with pytest.raises(ValueError, match="state must be a 1-D"):
        collator([{"state": torch.zeros(2, 2), "actions": valid_actions}])
    with pytest.raises(ValueError, match="max_state_dim"):
        collator(
            [
                {
                    "state": torch.zeros(config.max_state_dim + 1),
                    "actions": valid_actions,
                }
            ]
        )
    with pytest.raises(ValueError, match="actions must be a 2-D"):
        collator([{"state": valid_state, "actions": torch.zeros(2)}])
    with pytest.raises(ValueError, match="chunk_size"):
        collator(
            [
                {
                    "state": valid_state,
                    "actions": torch.zeros(config.chunk_size + 1, 2),
                }
            ]
        )
    with pytest.raises(ValueError, match="max_action_dim"):
        collator(
            [
                {
                    "state": valid_state,
                    "actions": torch.zeros(1, config.max_action_dim + 1),
                }
            ]
        )
    with pytest.raises(ValueError, match="action_is_pad must be bool"):
        collator(
            [
                {
                    "state": valid_state,
                    "actions": valid_actions,
                    "action_is_pad": torch.zeros(1),
                }
            ]
        )
    with pytest.raises(ValueError, match="action_is_pad must be shaped"):
        collator(
            [
                {
                    "state": valid_state,
                    "actions": valid_actions,
                    "action_is_pad": torch.zeros(2, dtype=torch.bool),
                }
            ]
        )
    with pytest.raises(ValueError, match="supervises no action element"):
        collator(
            [
                {
                    "state": valid_state,
                    "actions": valid_actions,
                    "action_is_pad": torch.ones(1, dtype=torch.bool),
                }
            ]
        )


def test_collator_outputs_match_the_model_vla_input_keys(model, config):
    collator = LingbotVLAV2ActionCollator(config)
    batch = collator(_collator_samples())
    assert set(batch) == set(model.vla_input_keys)


def test_forward_loss_with_mask_matches_the_official_masked_mean(head):
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    mask = torch.zeros(
        2, head.chunk_size, head.max_action_dim, dtype=torch.bool
    )
    mask[:, :3, :5] = True
    mask[1, 4, :2] = True

    out = head(state, actions, noise=noise, time=time, actions_mask=mask)

    elementwise = torch.nn.functional.mse_loss(
        noise - actions, out["velocity"], reduction="none"
    )
    expected = (elementwise * mask).sum() / mask.sum()
    expected_batch_mean = (elementwise * mask).sum(dim=(1, 2)) / mask.sum(
        dim=(1, 2)
    ).clamp(min=1)

    assert torch.isfinite(out["loss"])
    assert out["loss"].item() > 0
    assert torch.allclose(out["loss"], expected, atol=1e-6)
    assert torch.allclose(
        out["metrics"]["batch_mean_loss"], expected_batch_mean.detach()
    )
    assert out["metrics"]["valid_action_count"].item() == mask.sum().item()


def test_forward_masked_loss_ignores_unmasked_action_elements(head):
    state, actions, noise, time = _head_inputs(head, batch_size=1)
    hidden_states = torch.randn(1, head.chunk_size, head.expert_hidden_size)
    mask = torch.zeros(
        1, head.chunk_size, head.max_action_dim, dtype=torch.bool
    )
    mask[:, :2, :3] = True

    baseline = head(
        state,
        actions,
        noise=noise,
        time=time,
        hidden_states=hidden_states,
        actions_mask=mask,
    )
    changed_actions = actions.clone()
    changed_actions[:, 2:, :] += 5.0
    changed_actions[:, :, 3:] += 5.0
    changed = head(
        state,
        changed_actions,
        noise=noise,
        time=time,
        hidden_states=hidden_states,
        actions_mask=mask,
    )
    assert torch.equal(baseline["loss"], changed["loss"])


def test_forward_full_mask_matches_the_slice_loss(config):
    full_config = _vla_config(action_dim=config.max_action_dim)
    head = FlowMatchingActionHead(
        full_config, ActionHeadProjections.build(full_config)
    )
    state = torch.randn(2, head.max_state_dim)
    actions = torch.randn(2, head.chunk_size, head.max_action_dim)
    noise = torch.randn_like(actions)
    time = torch.rand(2)

    unmasked = head(state, actions, noise=noise, time=time)
    mask = torch.ones(
        2, head.chunk_size, head.max_action_dim, dtype=torch.bool
    )
    masked = head(state, actions, noise=noise, time=time, actions_mask=mask)
    assert torch.allclose(unmasked["loss"], masked["loss"], atol=1e-6)
    assert torch.allclose(
        unmasked["metrics"]["batch_mean_loss"],
        masked["metrics"]["batch_mean_loss"],
        atol=1e-6,
    )


def test_forward_rejects_invalid_actions_mask(head):
    state, actions, noise, time = _head_inputs(head)
    valid_mask = torch.ones(
        2, head.chunk_size, head.max_action_dim, dtype=torch.bool
    )
    with pytest.raises(ValueError, match="actions_mask must be shaped"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            actions_mask=valid_mask[:, :, :-1],
        )
    with pytest.raises(ValueError, match="batch dimension"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            actions_mask=valid_mask[:1],
        )
    with pytest.raises(ValueError, match="actions_mask must be bool"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            actions_mask=valid_mask.float(),
        )
    with pytest.raises(ValueError, match="supervises no action element"):
        head(
            state,
            actions,
            noise=noise,
            time=time,
            actions_mask=torch.zeros_like(valid_mask),
        )


def _fresh_head() -> FlowMatchingActionHead:
    torch.manual_seed(0)
    fresh_config = _vla_config()
    return FlowMatchingActionHead(
        fresh_config, ActionHeadProjections.build(fresh_config)
    )


def _gradient_abs_sum(module: torch.nn.Module) -> float:
    total = 0.0
    for parameter in module.parameters():
        if parameter.grad is None:
            return 0.0
        if not torch.isfinite(parameter.grad).all():
            return float("nan")
        total += parameter.grad.abs().sum().item()
    return total


ACTION_PROJECTIONS = (
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp_in",
    "action_time_mlp_out",
)


def test_backward_populates_action_projection_gradients():
    head = _fresh_head()
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    out = head(state, actions, noise=noise, time=time)
    assert out["loss"].requires_grad
    out["loss"].backward()

    for name in ACTION_PROJECTIONS:
        total = _gradient_abs_sum(getattr(head.projections, name))
        assert total > 0, f"{name} received no gradient"
        assert torch.isfinite(torch.tensor(total))

    # The state token is only attended by the action expert, which is not part
    # of the projection-only loss path.
    assert _gradient_abs_sum(head.projections.state_proj) == 0


def test_state_projection_gradient_flows_through_expert_mix():
    head = _fresh_head()
    state, actions, noise, time = _head_inputs(head, batch_size=2)
    out = head(state, actions, noise=noise, time=time)

    # Stand-in for the action expert: action tokens receive the state token.
    suffix = head.embed_suffix(state, out["noisy_actions"], time)
    suffix_hidden_states = suffix.embs.clone()
    suffix_hidden_states[:, 1:] = (
        suffix_hidden_states[:, 1:] + suffix.embs[:, :1]
    )
    standin = head(
        state,
        actions,
        noise=noise,
        time=time,
        hidden_states=suffix_hidden_states,
    )
    standin["loss"].backward()

    total = _gradient_abs_sum(head.projections.state_proj)
    assert total > 0
    assert torch.isfinite(torch.tensor(total))


def test_sgd_steps_reduce_the_flow_matching_loss():
    head = _fresh_head()
    state, actions, noise, time = _head_inputs(head, batch_size=4)
    parameters = [
        parameter
        for name in ACTION_PROJECTIONS
        for parameter in getattr(head.projections, name).parameters()
    ]
    optimizer = torch.optim.SGD(parameters, lr=0.01)

    initial_loss = head(state, actions, noise=noise, time=time)["loss"].item()
    for _ in range(5):
        optimizer.zero_grad()
        loss = head(state, actions, noise=noise, time=time)["loss"]
        loss.backward()
        optimizer.step()
    final_loss = head(state, actions, noise=noise, time=time)["loss"].item()
    assert final_loss < initial_loss
