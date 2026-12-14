"""Architecture controls over frozen caches; CPU-only, no pretrained assets."""

from dataclasses import asdict, replace
import json

import pytest
import torch

from bindra.manuscript.followup_models import (
    ARMS, CachedFeatures, FollowupModel, FollowupModelConfig, trainable_count,
)


def config(arm="E", **kw):
    values = dict(arm=arm, protein_dim=12, ligand_dim=8, graph_components=(8, 8, 8),
                  model_dim=24, cross_attention_heads=4, pool_heads=2,
                  film_bottleneck=24, score_hidden=16, dropout=0)
    values.update(kw)
    return FollowupModelConfig(**values)


def cached(*, grad=False):
    generator = torch.Generator().manual_seed(11)
    return CachedFeatures(
        protein_features=torch.randn(2, 5, 12, generator=generator, requires_grad=grad),
        protein_mask=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool),
        ligand_tokens=torch.randn(2, 4, 8, generator=generator, requires_grad=grad),
        ligand_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool),
        physical_mask=torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool),
        graph_states=torch.randn(2, 24, generator=generator, requires_grad=grad),
    )


@pytest.mark.parametrize("arm", ARMS)
def test_arm_dimensions_and_single_declared_score(arm):
    model = FollowupModel(config(arm)).eval()
    out = model(cached(), need_attention=True)
    assert out.values.shape == (2,)
    assert out.pair_representation.shape == (2, model.config.pair_blocks * 24)
    assert out.label_scale == "pKd"
    assert torch.isfinite(out.values).all()
    assert (out.fusion is not None) == model.config.uses_cross_attention
    if out.fusion is not None:
        assert len(out.fusion.p2l_attention) == 2
        assert out.fusion.p2l_attention[-1].shape == (2, 4, 5, 4)
        assert out.fusion.l2p_attention[-1].shape == (2, 4, 4, 5)


def test_protein_only_accepts_missing_ligand_and_is_ligand_invariant():
    model = FollowupModel(config("A")).eval()
    both = cached()
    only = CachedFeatures(protein_features=both.protein_features, protein_mask=both.protein_mask)
    torch.testing.assert_close(model.prediction(both), model.prediction(only), rtol=0, atol=0)
    assert not any(p.requires_grad for p in model.adapters.ligand.parameters())
    assert not any(p.requires_grad for p in model.adapters.ligand_graph_parts.parameters())


def test_ligand_only_accepts_missing_protein_and_is_protein_invariant():
    model = FollowupModel(config("B")).eval()
    both = cached()
    only = replace(both, protein_features=None, protein_mask=None)
    torch.testing.assert_close(model.prediction(both), model.prediction(only), rtol=0, atol=0)
    assert not any(p.requires_grad for p in model.adapters.protein.parameters())


def test_group_gates_identity_matches_E_and_retains_six_readouts():
    torch.manual_seed(3)
    baseline = FollowupModel(config("E")).eval()
    torch.manual_seed(3)
    gated = FollowupModel(config("G")).eval()
    old = baseline(cached())
    new = gated(cached())
    torch.testing.assert_close(new.group_gates, torch.ones(2, 3), rtol=0, atol=0)
    torch.testing.assert_close(new.values, old.values, rtol=0, atol=0)
    torch.testing.assert_close(new.pair_representation, old.pair_representation, rtol=0, atol=0)
    # Gate1 maps interaction P/L, gate2 maps FP/MD/physical, gate3 maps preP.
    with torch.no_grad():
        gated.group_gate.bias.copy_(torch.tensor([0., 1., -1.]))
    controlled = gated(cached())
    ratios = 2 * torch.sigmoid(torch.tensor([0., 1., -1.]))
    for start, end, gate in ((0, 48, 0), (48, 120, 1), (120, 144, 2)):
        torch.testing.assert_close(controlled.pair_representation[:, start:end],
                                   old.pair_representation[:, start:end] * ratios[gate])


def test_F_removes_only_FiLM_and_shared_initialization_matches():
    torch.manual_seed(7)
    baseline = FollowupModel(config("E")).eval()
    torch.manual_seed(7)
    no_film = FollowupModel(config("F")).eval()
    assert baseline.film is not None and no_film.film is None
    for name, parameter in no_film.state_dict().items():
        torch.testing.assert_close(parameter, baseline.state_dict()[name], rtol=0, atol=0)
    # FiLM starts as identity, but its parameters can learn a real difference.
    torch.testing.assert_close(baseline.prediction(cached()), no_film.prediction(cached()),
                               rtol=0, atol=0)
    with torch.no_grad():
        baseline.film.project[-1].bias.add_(0.3)
    assert not torch.allclose(baseline.prediction(cached()), no_film.prediction(cached()))


def test_E_six_paths_exactly_follow_existing_pooling_and_graph_mean():
    model = FollowupModel(config("E")).eval()
    batch = cached()
    a = model.adapt(batch)
    p, l = model.film(a.protein, a.ligand, a.ligand_graph)
    fused = model.fusion(p, l, a.protein_mask, a.ligand_mask, need_attention=False)
    pair = torch.cat((model.protein_pool(fused.protein, a.protein_mask),
                      model.ligand_pool(fused.ligand, a.ligand_mask), a.ligand_graph,
                      model.protein_pool(a.protein, a.protein_mask)), dim=-1)
    out = model(batch)
    torch.testing.assert_close(out.pair_representation, pair, rtol=0, atol=0)
    torch.testing.assert_close(out.values, model.score(pair).squeeze(-1), rtol=0, atol=0)
    # The third global readout comes verbatim from the graph adapter.
    torch.testing.assert_close(out.pair_representation[:, 96:120], a.ligand_graph[:, 48:72])


@pytest.mark.parametrize("arm", ("C", "D", "E", "F", "G", "C-matched"))
def test_padding_never_changes_predictions(arm):
    model = FollowupModel(config(arm)).eval()
    batch = cached()
    changed = replace(batch,
        protein_features=batch.protein_features.masked_fill(~batch.protein_mask[..., None], 2222),
        ligand_tokens=batch.ligand_tokens.masked_fill(~batch.ligand_mask[..., None], -3333))
    torch.testing.assert_close(model.prediction(batch), model.prediction(changed), rtol=0, atol=0)


def test_normal_forward_detaches_cache_but_explicit_attribution_path_is_differentiable():
    model = FollowupModel(config("G")).eval()
    batch = cached(grad=True)
    model.prediction(batch).sum().backward()
    assert batch.protein_features.grad is None
    assert batch.ligand_tokens.grad is None
    assert batch.graph_states.grad is None
    assert any(p.grad is not None for p in model.adapters.parameters() if p.requires_grad)
    model.zero_grad(set_to_none=True)
    model.forward_adapted(model.adapt(batch, detach=False)).values.sum().backward()
    for feature in (batch.protein_features, batch.ligand_tokens, batch.graph_states):
        assert feature.grad is not None
        assert feature.grad.abs().sum() > 0
    for name in model.state_dict():
        assert "ligand_encoder" not in name and "protein_encoder" not in name


def test_pooled_gate_starts_at_identity():
    torch.manual_seed(7)
    pooled = FollowupModel(config("C")).eval()
    torch.manual_seed(7)
    gated = FollowupModel(config("D")).eval()
    result = gated(cached())
    torch.testing.assert_close(result.group_gates, torch.ones(2, 2))
    torch.testing.assert_close(result.values, pooled.prediction(cached()), rtol=0, atol=0)


def test_capacity_matching_uses_real_layers_and_stays_within_five_percent():
    cfg = FollowupModelConfig(dropout=0)
    baseline = FollowupModel(cfg)
    gated = FollowupModel(replace(cfg, arm="G"))
    matched = FollowupModel(replace(cfg, arm="C-matched"))
    target = max(trainable_count(baseline), trainable_count(gated))
    assert matched.capacity_target == target
    assert abs(trainable_count(matched) / target - 1) <= .05
    assert matched.score[3].out_features == cfg.score_hidden
    assert matched.parameter_report()["encoder_parameters_registered"] == 0
    assert not any("dummy" in name for name, _ in matched.named_parameters())


def test_score_scale_is_explicit_and_config_round_trips():
    cfg = config("E", label_scale="KIBA_score")
    loaded = FollowupModelConfig(**json.loads(json.dumps(asdict(cfg))))
    assert loaded == cfg
    assert FollowupModel(loaded)(cached()).label_scale == "KIBA_score"
    with pytest.raises(ValueError, match="label_scale"):
        config(label_scale="pKi")


def test_misaligned_masks_and_graph_width_fail_loudly():
    model = FollowupModel(config())
    batch = cached()
    with pytest.raises(ValueError, match="boolean mask"):
        model(replace(batch, protein_mask=batch.protein_mask.float()))
    with pytest.raises(ValueError, match="subset"):
        model(replace(batch, physical_mask=torch.ones_like(batch.physical_mask)))
    with pytest.raises(ValueError, match="graph_states"):
        model(replace(batch, graph_states=batch.graph_states[:, :8]))
    with pytest.raises(ValueError, match="at least one"):
        model(replace(batch, ligand_mask=torch.zeros_like(batch.ligand_mask)))


def test_capacity_calculation_does_not_consume_random_numbers_outside_model():
    # The target counter uses fork_rng; it is not a hidden extra draw before
    # the adapters, whose shared weights should match C at a fixed seed.
    torch.manual_seed(29)
    pooled = FollowupModel(config("C"))
    torch.manual_seed(29)
    matched = FollowupModel(config("C-matched"))
    for name, value in pooled.adapters.state_dict().items():
        torch.testing.assert_close(matched.adapters.state_dict()[name], value, rtol=0, atol=0)


def test_trusted_collation_fast_path_preserves_predictions_and_shape_checks():
    model = FollowupModel(config()).eval()
    batch = cached()
    torch.testing.assert_close(model(batch).values,
                               model(batch, validate_inputs=False).values, rtol=0, atol=0)
    with pytest.raises(ValueError, match="graph_states"):
        model(replace(batch, graph_states=batch.graph_states[:, :8]), validate_inputs=False)
