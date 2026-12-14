"""Contracts that prevent wrong-head inference and ineffective generator controls."""
from dataclasses import replace
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bindra.ensemble import (SEEDS, FEATURE_SCHEMA, SCHEMA, identity_digest,
                             validate_manifest, summarize_predictions,
                             mean_exports, BenchmarkEnsembleSession)


def manifest():
    value = {"kind": SCHEMA, "scale": "pKd", "aggregation": "arithmetic_mean_pKd",
             "feature_schema": FEATURE_SCHEMA, "upstream_contract": {"schema": "block35"},
             "members": [{"seed": seed, "sha256": str(i) * 64} for i, seed in enumerate(SEEDS)]}
    value["sha256"] = identity_digest(value)
    return value


def test_fixed_members_and_aggregation_cannot_silently_change():
    value = manifest()
    validate_manifest(value, verify_files=False)
    for key, changed in (("aggregation", "best_member"), ("scale", "pKi")):
        corrupted = copy.deepcopy(value);corrupted[key] = changed
        with pytest.raises(ValueError):
            validate_manifest(corrupted, verify_files=False)
    value["members"][2]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="identity"):
        validate_manifest(value, verify_files=False)


def test_order_and_distinct_members_are_required():
    value = manifest()
    value["members"] = list(reversed(value["members"]))
    value["sha256"] = identity_digest(value)
    with pytest.raises(ValueError, match="immutable order"):
        validate_manifest(value, verify_files=False)


def test_mean_is_per_pair_and_disagreement_is_sample_sd():
    values = np.array([[1., 9., 3.], [4., 6., 3.], [7., 3., 3.]])
    result = summarize_predictions(values)
    np.testing.assert_array_equal(result["mean"], [4., 6., 3.])
    np.testing.assert_array_equal(result["member_sd"], [3., 3., 0.])
    assert "not calibrated" in result["uncertainty_status"]
    with pytest.raises(ValueError):
        summarize_predictions([[1., float("nan")]] * 3)


def test_davis_prediction_rejects_unused_endpoint_heads():
    BenchmarkEnsembleSession._endpoint("Kd")
    for endpoint in ("Ki", "IC50", "KIBA", "pKd"):
        with pytest.raises(ValueError, match="pKd only"):
            BenchmarkEnsembleSession._endpoint(endpoint)


def test_bf16_reproduction_discloses_quantization_and_rejects_larger_changes():
    from bindra.manuscript.ensemble_study import bf16_reproduction
    report=bf16_reproduction([5.,8.],[5.03125,8.0625])
    assert report['passed'] and not report['bitwise_exact'] and not report['strict_1e_4_passed']
    assert report['max_output_ULPs']==1
    assert not bf16_reproduction([5.,8.],[5.0625,8.0625])['passed']


def context(width=8, residues=6):
    torch.manual_seed(22)
    return {"members": [{"target_mean": torch.randn(width), "target_residues": torch.randn(residues, width),
                         "seed_tokens": torch.randn(4, width), "seed_atom_context": torch.randn(7, width),
                         "global_fusion": torch.randn(6*width)} for _ in range(3)]}


def test_shuffled_context_changes_denoiser_and_joint_seed_renumbering_is_equivariant():
    from bindra.generation.ensemble_analog import EnsembleAnalogConfig, EnsembleAnalogModel
    from bindra.generation.analog import aligned_graphs, ATOM_STATES
    torch.manual_seed(9)
    cfg = EnsembleAnalogConfig(model_dim=16, member_width=8, n_layers=1, n_heads=2, target_residue_tokens=4)
    model = EnsembleAnalogModel(cfg).eval()
    graph, _, order = aligned_graphs("Cc1ccccc1")
    ctx = context()
    original = model.condition(ctx, graph, order, "Kd")
    cfg.arm = "shuffled"
    changed = model.condition(ctx, graph, order, "Kd", permutation=np.arange(7)[::-1].copy())
    n = 7
    atoms = torch.nn.functional.one_hot(torch.tensor(graph["atoms"][:n]).long(), len(ATOM_STATES)).float()[None]
    bonds = torch.nn.functional.one_hot(torch.tensor(graph["bonds"][:n, :n]).long(), 5).float()[None]
    mask = torch.ones(1, n, dtype=torch.bool)
    with torch.no_grad():
        a, _ = model.denoiser(atoms, bonds, torch.tensor([5]), original[None], mask)
        b, _ = model.denoiser(atoms, bonds, torch.tensor([5]), changed[None], mask)
    assert (a-b).abs().max() > 1e-5
    # Joint renumbering of atom chemistry, edges and context preserves encoder meaning.
    perm = torch.tensor([2, 0, 4, 1, 6, 3, 5])
    node = torch.randn(7, 16)
    categories = torch.tensor(graph["atoms"][:7]).long()
    edge = torch.tensor(graph["bonds"][:7, :7]).long()
    left = model.seed_graph(categories, edge, node)
    right = model.seed_graph(categories[perm], edge[perm][:, perm], node[perm])
    torch.testing.assert_close(left[perm], right, atol=2e-6, rtol=2e-5)


def test_seed_only_hides_target_values_and_target_length():
    from bindra.generation.ensemble_analog import EnsembleAnalogConfig, EnsembleAnalogModel
    from bindra.generation.analog import aligned_graphs
    cfg = EnsembleAnalogConfig(model_dim=16, member_width=8, n_layers=1, n_heads=2, target_residue_tokens=4, arm="seed_only")
    model = EnsembleAnalogModel(cfg).eval()
    graph, _, order = aligned_graphs("Cc1ccccc1")
    first = context()
    second = copy.deepcopy(first)
    for member in second["members"]:
        member["target_mean"] = torch.randn(8)*100
        member["target_residues"] = torch.randn(100, 8)*100
        member["global_fusion"] = torch.randn(48)*100
        member["seed_atom_context"] = torch.randn(7, 8)*100
    torch.testing.assert_close(model.condition(first, graph, order, "Kd"), model.condition(second, graph, order, "Kd"), rtol=0, atol=0)


def test_global_arm_hides_local_residue_and_ibam_information():
    from bindra.generation.ensemble_analog import EnsembleAnalogConfig, EnsembleAnalogModel
    from bindra.generation.analog import aligned_graphs
    cfg = EnsembleAnalogConfig(model_dim=16, member_width=8, n_layers=1, n_heads=2, target_residue_tokens=4, arm="global")
    model = EnsembleAnalogModel(cfg).eval()
    graph, _, order = aligned_graphs("Cc1ccccc1")
    a = context();b = copy.deepcopy(a)
    for member in b["members"]:
        member["target_residues"] = torch.randn(19, 8)
        member["seed_atom_context"] = torch.randn(7, 8)
    torch.testing.assert_close(model.condition(a, graph, order, "Kd"), model.condition(b, graph, order, "Kd"), rtol=0, atol=0)


def test_native_bond_attention_does_not_change_ligand_predictions():
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig
    model = KPGTLigandArmModule(KPGTConfig.mini()).eval()
    batch = model.collate_smiles(["Cc1ccccc1", "CCO"])
    with torch.no_grad():
        plain = model.encode_for_fusion(batch)
        explained = model.encode_for_fusion(batch, return_attention=True)
    torch.testing.assert_close(plain.tokens, explained.tokens, rtol=0, atol=0)
    torch.testing.assert_close(plain.graph_states, explained.graph_states, rtol=0, atol=0)
    assert len(explained.attention) == 8
