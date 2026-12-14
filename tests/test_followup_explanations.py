"""Small analytic models test explanation claims without encoder/GPU assets."""
import numpy as np
import pytest
import torch

from bindra.manuscript.followup_explanations import (
    MapCoordinates, adapted_attribution_inputs, compare_swap_maps, gradient_x_input, integrated_gradients,
    integrated_gradients_step_sensitivity, matched_perturbations,
    project_physical_tokens_to_atoms,
)


def test_ig_includes_global_bypass_and_preserves_padding():
    inputs = {"protein": torch.tensor([[[1., 2.], [100., 100.]]]),
              "ligand": torch.tensor([[[3., 4.]]]), "global": torch.tensor([[2., -1.]])}
    mask = torch.tensor([[True, False]])
    def predictor(x):
        return (x["protein"] * mask[..., None]).sum((1, 2)) + 2 * x["ligand"].sum((1, 2)) + 3 * x["global"].sum(1)
    result = integrated_gradients(predictor, inputs, masks={"protein": mask},
                                 branch_kinds={"protein": "residue", "ligand": "physical", "global": "global"})
    assert result.input_scores.tolist() == [20.]
    assert result.branch_signed_totals["global"].tolist() == [3.]
    assert result.signed["protein"][0, 1].count_nonzero() == 0
    assert result.completeness_error.abs().max() < 1e-5
    assert result.absolute["global"].tolist() == [[6., 3.]]
    assert all(value.grad is None for value in inputs.values())


def test_joint_ig_interaction_completeness_and_input_baseline_scores():
    inputs = {"p": torch.tensor([[2.], [3.]]), "l": torch.tensor([[4.], [5.]])}
    baseline = {"p": torch.ones(2, 1), "l": torch.zeros(2, 1)}
    result = integrated_gradients(lambda x: (x["p"] * x["l"]).sum(1), inputs,
                                 baselines=baseline, steps=32, chunk_size=3)
    torch.testing.assert_close(result.attribution_sum, torch.tensor([8., 15.]))
    torch.testing.assert_close(result.signed["p"].flatten(), torch.tensor([2., 5.]))
    torch.testing.assert_close(result.signed["l"].flatten(), torch.tensor([6., 10.]))
    assert result.relative_completeness_error.max() < 1e-6


def test_unused_branch_is_retained_as_zero_and_parameters_have_no_grad():
    weight = torch.nn.Parameter(torch.tensor(2.))
    result = integrated_gradients(lambda x: (x["used"] * weight).sum(1),
                                 {"used": torch.ones(1, 2), "unused": torch.ones(1, 3)})
    assert result.signed["unused"].count_nonzero() == 0
    assert weight.grad is None
    constant = integrated_gradients(lambda x: torch.full((1,), 7.), {"used": torch.ones(1, 2)})
    assert constant.attribution_sum.tolist() == [0.]


def test_steps_sensitivity_retains_all_resolutions_and_completeness():
    result = integrated_gradients_step_sensitivity(lambda x: x["p"].pow(3).sum(1),
                                                  {"p": torch.ones(1, 1)})
    assert list(result) == [32, 64, 128]
    assert result[128].completeness_error.abs().item() < result[32].completeness_error.abs().item()
    assert result[128].completeness_error.abs().item() < .0001


@pytest.mark.parametrize("arm,expected", [("A", {"protein"}),
                                          ("B", {"ligand", "fingerprint", "descriptors", "physical_mean"}),
                                          ("E", {"protein", "ligand", "fingerprint", "descriptors", "physical_mean"}),
                                          ("G", {"protein", "ligand", "fingerprint", "descriptors", "physical_mean"})])
def test_actual_followup_model_attribution_seam_retains_all_prediction_paths(arm, expected):
    from bindra.manuscript.followup_models import CachedFeatures, FollowupModel, FollowupModelConfig
    torch.manual_seed(4)
    model = FollowupModel(FollowupModelConfig(arm=arm, protein_dim=4, ligand_dim=4,
                          graph_components=(4, 4, 4), model_dim=8, cross_attention_heads=2,
                          pool_heads=2, film_bottleneck=8, score_hidden=8, dropout=0)).eval()
    cached = CachedFeatures(torch.randn(1, 3, 4), torch.tensor([[True, True, False]]),
                            torch.randn(1, 3, 4), torch.tensor([[True, True, True]]),
                            torch.tensor([[True, False, False]]), torch.randn(1, 12))
    bundle = adapted_attribution_inputs(model, cached)
    assert set(bundle.inputs) == expected
    torch.testing.assert_close(bundle.predictor(bundle.inputs), model(cached).values, rtol=0, atol=0)
    # A near-input baseline gives a well-resolved completeness check even for
    # the real LayerNorm/attention nonlinearities, without an expensive run.
    result = integrated_gradients(bundle.predictor, bundle.inputs, masks=bundle.masks,
                                 baselines={k: .99 * v for k, v in bundle.inputs.items()},
                                 branch_kinds=bundle.branch_kinds, steps=8)
    assert result.completeness_error.abs().max() < 1e-5
    gx = gradient_x_input(bundle.predictor, bundle.inputs, masks=bundle.masks)
    assert set(gx) == expected
    if "protein" in expected:
        assert gx["protein"][0, 2].count_nonzero() == 0
    for name in {"fingerprint", "descriptors", "physical_mean"} & expected:
        assert result.branch_absolute_totals[name].item() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_ig_chunking_preserves_closure_batch_mask_and_works_under_inference_mode():
    inputs = {"p": torch.tensor([[[1.], [3.]], [[2.], [4.]]])}
    mask = torch.tensor([[True, False], [False, True]])
    def predictor(x):
        assert x["p"].shape[0] == 2
        return (x["p"] * mask[..., None]).sum((1, 2))
    with torch.inference_mode():
        result = integrated_gradients(predictor, inputs, masks={"p": mask}, chunk_size=1)
    assert result.attribution_sum.tolist() == [1., 4.]


@pytest.mark.parametrize("kwargs,match", [({"steps": 0}, "positive"),
                                         ({"masks": {"p": torch.ones(1, 2)}}, "boolean"),
                                         ({"branch_kinds": {"other": "global"}}, "every predictor input"),
                                         ({"baselines": {"p": torch.zeros(1, 1)}}, "baseline")])
def test_ig_rejects_invalid_metadata(kwargs, match):
    with pytest.raises(ValueError, match=match):
        integrated_gradients(lambda x: x["p"].sum(1), {"p": torch.ones(1, 2)}, **kwargs)


def test_ig_requires_fp32_eval_callable():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    with pytest.raises(ValueError, match="evaluation mode"):
        integrated_gradients(model, {"p": torch.ones(1, 2)})
    with pytest.raises(ValueError, match="FP32"):
        integrated_gradients(lambda x: x["p"].sum(1).double(), {"p": torch.ones(1, 2)})


def test_nonfinite_endpoint_gradient_is_a_reportable_numerical_failure():
    with pytest.raises(ValueError, match="nonfinite gradient at quadrature"):
        integrated_gradients(lambda x: x["p"].sqrt().sum(1), {"p": torch.ones(1, 2)})
    with pytest.raises(ValueError, match="nonfinite gradient at input"):
        gradient_x_input(lambda x: x["p"].sqrt().sum(1), {"p": torch.zeros(1, 2)})


def test_bond_atom_projection_preserves_signed_sum_and_global_separation():
    scores = torch.tensor([[4., -2., 3., 9., 100.]])
    mapped = project_physical_tokens_to_atoms(scores, [(0, 1), (1, 2), (3,), None, None],
                                             ["bond", "bond", "atom", "knowledge", "padding"], n_atoms=4)
    assert mapped.atom_scores.tolist() == [[2., 1., -1., 3.]]
    assert mapped.unassigned_token_scores.tolist() == [[0., 0., 0., 9., 100.]]
    torch.testing.assert_close(mapped.atom_scores.sum(-1) + mapped.unassigned_token_scores.sum(-1), scores.sum(-1))
    absolute = project_physical_tokens_to_atoms(scores.abs(), [(0, 1), (1, 2), (3,), None, None],
                                               ["bond", "bond", "atom", "knowledge", "padding"], n_atoms=4)
    assert absolute.atom_scores[0, 1] == 3  # abs after summing would give 1.


@pytest.mark.parametrize("mapping,kinds,match", [([(0, 1)], ["global"], "cannot be assigned"),
                                                ([(0, 4)], ["bond"], "outside"),
                                                ([(0, 0)], ["bond"], "distinct")])
def test_bond_mapping_rejects_global_or_invalid_atoms(mapping, kinds, match):
    with pytest.raises(ValueError, match=match):
        project_physical_tokens_to_atoms(torch.ones(1, 1), mapping, kinds, n_atoms=3)


def test_matched_perturbations_are_ranked_count_matched_and_reproducible():
    x = {"global": torch.ones(1, 100)}
    coefficients = torch.arange(1., 101.).reshape(1, 100)
    predictor = lambda features: (features["global"] * coefficients).sum(1)
    ig = integrated_gradients(predictor, x)
    kwargs = {"label_scale": "pKd", "seed": 22}
    results = matched_perturbations(predictor, x, ig, **kwargs)
    assert results == matched_perturbations(predictor, x, ig, **kwargs)
    assert len(results) == 4 * 12
    for fraction in [.01, .05, .1, .2]:
        rows = [row for row in results if row["fraction"] == fraction]
        top, low = rows[:2]
        assert top["absolute_change"] > low["absolute_change"]
        assert all(row["selected_units"] == int(fraction * 100) for row in rows)
        assert all(row["signed_change"] < 0 for row in rows)
        assert sum(row["method"] == "random" for row in rows) == 10
        assert all(row["intervention"].startswith("potentially_OOD") for row in rows)


def test_perturbation_never_selects_padding_and_zero_valid_units_are_explicit():
    x = {"tokens": torch.ones(2, 3, 2)}
    mask = torch.tensor([[True, False, True], [False, False, False]])
    predictor = lambda inputs: (inputs["tokens"] * mask[..., None]).sum((1, 2))
    results = matched_perturbations(predictor, x, {"tokens": torch.ones_like(x["tokens"])},
                                    masks={"tokens": mask}, label_scale="KIBA_score", fractions=(.2,), random_repeats=2)
    assert all(1 not in row["selected_indices"] for row in results if row["example_index"] == 0)
    assert all(row["selected_units"] == 0 and row["signed_change"] == 0
               for row in results if row["example_index"] == 1)


def test_swap_map_alignment_uses_identities_and_right_physical_axis():
    reference = MapCoordinates("protein_residue", "sequence_digest", ("10", "11A", "12"))
    swapped = MapCoordinates("protein_residue", "sequence_digest", ("12", "10", "11A"))
    result = compare_swap_maps([1, 2, 3], [3, 1, 2], reference, swapped, swap_kind="ligand")
    assert result["pearson"] == pytest.approx(1.)
    assert result["mean_absolute_change"] == 0
    with pytest.raises(ValueError, match="axis and entity"):
        compare_swap_maps([1, 2, 3], [3, 1, 2], reference, swapped, swap_kind="target")
    other = MapCoordinates("protein_residue", "different_sequence", ("10", "11A", "12"))
    with pytest.raises(ValueError, match="entity identity"):
        compare_swap_maps([1, 2, 3], [1, 2, 3], reference, other, swap_kind="ligand")


def test_target_swap_uses_same_ligand_atom_mapping_and_partial_is_explicit():
    reference = MapCoordinates("ligand_atom", "chemical_digest", ("C0", "N1", "O2"))
    swapped = MapCoordinates("ligand_atom", "chemical_digest", ("O2", "C0"))
    with pytest.raises(ValueError, match="partial comparison"):
        compare_swap_maps([1, 2, 3], [3, 1], reference, swapped, swap_kind="target")
    result = compare_swap_maps([1, 2, 3], [3, 1], reference, swapped,
                               swap_kind="target", allow_partial=True)
    assert result["n_aligned"] == 2 and result["partial"]

