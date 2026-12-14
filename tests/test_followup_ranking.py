"""CPU-mocked fits, real ranking-selection metrics and immutable resume checks."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript import followup_ranking as ranking
from bindra.manuscript import followup_study as study
from bindra.manuscript import followup_training as training
from bindra.manuscript.artifacts import sha256, write_json


def fixture(tmp_path, monkeypatch, *, offsets=None, constant_validation=False):
    root = tmp_path
    parts = ["train"] * 6 + ["val"] * 4 + ["test"] * 4
    frame = pd.DataFrame({"pair_id": [f"pair-{i}" for i in range(14)],
        "smiles": ["CCO", "CCN"] * 7, "sequence": ["MAAAA"] * 14,
        "label": [5., 6., 7., 8., 5., 9., 5., 6., 7., 8., 5., 6., 7., 8.],
        "partition": parts, "full_train": [p != "test" for p in parts]})
    if constant_validation: frame.loc[frame.partition.eq("val"), "label"] = 6.
    frame["at_detection_limit"] = frame.label.eq(5.)
    choices = {arm: {"validation_mse": mse, "dropout": .2, "learning_rate": 1e-4,
                     "configuration": 1, "duration": 11, "checkpoint": "upstream-selection.pt"}
               for arm, mse in (("E", .3), ("F", .2), ("G", .25))}
    choice = root / "experiments/davis/warm/selection.json"
    write_json(choice, {"arms": choices, "test_labels_used": False})
    store = SimpleNamespace(manifest={"schema": "cpu-fixture-frozen-feature-cache", "ligand_checkpoint_sha256": "five-epoch-pretraining"})
    calls, fits, predictions = [], [], []
    durations = {0.: 7, .05: 9, .1: 8, .2: 6}
    # .10 has the smallest MSE but swaps the final two validation ranks.
    offsets = offsets or {0.: np.ones(4), .05: np.full(4, .7), .1: np.array([.1, .1, .6, -.6]), .2: np.full(4, .8)}
    state = {"failure": None}
    def frames(*args): return frame.copy(), {"scale": "pKd", "runnable": True, "official": True, "dataset": "davis"}
    monkeypatch.setattr(study, "frames", frames)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("ranking tests must never initialize CUDA"))

    def fit(model_config, feature_store, train, validation, destination, *, config, device):
        assert device == "cpu"
        assert feature_store is store
        call = {"model": model_config, "config": config, "train": train.copy(),
                "val": validation.copy() if validation is not None else None, "destination": Path(destination)}
        calls.append(call)
        if state["failure"] and state["failure"](call):
            state["failure"] = None
            raise RuntimeError("simulated interrupted final fit")
        path = Path(destination)
        checkpoint = path / "best.pt"
        if not (path / "complete.json").exists():
            path.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(f"mock-checkpoint:{model_config.arm}:{config.ranking_weight}:{config.seed}".encode())
            write_json(path / "memory_profile.json", {"physical_batch": 2})
            write_json(path / "mock-model.json", {"weight": config.ranking_weight, "seed": config.seed})
            write_json(path / "complete.json", {"checkpoint_sha256": sha256(checkpoint),
                "best_epoch": config.fixed_epochs or durations[config.ranking_weight], "best_validation_mse": .1})
            fits.append(call)
        return checkpoint

    def load(checkpoint, device):
        assert device == "cpu"
        return SimpleNamespace(**study.read(Path(checkpoint).with_name("mock-model.json"))), {}

    def predict(model, feature_store, rows, *, device, batch_size):
        assert device == "cpu" and feature_store is store
        assert rows.partition.nunique() == 1
        partition = rows.partition.iloc[0]
        predictions.append((partition, model.weight, model.seed, rows.pair_id.tolist()))
        if partition == "val":
            assert model.seed == training.SEEDS[0]
            return rows.label.to_numpy() + offsets[model.weight]
        assert partition == "test"
        # Selection must be frozen before any test prediction/metric is possible.
        assert (root / "ranking/selection.json").exists()
        # Feature-only test prediction: poisoning test labels cannot alter it.
        return np.array([5.2, 6.2, 7.2, 8.2]) + (model.seed - training.SEEDS[0]) / 100 + model.weight

    monkeypatch.setattr(training, "fit", fit)
    monkeypatch.setattr(training, "load_predictor", load)
    monkeypatch.setattr(training, "predict", predict)
    return SimpleNamespace(root=root, frame=frame, store=store, calls=calls, fits=fits,
                           predictions=predictions, choices=choices, state=state)


def test_nonzero_requires_both_lower_validation_mse_and_no_ci_degradation(tmp_path, monkeypatch):
    context = fixture(tmp_path, monkeypatch)
    result = ranking.run(context.root, context.store, device="cpu")
    selected = study.read(context.root / "ranking/selection.json")
    assert selected["arm"] == "F"
    assert selected["selected_weight"] == .05
    trials = {row["weight"]: row for row in selected["all_attempts"]}
    assert trials[.1]["validation_mse"] < trials[.05]["validation_mse"] < trials[0.]["validation_mse"]
    assert trials[.1]["validation_within_target_CI"] < trials[0.]["validation_within_target_CI"]
    assert trials[.05]["validation_within_target_CI"] == trials[0.]["validation_within_target_CI"]
    assert not selected["test_labels_used"] and not result["test_outcome_selection"]
    assert len(selected["all_attempts"]) == 4
    assert set(result["test_results"]) == {"0.0", "0.05"}


@pytest.mark.parametrize("mode", ["worse_mse", "equal_mse", "undefined_ci"])
def test_zero_retained_without_strictly_qualifying_nonzero(tmp_path, monkeypatch, mode):
    if mode == "worse_mse": offsets = {0.: np.full(4, .1), .05: np.full(4, .2), .1: np.full(4, .3), .2: np.full(4, .4)}
    elif mode == "equal_mse": offsets = {weight: np.ones(4) for weight in (0., .05, .1, .2)}
    else: offsets = {0.: np.ones(4), .05: np.full(4, .2), .1: np.full(4, .3), .2: np.full(4, .4)}
    context = fixture(tmp_path, monkeypatch, offsets=offsets, constant_validation=mode == "undefined_ci")
    result = ranking.run(context.root, context.store, device="cpu")
    assert result["selected_weight"] == 0.
    assert set(result["test_results"]) == {"0.0"}
    assert len([c for c in context.calls if c["val"] is None]) == 3


def test_equal_eligible_validation_mse_breaks_tie_by_smaller_weight(tmp_path, monkeypatch):
    offsets = {0.: np.ones(4), .05: np.full(4, .5), .1: np.full(4, .5), .2: np.full(4, .8)}
    context = fixture(tmp_path, monkeypatch, offsets=offsets)
    assert ranking.run(context.root, context.store, device="cpu")["selected_weight"] == .05


def test_censored_only_ci_degradation_cannot_reject_eligible_rank_improvement(tmp_path, monkeypatch):
    # The detection-limit row is emphasized here: its prediction crosses a
    # measured rank, while the three uncensored ranks stay correctly ordered.
    offsets = {0.: np.full(4, 2.), .05: np.array([2.5, .5, .5, .5]),
               .1: np.full(4, 2.), .2: np.full(4, 2.)}
    context = fixture(tmp_path, monkeypatch, offsets=offsets)
    validation = context.frame[context.frame.partition.eq("val")]
    y = validation.label.to_numpy()
    full_baseline = study._metrics(validation, y + offsets[0.], "pKd")
    full_candidate = study._metrics(validation, y + offsets[.05], "pKd")
    assert full_candidate["within_target"]["macro_CI"] < full_baseline["within_target"]["macro_CI"]
    result = ranking.run(context.root, context.store, device="cpu")
    assert result["selected_weight"] == .05
    selected = study.read(context.root / "ranking/selection.json")
    trials = {row["weight"]: row for row in selected["all_attempts"]}
    assert trials[0.]["validation_within_target_CI"] == trials[.05]["validation_within_target_CI"] == 1.
    assert trials[.05]["CI_eligible_validation_n"] == 3
    # MSE still includes the published detection-limit value, including its
    # deliberately large residual; this is not the .25 uncensored-only MSE.
    assert trials[.05]["validation_mse"] == 1.75
    assert "MSE retains all official labels" in selected["validation_CI_scope"]


def test_all_censored_validation_has_no_eligible_ci_and_keeps_zero(tmp_path, monkeypatch):
    offsets = {0.: np.ones(4), .05: np.full(4, .2), .1: np.full(4, .3), .2: np.full(4, .4)}
    context = fixture(tmp_path, monkeypatch, offsets=offsets)
    mask = context.frame.partition.eq("val")
    context.frame.loc[mask, "label"] = 5.
    context.frame.loc[mask, "at_detection_limit"] = True
    result = ranking.run(context.root, context.store, device="cpu")
    assert result["selected_weight"] == 0.
    trials = study.read(context.root / "ranking/selection.json")["all_attempts"]
    assert all(row["CI_eligible_validation_n"] == 0 and row["validation_within_target_CI"] is None for row in trials)


def test_control_batches_configs_and_refit_seeds_are_matched(tmp_path, monkeypatch):
    context = fixture(tmp_path, monkeypatch)
    ranking.run(context.root, context.store, device="cpu")
    selection = [call for call in context.calls if call["val"] is not None]
    assert [call["config"].ranking_weight for call in selection] == [0., .05, .1, .2]
    assert all(call["config"].ranking_grouped for call in context.calls)
    assert {call["model"].arm for call in context.calls} == {"F"}
    assert {call["model"].dropout for call in context.calls} == {.2}
    assert {call["config"].learning_rate for call in context.calls} == {1e-4}
    assert {call["config"].seed for call in selection} == {training.SEEDS[0]}
    reference = None
    for call in selection:
        assert set(call["train"].partition) == {"train"}
        assert set(call["val"].partition) == {"val"}
        ids = [tuple(group) for group in training.chunks(call["train"], 2, training.SEEDS[0], grouped=call["config"].ranking_grouped)]
        if reference is None: reference = ids
        assert reference == ids
    finals = [call for call in context.calls if call["val"] is None]
    assert Counter((call["config"].ranking_weight, call["config"].seed) for call in finals) == Counter((weight, seed) for weight in (0., .05) for seed in training.SEEDS)
    for call in finals:
        assert set(call["train"].partition) == {"train", "val"}
        assert call["config"].fixed_epochs == (7 if call["config"].ranking_weight == 0 else 9)
    ensemble = pd.read_parquet(context.root / "ranking/weight-0.05/ensemble_predictions.parquet")
    columns = [f"prediction_seed_{seed}" for seed in training.SEEDS]
    np.testing.assert_array_equal(ensemble.predicted, ensemble[columns].mean(axis=1))


def test_poisoning_test_labels_does_not_select_weight_or_change_predictions(tmp_path, monkeypatch):
    first = fixture(tmp_path / "original", monkeypatch)
    ranking.run(first.root, first.store, device="cpu")
    original_selection = study.read(first.root / "ranking/selection.json")
    original_predictions = pd.read_parquet(first.root / "ranking/weight-0.05/ensemble_predictions.parquet")
    second = fixture(tmp_path / "poisoned", monkeypatch)
    second.frame.loc[second.frame.partition.eq("test"), "label"] = [100000., -100000., 50000., -50000.]
    ranking.run(second.root, second.store, device="cpu")
    poisoned_selection = study.read(second.root / "ranking/selection.json")
    assert original_selection == poisoned_selection
    poisoned_predictions = pd.read_parquet(second.root / "ranking/weight-0.05/ensemble_predictions.parquet")
    np.testing.assert_array_equal(original_predictions.predicted, poisoned_predictions.predicted)


def test_completed_resume_does_not_refit_or_repredict(tmp_path, monkeypatch):
    context = fixture(tmp_path, monkeypatch)
    first = ranking.run(context.root, context.store, device="cpu")
    calls, predictions = len(context.calls), len(context.predictions)
    assert ranking.run(context.root, context.store, device="cpu") == first
    assert len(context.calls) == calls
    assert len(context.predictions) == predictions


@pytest.mark.parametrize("problem", ["scale", "dataset", "endpoint"])
def test_ranking_rejects_wrong_label_contract_before_any_fit(tmp_path, monkeypatch, problem):
    context = fixture(tmp_path, monkeypatch)
    manifest = {"scale": "pKd", "dataset": "davis", "official": True, "runnable": True}
    if problem == "scale": manifest["scale"] = "KIBA_score"
    elif problem == "dataset": manifest["dataset"] = "kiba"
    else: context.frame["endpoint"] = "Ki"
    monkeypatch.setattr(study, "frames", lambda *args: (context.frame.copy(), manifest))
    with pytest.raises(ValueError):
        ranking.run(context.root, context.store, device="cpu")
    assert not context.calls
    assert not context.predictions


@pytest.mark.parametrize("mutation", ["label", "partition", "detection_limit", "architecture", "feature_contract"])
def test_completed_resume_rejects_changed_data_or_model_contract(tmp_path, monkeypatch, mutation):
    context = fixture(tmp_path, monkeypatch)
    ranking.run(context.root, context.store, device="cpu")
    if mutation == "label": context.frame.loc[0, "label"] += .1
    elif mutation == "partition": context.frame.loc[0, "partition"] = "val"
    elif mutation == "detection_limit": context.frame.loc[0, "at_detection_limit"] = False
    elif mutation == "feature_contract": context.store.manifest["ligand_checkpoint_sha256"] = "different-pretraining"
    else:
        context.choices["F"]["dropout"] = .1
        write_json(context.root / "experiments/davis/warm/selection.json", {"arms": context.choices})
    with pytest.raises(ValueError, match="identity changed"):
        ranking.run(context.root, context.store, device="cpu")


@pytest.mark.parametrize("artifact", ["weight-0/seed-20261001/best.pt", "weight-0.05/ensemble_predictions.parquet", "validation_trials.csv"])
def test_completed_resume_rejects_modified_or_missing_artifacts(tmp_path, monkeypatch, artifact):
    context = fixture(tmp_path, monkeypatch)
    ranking.run(context.root, context.store, device="cpu")
    path = context.root / "ranking" / artifact
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="ranking artifact changed"):
        ranking.run(context.root, context.store, device="cpu")


def test_interrupted_final_refit_resumes_without_redoing_completed_fits(tmp_path, monkeypatch):
    context = fixture(tmp_path, monkeypatch)
    context.state["failure"] = lambda call: call["val"] is None and call["config"].ranking_weight == .05 and call["config"].seed == training.SEEDS[1]
    with pytest.raises(RuntimeError, match="simulated interrupted"):
        ranking.run(context.root, context.store, device="cpu")
    completed = {str(call["destination"]) for call in context.fits}
    assert not (context.root / "ranking/complete.json").exists()
    result = ranking.run(context.root, context.store, device="cpu")
    assert result["state"] == "complete"
    counts = Counter(str(call["destination"]) for call in context.fits)
    assert all(counts[path] == 1 for path in completed)
    assert len(context.fits) == 10  # four selections + two weights x three seeds.
