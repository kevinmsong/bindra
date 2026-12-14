"""Local baseline selection and train-only preprocessing, without real fits."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from bindra.manuscript.followup_classical import (
    N_FEATURES, RIDGE_CONFIGS, RF_CONFIGS, feature_cache, molecule_features,
    run_classical, sequence_features,
)


def fixture_data():
    smiles = ["CCO", "CCN", "CCC", "CO", "CNC", "c1ccccc1"]
    sequence = ["ACDEFG", "AAAAAA", "GGGGGG", "WWYFWY"]
    frame = pd.DataFrame({"pair_id": [f"pair-{i}" for i in range(18)],
                          "smiles": [smiles[i % len(smiles)] for i in range(18)],
                          "sequence": [sequence[i % len(sequence)] for i in range(18)],
                          "label": [5 + (i % 5) / 2 for i in range(18)]})
    partitions = ["train"] * 8 + ["val"] * 4 + ["cal"] * 3 + ["test"] * 3
    assignments = pd.DataFrame({"pair_id": frame.pair_id, "partition": partitions})
    return frame, assignments


def small_run(frame, assignments, out, **kw):
    return run_classical(frame, assignments, out, "pKd", seeds=(101, 102, 103),
                          ridge_configs=({"alpha": 1.}, {"alpha": 100.}),
                          rf_configs=({"n_estimators": 3, "max_features": "sqrt",
                                       "min_samples_leaf": 1},
                                      {"n_estimators": 3, "max_features": .25,
                                       "min_samples_leaf": 2}), n_jobs=1, **kw)


def test_descriptors_have_declared_dimensions_and_unknown_policy():
    assert len(RIDGE_CONFIGS) == len(RF_CONFIGS) == 6
    assert molecule_features("CCO").shape == (2048,)
    assert set(np.unique(molecule_features("CCO"))).issubset({0, 1})
    counts = sequence_features("AC")
    assert counts.shape == (420,)
    assert counts[0] == counts[1] == .5
    assert counts[21] == 1  # ordered A->C, not C->A.
    unknown = sequence_features("AXC")
    np.testing.assert_allclose(unknown[:20].sum(), 2 / 3)
    assert unknown[20:].sum() == 0
    with pytest.raises(ValueError, match="invalid"):
        molecule_features("not-a-smiles")
    with pytest.raises(ValueError, match="nonempty"):
        sequence_features("")


def test_feature_cache_order_and_label_independence(tmp_path):
    frame, _ = fixture_data()
    features, manifest = feature_cache(frame, tmp_path)
    assert features.shape == (18, N_FEATURES)
    changed = frame.copy()
    changed.label += 10000
    again, same = feature_cache(changed, tmp_path)
    np.testing.assert_array_equal(features, again)
    assert same == manifest
    with pytest.raises(ValueError, match="input/schema mismatch"):
        feature_cache(frame.iloc[::-1], tmp_path)


def test_controls_select_validation_only_and_scale_training_only(tmp_path):
    frame, assignments = fixture_data()
    summary = small_run(frame, assignments, tmp_path / "first")
    assert summary["ridge_final_fits"] == 1
    assert summary["random_forest_final_fits"] == 3
    ridge = joblib.load(tmp_path / "first/models/ridge/None/model.joblib")
    assert ridge["scaler"].n_samples_seen_ == 8
    predictions = pd.read_parquet(tmp_path / "first/predictions.parquet")
    assert predictions[predictions.method.eq("ridge")].seed.isna().all()
    assert predictions.loc[predictions.partition.eq("val"),
                            "validation_eligible_for_ensemble_weights"].all()
    assert predictions.loc[predictions.partition.eq("cal"), "calibration_eligible"].all()
    assert set(predictions[predictions.supervised_training_row].partition) == {"train"}
    poisoned = frame.copy()
    poisoned.loc[assignments.partition.isin(["test", "cal"]), "label"] = 99999
    second = small_run(poisoned, assignments, tmp_path / "poisoned")
    assert second["selection"] == summary["selection"]
    a = pd.read_parquet(tmp_path / "first/random_forest_ensemble_predictions.parquet")
    b = pd.read_parquet(tmp_path / "poisoned/random_forest_ensemble_predictions.parquet")
    np.testing.assert_array_equal(a.prediction, b.prediction)


def test_canonical_refit_has_no_postfit_validation_eligibility_or_cal_leak(tmp_path):
    frame, assignments = fixture_data()
    assignments["full_train"] = assignments.partition.isin(["train", "val"])
    summary = small_run(frame, assignments, tmp_path / "refit", canonical_full_refit=True)
    assert summary["counts"]["final_supervised"] == 12
    ridge = joblib.load(tmp_path / "refit/models/ridge/None/model.joblib")
    assert ridge["scaler"].n_samples_seen_ == 12
    predictions = pd.read_parquet(tmp_path / "refit/predictions.parquet")
    assert not predictions.validation_eligible_for_ensemble_weights.any()
    assert predictions.loc[predictions.partition.eq("cal"), "calibration_eligible"].all()
    contaminated = assignments.copy()
    contaminated.loc[contaminated.partition.eq("cal"), "full_train"] = True
    with pytest.raises(ValueError, match="cannot use calibration"):
        small_run(frame, contaminated, tmp_path / "bad", canonical_full_refit=True)


def test_completed_resume_validates_artifacts_and_does_not_refit(tmp_path, monkeypatch):
    frame, assignments = fixture_data()
    first = small_run(frame, assignments, tmp_path)
    import bindra.manuscript.followup_classical as module
    monkeypatch.setattr(module, "_fit", lambda *a, **kw: pytest.fail("completed fits must not rerun"))
    second = small_run(frame, assignments, tmp_path)
    assert first == second
    predictions = tmp_path / "random_forest_ensemble_predictions.parquet"
    predictions.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        small_run(frame, assignments, tmp_path)


def test_label_scale_and_observation_assignments_are_explicit(tmp_path):
    frame, assignments = fixture_data()
    with pytest.raises(ValueError, match="score scale"):
        run_classical(frame, assignments, tmp_path / "badscale", "pKi")
    with pytest.raises(ValueError, match="uniquely"):
        small_run(pd.concat([frame, frame.iloc[:1]]), assignments, tmp_path / "duplicates")
    with pytest.raises(ValueError, match="match frame"):
        small_run(frame, assignments.iloc[:-1], tmp_path / "missing")
    assignments["partition"] = "invalid"
    with pytest.raises(ValueError, match="unknown partition"):
        small_run(frame, assignments, tmp_path / "invalid")
