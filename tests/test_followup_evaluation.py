"""CPU integration checks at the study/evaluation/calibration boundary.

Predictions and checkpoint loaders are deliberately tiny stand-ins; the real
partition join, metrics, ordered exports, uncertainty fitting, serialization,
resume guards and report acceptance wiring run unchanged. Nothing accesses a
GPU or real manuscript data/checkpoints.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bindra.manuscript import followup_report, followup_study, followup_training
from bindra.manuscript.artifacts import sha256


def _frame(scale="pKd"):
    rows = []
    offset = 0
    for partition, count in [("train", 4), ("val", 6), ("cal", 19), ("test", 4)]:
        labels = np.linspace(5.5, 8.5, count) if scale == "pKd" else np.linspace(10, 14, count)
        # Intentionally nonlexicographic IDs; joins and predictions must retain
        # the frozen source order rather than sorting by textual source IDs.
        ids = [f"{partition}-{i:02}" for i in range(count)][::-1]
        for i, (pair, label) in enumerate(zip(ids, labels)):
            rows.append({"pair_id": pair, "smiles": "C" * (offset + i + 1),
                "sequence": "MAK" if i % 2 else "MNG", "leakage_key": f"normalized-parent-{offset+i}",
                "label": float(label), "partition": partition, "full_train": partition != "test",
                "at_detection_limit": False})
        offset += count
    return pd.DataFrame(rows)


def _study(tmp_path, monkeypatch, *, scale="pKd", canonical=False, arms=("E",)):
    dataset = "davis" if scale == "pKd" else "kiba"
    protocol = "warm" if canonical else "cold_drug"
    root = tmp_path/"synthetic-followup"
    frame = _frame(scale)
    folder = root/"data"/dataset
    (folder/protocol).mkdir(parents=True)
    frame.drop(columns=["partition", "full_train"]).to_parquet(folder/"pairs.parquet", index=False)
    frame[["pair_id", "partition", "full_train"]].iloc[::-1].to_parquet(folder/protocol/"assignments.parquet", index=False)
    pd.DataFrame(columns=["pair_id", "reason"]).to_parquet(folder/protocol/"exclusions.parquet", index=False)
    manifest = {"scale": scale, "runnable": True, "calibration_eligible": not canonical}
    followup_study.write_json(folder/protocol/"manifest.json", manifest)
    out = root/"experiments"/dataset/protocol
    out.mkdir(parents=True)
    followup_study.write_json(out/"selection.json", {"final_arms": list(arms), "alternative": "F"})
    store = SimpleNamespace(manifest={"schema": "explicitly-synthetic-frozen-features", "sha256": "fake-training-feature-contract"})
    saved_by_path, paths = {}, {}
    for arm in arms:
        paths[arm] = []
        for index, seed in enumerate(followup_training.SEEDS):
            member = out/arm/f"seed-{seed}"
            member.mkdir(parents=True)
            checkpoint = member/"best.pt"
            checkpoint.write_text(f"synthetic checkpoint identity only: {arm}/{seed}")
            followup_study.write_json(member/"memory_profile.json", {"physical_batch": 2, "device": "cpu"})
            train = frame[frame.full_train] if canonical else frame[frame.partition == "train"]
            validation = None if canonical else frame[frame.partition == "val"]
            saved_by_path[str(checkpoint)] = {
                "kind": followup_training.KIND,
                "identity": {"model_config": {"arm": arm, "label_scale": scale},
                    "fit_config": {"seed": seed, "fixed_epochs": 5 if canonical else None},
                    "training_sha256": followup_training.fingerprint(train),
                    "validation_sha256": followup_training.fingerprint(validation) if validation is not None else None,
                    "scale": scale, "feature_contract": deepcopy(store.manifest)},
                "normalization": {"fit_partition": "train", "output_scale": "raw"},
            }
            paths[arm].append(str(checkpoint))
    calls = []
    label_lookup = frame.set_index("pair_id").label.to_dict()
    def load_predictor(checkpoint, device="cpu"):
        assert device == "cpu", "integration tests may not access a GPU"
        path = str(checkpoint)
        calls.append({"operation": "load", "path": path})
        identity = saved_by_path[path]["identity"]
        return SimpleNamespace(seed=identity["fit_config"]["seed"], arm=identity["model_config"]["arm"]), deepcopy(saved_by_path[path])
    def predict(model, supplied_store, subset, *, device="cpu", batch_size=32):
        assert supplied_store is store and device == "cpu" and batch_size == 2
        part = set(subset.partition)
        assert len(part) == 1
        partition = next(iter(part))
        calls.append({"operation": "predict", "seed": model.seed, "arm": model.arm,
                      "partition": partition, "pair_ids": tuple(subset.pair_id)})
        seed_offset = [-.1, .1, .3][followup_training.SEEDS.index(model.seed)]
        # A calibration shift makes its residual quantile distinct from test
        # residuals, exercising the frozen calibration-to-test data flow.
        shift = (.5 if partition == "cal" else 0) + (.25 if model.arm == "C-matched" else 0)
        return np.array([label_lookup[pair] + seed_offset + shift for pair in subset.pair_id])
    monkeypatch.setattr(followup_training, "load_predictor", load_predictor)
    monkeypatch.setattr(followup_training, "predict", predict)
    # Bootstrap arithmetic is tested by its own module. Here we check that
    # contrasts receive the same frozen rows and ordered prediction vectors.
    from bindra.manuscript import report
    def paired_intervals(subset, first, second=None, **kwargs):
        assert tuple(subset.pair_id) == tuple(frame[frame.partition == "test"].pair_id)
        first = np.asarray(first)
        assert first.shape == (4,)
        return {"MSE": float(np.mean((first - subset.label.to_numpy()) ** 2)),
                "paired_difference": None if second is None else float(np.mean(
                    (first - subset.label.to_numpy()) ** 2 - (np.asarray(second) - subset.label.to_numpy()) ** 2)),
                "dependency_units": "synthetic_fixed_construct_and_series_groups"}
    monkeypatch.setattr(report, "paired_intervals", paired_intervals)
    return SimpleNamespace(root=root, frame=frame, manifest=manifest, out=out, store=store,
                           dataset=dataset, protocol=protocol, paths=paths, saved=saved_by_path, calls=calls)


@pytest.mark.parametrize("scale", ["pKd", "KIBA_score"])
def test_calibration_wiring_uses_independent_rows_and_numeric_json(tmp_path, monkeypatch, scale):
    fixture = _study(tmp_path, monkeypatch, scale=scale)
    arm_out = fixture.out/"E"
    result = followup_study._calibrate(fixture.frame, fixture.manifest, arm_out, fixture.store, "cpu", fixture.paths["E"])
    assert result["state"] == "complete"
    assert result["uniform_ensemble_90pct_conformal"]["label_scale"] == scale
    assert result["uniform_ensemble_90pct_conformal"]["order_statistic_rank"] == 18
    weights = result["validation_weights"]
    assert weights["selection_partition"] == "validation"
    assert weights["member_ids"] == tuple(sha256(path) for path in fixture.paths["E"])
    assert sum(weights["weights"]) == pytest.approx(1)
    assert weights["validation_mse"] <= weights["equal_weight_validation_mse"]
    calls = [row for row in fixture.calls if row["operation"] == "predict"]
    assert len(calls) == 9
    for call in calls:
        assert call["partition"] in {"val", "cal", "test"}
        assert call["pair_ids"] == tuple(fixture.frame[fixture.frame.partition == call["partition"]].pair_id)
    saved = json.loads((arm_out/"calibration.json").read_text())
    bounds = saved["test_coverage"]["bounds"]
    covered = saved["test_coverage"]["covered"]
    assert isinstance(bounds, list) and len(bounds) == 4 and all(len(pair) == 2 for pair in bounds)
    assert all(isinstance(value, (int, float)) for pair in bounds for value in pair)
    assert isinstance(covered, list) and all(isinstance(value, bool) for value in covered)
    assert saved["test_coverage"]["empirical_coverage"] == pytest.approx(np.mean(covered))
    assert saved["test_coverage"]["mean_interval_width"] == pytest.approx(np.diff(np.array(bounds), axis=1).mean())


def test_test_labels_cannot_select_ensemble_weights_or_calibration_radius(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch)
    first = followup_study._calibrate(fixture.frame, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    altered = fixture.frame.copy()
    altered.loc[altered.partition == "test", "label"] += 25
    second = followup_study._calibrate(altered, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    assert first["validation_weights"]["weights"] == second["validation_weights"]["weights"]
    assert first["uniform_ensemble_90pct_conformal"]["radius"] == second["uniform_ensemble_90pct_conformal"]["radius"]
    assert first["test_coverage"]["empirical_coverage"] > second["test_coverage"]["empirical_coverage"]


def test_canonical_full_pool_is_not_calibrated_and_loads_no_model(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch, canonical=True)
    result = followup_study._calibrate(fixture.frame, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    assert result["state"] == "NOT EVALUATED"
    assert "full-pool" in result["reason"]
    assert fixture.calls == []
    assert "test_coverage" not in result


@pytest.mark.parametrize("field", ["training_sha256", "validation_sha256", "scale", "feature_contract", "fixed_epochs"])
def test_checkpoint_provenance_must_match_calibration_partitions(tmp_path, monkeypatch, field):
    fixture = _study(tmp_path, monkeypatch)
    identity = fixture.saved[fixture.paths["E"][0]]["identity"]
    if field == "fixed_epochs":
        identity["fit_config"][field] = 5  # completed full-pool refit is not independently calibratable
    elif field == "feature_contract":
        identity[field] = {"schema": "different upstream checkpoint"}
    elif field == "scale":
        identity[field] = "KIBA_score"
    else:
        identity[field] = "mismatched-partition-digest"
    with pytest.raises(ValueError):
        followup_study._calibrate(fixture.frame, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    assert not (fixture.out/"E/calibration.json").exists()


def test_alias_exposure_disables_calibration_without_fabricated_intervals(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch)
    train = fixture.frame[fixture.frame.partition == "train"].iloc[0]
    exposed = fixture.frame.copy()
    row = exposed.index[exposed.partition == "cal"][0]
    exposed.loc[row, ["leakage_key", "sequence"]] = [train.leakage_key, train.sequence]
    result = followup_study._calibrate(exposed, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    assert result["state"] == "NOT EVALUATED"
    assert "partition overlap" in result["reason"]
    assert "uniform_ensemble_90pct_conformal" not in result
    saved = json.loads((fixture.out/"E/calibration.json").read_text())
    assert saved == result


def test_replicated_calibration_identity_is_exported_as_not_evaluated(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch)
    exposed = fixture.frame.copy()
    indices = exposed.index[exposed.partition == "cal"][:2]
    first = exposed.loc[indices[0]]
    exposed.loc[indices[1], ["leakage_key", "sequence"]] = [first.leakage_key, first.sequence]
    result = followup_study._calibrate(exposed, fixture.manifest, fixture.out/"E", fixture.store, "cpu", fixture.paths["E"])
    assert result["state"] == "NOT EVALUATED"
    assert "replicated normalized" in result["reason"]
    assert json.loads((fixture.out/"E/calibration.json").read_text()) == result


def test_evaluate_wires_three_members_ordered_ensemble_contrasts_and_source_arrays(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch, arms=("E", "C-matched"))
    joined, _ = followup_study.frames(fixture.root, fixture.dataset, fixture.protocol)
    assert tuple(joined.pair_id) == tuple(fixture.frame.pair_id)
    result = followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")
    assert {row["arm"] for row in result} == {"E", "C-matched"}
    assert all(row["three_seed_prediction_ensemble"] and row["n_test"] == 4 for row in result)
    ensemble = pd.read_parquet(fixture.out/"E/ensemble_predictions.parquet")
    test = fixture.frame[fixture.frame.partition == "test"]
    assert tuple(ensemble.pair_id) == tuple(test.pair_id)
    members = np.column_stack([ensemble[f"prediction_seed_{seed}"] for seed in followup_training.SEEDS])
    np.testing.assert_allclose(ensemble.predicted, members.mean(1), atol=1e-12)
    np.testing.assert_allclose(ensemble.member_SD, members.std(1, ddof=1), atol=1e-12)
    summary = json.loads((fixture.out/"E/summary.json").read_text())
    assert summary["ensemble_metrics"]["mse"] == pytest.approx(.01)
    assert summary["ensemble_metrics"]["concordance_index"] == pytest.approx(1)
    assert summary["test_predictions_sha256"] == sha256(fixture.out/"E/ensemble_predictions.parquet")
    for key in ["coverage", "retained_n", "MSE", "RMSE", "MAE", "mean_member_sample_sd"]:
        values = summary["uncertainty"]["risk_coverage"][key]
        assert isinstance(values, list) and len(values) == 4
        assert all(isinstance(value, (int, float)) for value in values)
    assert isinstance(summary["calibration"]["test_coverage"]["bounds"], list)
    contrasts = json.loads((fixture.out/"paired_contrasts.json").read_text())
    assert contrasts["E_vs_C-matched"]["paired_difference"] < 0
    for arm in ["E", "C-matched"]:
        assert len(json.loads((fixture.out/arm/"summary.json").read_text())["member_metrics"]) == 3
        for path in fixture.paths[arm]:
            metrics = json.loads(Path(path).with_name("metrics.json").read_text())
            assert metrics["checkpoint_sha256"] == sha256(path)
    assert (fixture.out/"complete.json").exists()


def test_frozen_evaluation_resume_reuses_results_and_rejects_changed_checkpoint(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch)
    followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")
    def forbid_inference(*args, **kwargs):
        raise AssertionError("frozen evaluation unexpectedly recomputed predictions")
    monkeypatch.setattr(followup_training, "predict", forbid_inference)
    monkeypatch.setattr(followup_training, "load_predictor", forbid_inference)
    assert followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")[0]["arm"] == "E"
    Path(fixture.paths["E"][1]).write_text("changed checkpoint")
    with pytest.raises(ValueError, match="member changed"):
        followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")


def test_canonical_evaluate_exports_test_only_without_unsupported_calibration(tmp_path, monkeypatch):
    fixture = _study(tmp_path, monkeypatch, canonical=True)
    followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")
    summary = json.loads((fixture.out/"E/summary.json").read_text())
    assert summary["calibration"]["state"] == "NOT EVALUATED"
    assert "test_coverage" not in summary["calibration"]
    predictions = [row for row in fixture.calls if row["operation"] == "predict"]
    assert len(predictions) == 3 and all(row["partition"] == "test" for row in predictions)


@pytest.mark.parametrize("artifact", ["results.csv", "selection.json", "paired_contrasts.json", "E/summary.json"])
def test_evaluation_completion_marker_binds_frozen_tables_and_summaries(tmp_path, monkeypatch, artifact):
    fixture = _study(tmp_path, monkeypatch)
    followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")
    complete = json.loads((fixture.out/"complete.json").read_text())
    assert complete["results_sha256"] == sha256(fixture.out/"results.csv")
    assert complete["selection_sha256"] == sha256(fixture.out/"selection.json")
    assert complete["paired_contrasts_sha256"] == sha256(fixture.out/"paired_contrasts.json")
    assert complete["summary_sha256"]["E"] == sha256(fixture.out/"E/summary.json")
    target = fixture.out/artifact
    if artifact == "results.csv":
        values = pd.read_csv(target)
        values.loc[0, "mse"] = .000001
        values.to_csv(target, index=False)
    else:
        values = json.loads(target.read_text())
        values["deliberately_changed_after_freeze"] = True
        target.write_text(json.dumps(values))
    def forbid_inference(*args, **kwargs):
        raise AssertionError("changed frozen results must be rejected before new inference")
    monkeypatch.setattr(followup_training, "load_predictor", forbid_inference)
    monkeypatch.setattr(followup_training, "predict", forbid_inference)
    with pytest.raises(ValueError, match="frozen research"):
        followup_study.evaluate(fixture.root, fixture.dataset, fixture.protocol, fixture.store, "cpu")


def test_report_uses_actual_explanation_summary_marker_without_claiming_missing_work(tmp_path, monkeypatch):
    # This test exercises report acceptance, not rendering a repeated 600-dpi
    # design diagram; figure geometry has separate render-and-review checks.
    monkeypatch.setattr(followup_report, "_design_figure", lambda root: None, raising=False)
    explanations = tmp_path/"explanations"
    explanations.mkdir()
    followup_study.write_json(explanations/"summary.json", {"complete": True,
        "completed_member_cases": 90, "expected_member_cases": 90, "failures": []})
    assert not (explanations/"complete.json").exists()  # runner's actual root marker is summary.json
    acceptance = followup_report.report(tmp_path)
    assert acceptance["explanations_complete"]
    assert not acceptance["experiments_complete"] and not acceptance["manuscript_ready"]
    assert len(acceptance["pending_comparisons"]) == 15
    dashboard = json.loads((tmp_path/"dashboard.json").read_text())
    assert dashboard["acceptance"]["explanations_complete"]
    assert pd.read_csv(tmp_path/"results.csv").empty
