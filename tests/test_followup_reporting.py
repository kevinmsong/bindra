"""Executed-result integrity, real publication exports, and classical scoring.

All sources are explicitly synthetic and live under pytest's temporary root.
The render test calls the actual vector/600-dpi exporter; acceptance-only tests
skip repeated rendering while retaining real report/marker/source validation.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from bindra.manuscript import followup_report, followup_study, followup_training
from bindra.manuscript.artifacts import sha256
from bindra.manuscript.followup_uncertainty import risk_coverage_curve


SEEDS = followup_training.SEEDS
ARMS = ("A", "B", "C", "D", "E", "F", "G", "C-matched")


def _json(path, value):
    followup_study.write_json(path, value)


def _source_frame():
    labels = [5.5, 6.25, 7.4, 8.5]
    return pd.DataFrame({"pair_id": ["pair-z", "pair-a", "pair-c", "pair-b"],
        "smiles": ["CC", "CCO", "CCN", "CCCC"], "sequence": ["MAK", "MNG", "MAK", "MNG"],
        "label": labels, "partition": ["test"] * 4, "full_train": [False] * 4})


def _neural_results(root, *, arms=ARMS):
    folder = root/"experiments/davis/warm"
    folder.mkdir(parents=True)
    test = _source_frame()
    result_rows = []
    for index, arm in enumerate(arms):
        directory = folder/arm
        directory.mkdir()
        errors = np.array([.2, -.1, .4, -.2]) * (1 + index * .05)
        spread = np.array([.02, .04, .07, .1])
        members = test.label.to_numpy()[None] + errors[None] + np.array([-1., 0., 1.])[:, None] * spread[None]
        prediction = members.mean(0)
        export = test[["pair_id", "smiles", "sequence", "label"]].copy()
        export["predicted"], export["member_SD"], export["scale"] = prediction, members.std(0, ddof=1), "pKd"
        for seed, values in zip(SEEDS, members):
            export[f"prediction_seed_{seed}"] = values
            member_dir = directory/f"seed-{seed}"
            member_dir.mkdir()
            checkpoint = member_dir/"best.pt"
            checkpoint.write_text(f"synthetic frozen member: {arm}/{seed}")
            _json(member_dir/"metrics.json", {"checkpoint_sha256": sha256(checkpoint), "performance": {
                "full_test_inference_seconds": .1, "inference_pairs_per_second": 40.,
                "training_seconds": 1., "epochs_completed": 2, "trainable_parameters": 123,
                "memory_profile": {"peak_memory_bytes": 1024}}})
        export.to_parquet(directory/"ensemble_predictions.parquet", index=False)
        metric = followup_study._metrics(test, prediction, "pKd")
        row = {"dataset": "davis", "protocol": "warm", "arm": arm, "scale": "pKd", "n_test": 4,
               **{key: metric[key] for key in ("mse", "rmse", "mae", "concordance_index")},
               "three_seed_prediction_ensemble": True}
        result_rows.append(row)
        _json(directory/"summary.json", {"ensemble_metrics": metric, "seeds": list(SEEDS),
            "member_metrics": [followup_study._metrics(test, values, "pKd") for values in members],
            "sampling_intervals": {"mse": {"low": metric["mse"] * .8, "high": metric["mse"] * 1.2},
                                   "concordance_index": {"low": .9, "high": 1.}},
            "test_predictions_sha256": sha256(directory/"ensemble_predictions.parquet"),
            "calibration": {"state": "NOT EVALUATED", "reason": "canonical full-pool refit"},
            "uncertainty": {"risk_coverage": risk_coverage_curve(prediction, test.label, spread,
                                                               prediction_pair_ids=test.pair_id)}})
    pd.DataFrame(result_rows).to_csv(folder/"results.csv", index=False)
    _json(folder/"selection.json", {"final_arms": list(arms), "alternative": "F"})
    _json(folder/"complete.json", {"arms": list(arms), "test_rows": 4,
                                  "results_sha256": sha256(folder/"results.csv")})
    return folder


def _skip_render(monkeypatch):
    from bindra.manuscript import figures
    def close_only(fig, *args, **kwargs):
        figures.plt.close(fig)
    monkeypatch.setattr(figures, "save", close_only)


def _pending(acceptance):
    return {(row["dataset"], row["protocol"]): row for row in acceptance["pending_comparisons"]}


@pytest.mark.parametrize("failure,expected", [
    ("completion", "completion marker missing"),
    ("selection", "selection missing"),
    ("arms", "arm set differs"),
    ("prediction", "prediction integrity failed"),
    ("results", "frozen result table integrity failed"),
])
def test_report_preserves_executed_rows_but_rejects_incomplete_or_changed_protocol(tmp_path, monkeypatch, failure, expected):
    folder = _neural_results(tmp_path, arms=("E", "C-matched", "F"))
    if failure == "completion":
        (folder/"complete.json").unlink()
    elif failure == "selection":
        (folder/"selection.json").unlink()
    elif failure == "arms":
        _json(folder/"selection.json", {"final_arms": ["E", "C-matched", "G"], "alternative": "G"})
    elif failure == "prediction":
        frame = pd.read_parquet(folder/"E/ensemble_predictions.parquet")
        frame.loc[0, "predicted"] += .5
        frame.to_parquet(folder/"E/ensemble_predictions.parquet", index=False)
    else:
        frame = pd.read_csv(folder/"results.csv")
        frame.loc[0, "mse"] = .000001
        frame.to_csv(folder/"results.csv", index=False)
    _skip_render(monkeypatch)
    acceptance = followup_report.report(tmp_path)
    assert expected in _pending(acceptance)[("davis", "warm")]["reason"]
    assert not acceptance["experiments_complete"] and not acceptance["manuscript_ready"]
    visible = pd.read_csv(tmp_path/"results.csv")
    assert len(visible) == 3 and set(visible.arm) == {"E", "C-matched", "F"}
    assert len(pd.read_csv(tmp_path/"individual_model_metrics.csv")) == 9
    assert len(pd.read_csv(tmp_path/"runtime_performance.csv")) == 9
    assert "Incomplete experiments are NOT EVALUATED" in (tmp_path/"RESULTS.md").read_text()


def test_valid_protocol_is_removed_from_pending_but_other_experiments_remain_pending(tmp_path, monkeypatch):
    _neural_results(tmp_path, arms=("E", "C-matched", "F"))
    _skip_render(monkeypatch)
    acceptance = followup_report.report(tmp_path)
    assert ("davis", "warm") not in _pending(acceptance)
    assert len(acceptance["pending_comparisons"]) == 14
    assert not acceptance["experiments_complete"] and not acceptance["manuscript_ready"]
    assert len(acceptance["pending_classical_comparisons"]) == 15
    # No audited parameter counts means no invented architecture table/diagram.
    assert not (tmp_path/"figures/followup_architecture.pdf").exists()


def test_actual_report_exports_three_source_linked_vector_and_600dpi_figures(tmp_path):
    folder = _neural_results(tmp_path)
    acceptance = followup_report.report(tmp_path)
    stems = [tmp_path/"figures"/name for name in
             ("davis_generalization", "davis_architecture_ablation", "davis_uncertainty")]
    assert set(tmp_path.glob("figures/*.pdf")) == {stem.with_suffix(".pdf") for stem in stems}
    assert len(acceptance["pending_figure_reviews"]) == 3
    assert not acceptance["manuscript_ready"]  # automated export QC is not visual review
    for stem in stems:
        meta = json.loads(stem.with_suffix(".sources.json").read_text())
        assert meta["dpi"] == 600
        assert meta["visual_review_status"] == "pending"
        qa = meta["export_qa"]
        assert qa["automatic_checks"] == "passed"
        assert qa["clipped_text"] == [] and qa["overlapping_text"] == []
        assert qa["text_count"] > 5 and qa["pdf_pages"] == 1
        assert all(font["embedded"] for font in qa["pdf_fonts"])
        # Current publication style uses 9-point axes and 7-point legends.
        assert qa["minimum_font_points"] >= 7.
        sizes = []
        for suffix in ["pdf", "svg", "png", "tiff"]:
            path = stem.with_suffix("." + suffix)
            assert path.is_file() and path.stat().st_size > 100
            assert sha256(path) == meta["artifacts"][suffix]
            if suffix in {"png", "tiff"}:
                with Image.open(path) as image:
                    assert all(abs(dpi - 600) < .1 for dpi in image.info["dpi"])
                    sizes.append(image.size)
        assert sizes[0] == sizes[1]
        assert "<text" in stem.with_suffix(".svg").read_text()
        assert meta["pdf_sha256"] == sha256(stem.with_suffix(".pdf"))
        for source in meta["sources"]:
            assert sha256(source["path"]) == source["sha256"]
    uncertainty = json.loads(stems[-1].with_suffix(".sources.json").read_text())
    linked = {str(Path(source["path"]).resolve()) for source in uncertainty["sources"]}
    assert str((folder/"E/ensemble_predictions.parquet").resolve()) in linked
    summary = json.loads((folder/"E/summary.json").read_text())
    assert isinstance(summary["uncertainty"]["risk_coverage"]["MSE"], list)
    assert pd.read_csv(tmp_path/"calibration_results.csv").state.eq("NOT EVALUATED").all()


def _classical_sources(root, monkeypatch):
    data = _source_frame()
    train = data.iloc[:2].copy()
    train.pair_id = ["train-a", "train-b"]
    train.partition, train.full_train = "train", True
    val = data.iloc[:2].copy()
    val.pair_id = ["val-a", "val-b"]
    val.partition, val.full_train = "val", False
    data = pd.concat([train, val, data], ignore_index=True)
    source = root/"data/davis"
    (source/"cold_drug").mkdir(parents=True)
    data.drop(columns=["partition", "full_train"]).to_parquet(source/"pairs.parquet", index=False)
    data[["pair_id", "partition", "full_train"]].to_parquet(source/"cold_drug/assignments.parquet", index=False)
    pd.DataFrame(columns=["pair_id", "reason"]).to_parquet(source/"cold_drug/exclusions.parquet", index=False)
    _json(source/"cold_drug/manifest.json", {"scale": "pKd", "runnable": True, "calibration_eligible": False})
    out = root/"classical/davis/cold_drug"
    out.mkdir(parents=True)
    errors = np.linspace(-.2, .3, len(data))
    rows = []
    for method, seeds in [("ridge", (None,)), ("random_forest", SEEDS)]:
        for seed in seeds:
            part = data[["pair_id", "partition", "label"]].copy()
            part["prediction"] = part.label.to_numpy() + errors + (0.05 if seed is None else [-.2, 0, .2][SEEDS.index(seed)])
            part["seed"], part["method"], part["label_scale"] = seed, method, "pKd"
            part["supervised_training_row"] = part.partition.eq("train")
            part["calibration_eligible"] = False
            part["validation_eligible_for_ensemble_weights"] = part.partition.eq("val")
            rows.append(part)
    predictions = pd.concat(rows, ignore_index=True)
    # Arbitrary input ordering must be resolved by exact IDs for scoring.
    predictions.iloc[::-1].to_parquet(out/"predictions.parquet", index=False)
    forest = predictions[predictions.method == "random_forest"]
    grouped = forest.groupby("pair_id", sort=False).prediction.agg(["mean", "std"]).reset_index()
    grouped.columns = ["pair_id", "prediction", "member_disagreement"]
    ensemble = data[["pair_id", "partition", "label"]].merge(grouped, on="pair_id", validate="one_to_one")
    ensemble["label_scale"] = "pKd"
    ensemble["supervised_training_row"] = ensemble.partition.eq("train")
    ensemble["calibration_eligible"] = False
    ensemble["validation_eligible_for_ensemble_weights"] = ensemble.partition.eq("val")
    ensemble.iloc[::-1].to_parquet(out/"random_forest_ensemble_predictions.parquet", index=False)
    from bindra.manuscript import followup_classical
    manifest = {"schema": followup_classical.RUN_SCHEMA, "feature_schema": followup_classical.FEATURE_SCHEMA,
        "label_scale": "pKd", "canonical_full_refit": False, "seeds": list(SEEDS),
        "supervision_sha256": followup_classical._digest_rows(data[["pair_id", "partition", "label"]].itertuples(index=False, name=None)),
        "final_train_pair_ids_sha256": followup_classical._digest_rows((pair,) for pair in data.loc[data.partition == "train", "pair_id"])}
    _json(out/"manifest.json", manifest)
    _classical_marker(out)
    calls = []
    from bindra.manuscript import report
    def paired(subset, prediction, *args, **kwargs):
        assert tuple(subset.pair_id) == tuple(data.loc[data.partition == "test", "pair_id"])
        calls.append(np.asarray(prediction).copy())
        return {"mse": {"low": 0., "high": .5}, "dependency_units": "synthetic_construct_and_series"}
    monkeypatch.setattr(report, "paired_intervals", paired)
    return SimpleNamespace(root=root, out=out, data=data, errors=errors, calls=calls)


def _classical_marker(out):
    names = ["predictions.parquet", "random_forest_ensemble_predictions.parquet", "manifest.json"]
    _json(out/"complete.json", {"state": "complete", "ridge_final_fits": 1, "random_forest_final_fits": 3,
        "label_scale": "pKd", "artifact_sha256": {name: sha256(out/name) for name in names}})


def test_classical_evaluation_uses_one_ridge_and_exact_three_seed_rf_arithmetic(tmp_path, monkeypatch):
    fixture = _classical_sources(tmp_path, monkeypatch)
    result = followup_study.evaluate_classical(tmp_path, "davis", "cold_drug")
    ridge, forest = result["summaries"]["ridge"], result["summaries"]["random_forest"]
    assert ridge["deterministic_fit"] and len(ridge["individual_models"]) == 1
    assert ridge["seed_SD"]["mse"] is None
    assert not forest["deterministic_fit"] and len(forest["individual_models"]) == 3
    assert forest["seed_SD"]["mse"] > 0
    test_error = fixture.errors[fixture.data.partition == "test"]
    assert forest["metrics"]["mse"] == pytest.approx(np.mean(test_error ** 2))
    assert ridge["metrics"]["mse"] == pytest.approx(np.mean((test_error + .05) ** 2))
    assert len(fixture.calls) == 2
    np.testing.assert_allclose(fixture.calls[1], fixture.data.loc[fixture.data.partition == "test", "label"] + test_error)
    table = pd.read_csv(fixture.out/"results.csv").set_index("arm")
    assert not bool(table.loc["ridge", "three_seed_prediction_ensemble"])
    assert bool(table.loc["random_forest", "three_seed_prediction_ensemble"])
    assert result["results_sha256"] == sha256(fixture.out/"results.csv")
    for name, digest in result["source_sha256"].items():
        assert sha256(fixture.out/name) == digest
    assert "calibration" not in result  # no unsupported calibration of these controls
    fixture.calls.clear()
    assert followup_study.evaluate_classical(tmp_path, "davis", "cold_drug") == result
    assert fixture.calls == []


@pytest.mark.parametrize("failure,match", [("mean", "arithmetic"), ("sd", "disagreement"),
    ("seed", "three declared seeds"), ("label", "labels changed"), ("scale", "scale mismatch"),
    ("trained_test", "supervised"), ("partition", "non-test")])
def test_classical_rejects_arithmetic_identity_and_training_provenance_errors(tmp_path, monkeypatch, failure, match):
    fixture = _classical_sources(tmp_path, monkeypatch)
    name = "random_forest_ensemble_predictions.parquet" if failure in {"mean", "sd"} else "predictions.parquet"
    frame = pd.read_parquet(fixture.out/name)
    if failure == "mean":
        frame.prediction += .5
    elif failure == "sd":
        frame.member_disagreement += .1
    elif failure == "seed":
        frame = frame[~((frame.method == "random_forest") & (frame.seed == SEEDS[-1]))]
    else:
        row = frame.index[(frame.partition == "test") & (frame.method == "ridge")][0]
        column, value = {"label": ("label", -1.), "scale": ("label_scale", "KIBA_score"),
                         "trained_test": ("supervised_training_row", True), "partition": ("partition", "train")}[failure]
        frame.loc[row, column] = value
    frame.to_parquet(fixture.out/name, index=False)
    # Authorize the edited synthetic input hashes: arithmetic/provenance checks
    # must detect the error independently of the ordinary corruption gate.
    _classical_marker(fixture.out)
    with pytest.raises(ValueError, match=match):
        followup_study.evaluate_classical(tmp_path, "davis", "cold_drug")
    assert not (fixture.out/"evaluation.json").exists()


def test_classical_authoritative_hashes_reject_changed_frozen_predictions(tmp_path, monkeypatch):
    fixture = _classical_sources(tmp_path, monkeypatch)
    prediction = fixture.out/"predictions.parquet"
    frame = pd.read_parquet(prediction)
    frame.prediction += .01
    frame.to_parquet(prediction, index=False)
    with pytest.raises(ValueError, match="frozen classical artifact changed"):
        followup_study.evaluate_classical(tmp_path, "davis", "cold_drug")


def test_classical_report_rejects_edited_result_table_and_preserves_diagnostic_rows(tmp_path, monkeypatch):
    fixture = _classical_sources(tmp_path, monkeypatch)
    followup_study.evaluate_classical(tmp_path, "davis", "cold_drug")
    _skip_render(monkeypatch)
    accepted = followup_report.report(tmp_path)
    assert "davis/cold_drug" not in accepted["pending_classical_comparisons"]
    assert not accepted["classical_integrity_failures"]
    rows = pd.read_csv(fixture.out/"results.csv")
    rows.loc[rows.arm == "random_forest", "mse"] = .000001
    rows.to_csv(fixture.out/"results.csv", index=False)
    rejected = followup_report.report(tmp_path)
    assert "davis/cold_drug" in rejected["pending_classical_comparisons"]
    assert rejected["classical_integrity_failures"] == ["davis/cold_drug: frozen results changed"]
    assert len(pd.read_csv(tmp_path/"classical_results.csv")) == 2
    assert not rejected["experiments_complete"] and not rejected["manuscript_ready"]
    with pytest.raises(ValueError, match="frozen classical results changed"):
        followup_study.evaluate_classical(tmp_path, "davis", "cold_drug")
