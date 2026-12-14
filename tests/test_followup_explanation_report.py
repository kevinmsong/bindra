"""Synthetic, completion-selected attribution reporting; no model/GPU loads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bindra.manuscript.artifacts import sha256
from bindra.manuscript.followup_explanation_report import report, _completeness_figure, _sensitivity_figures

SEEDS = (20261001, 20261002, 20261003)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root, *, cases=("A", "B"), member_seeds=SEEDS, complete=True):
    output = root / "explanations"
    write(output / "manifest.json", {"members": [{"seed": seed} for seed in SEEDS],
        "policy": {"random_controls": 2, "completeness_absolute_pKd": .01,
                   "completeness_relative": .05}})
    results = []
    for case in cases:
        for index, seed in enumerate(member_seeds):
            directory = output / case / f"member-{seed}"
            attempt = directory / "attempt-selected"
            attempt.mkdir(parents=True)
            sign = (1., -1., 0.)[index] if case == "A" else 2.
            converged = not (case == "A" and index == 1)
            rows = []
            for attribution, multiplier in (("integrated_gradients", 1.), ("gradient_x_input", 2.)):
                for fraction in (.1, .2):
                    for control, scales in (("top", (1.,)), ("random", (.25, .75)), ("low", (.1,))):
                        for repeat, scale in enumerate(scales):
                            delta = sign * scale * multiplier
                            rows.append({"example_index": 0, "attribution_method": attribution,
                                "branch": "protein", "unit_mode": "token", "fraction": fraction,
                                "method": control, "repeat": repeat, "signed_change": delta,
                                "absolute_change": abs(delta), "label_scale": "pKd",
                                "eligible_units": 100, "selected_units": int(fraction * 100)})
            pd.DataFrame(rows).to_parquet(attempt / "feature_perturbations.parquet", index=False)
            record = {"identity": {"case": case, "seed": seed}, "pdb_id": case, "component": "LIG",
                "IG_numerically_converged": converged, "n_perturbation_rows": len(rows),
                "IG_attempts": [{"steps": 32 if converged else 128,
                    "absolute_completeness_error_pKd": .001 if converged else .02,
                    "relative_completeness_error": .01 if converged else .1, "passed": converged}]}
            write(attempt / "report.json", record)
            # Archive must never be discovered or influence current statistics.
            write(directory / "attempt-archived/report.json", {"unselected_huge_effect": 99999})
            marker = {"report": str((attempt / "report.json").relative_to(directory)),
                      "artifacts": {str(p.relative_to(directory)): sha256(p) for p in attempt.iterdir()}}
            write(directory / "complete.json", marker)
            results.append(record)
    write(output / "summary.json", {"complete": complete, "expected_member_cases": len(cases) * 3,
                                    "results": results, "failures": []})
    return output


def test_missing_summary_exports_only_explicit_status(tmp_path):
    status = report(tmp_path)
    assert status["state"] == "NOT EVALUATED"
    assert status["tables"] == status["figures"] == []
    assert not list(tmp_path.rglob("*.csv"))
    assert not list(tmp_path.rglob("*.pdf"))


def test_empty_summary_cannot_claim_completion_or_invent_results(tmp_path):
    write(tmp_path / "explanations/summary.json", {"complete": True, "expected_member_cases": 0,
                                                   "results": [], "failures": []})
    result = report(tmp_path, render=False)
    assert result["state"] == "partial" and not result["complete"]
    assert result["tables"] == result["figures"] == []


def test_member_then_complex_aggregation_keeps_signed_and_absolute_distinct(tmp_path):
    fixture(tmp_path)
    result = report(tmp_path, render=False)
    assert result["complete"]
    assert result["completed_member_cases"] == 6
    assert result["n_complete_complexes"] == 2
    assert result["IG_member_QC_failures"] == 1
    assert result["n_complexes_with_IG_QC_failure"] == 1
    assert not any("archived" in source["path"] for source in result["sources"])
    complexes = pd.read_csv(tmp_path / "explanations/report/complex_perturbation_means.csv")
    top = complexes[(complexes.case == "A") & (complexes.method == "top")
                    & (complexes.attribution_method == "integrated_gradients")].iloc[0]
    assert top.signed_change_pKd == 0
    assert np.isclose(top.absolute_change_pKd, 2 / 3)
    random = complexes[(complexes.case == "A") & (complexes.method == "random")
                       & (complexes.attribution_method == "integrated_gradients")].iloc[0]
    assert random.n_control_draws == 6  # two repetitions per independent member.
    assert np.isclose(random.absolute_change_pKd, 1 / 3)
    panel = pd.read_csv(tmp_path / "explanations/report/panel_perturbation_distributions.csv")
    assert set(panel.n_complexes) == {2}
    assert set(panel.n_members_per_complex) == {3}
    assert set(panel.n_complexes_with_IG_QC_failure) == {1}
    assert set(panel.outcome) == {"signed_change_pKd", "absolute_change_pKd"}


def test_partial_members_are_exported_but_not_pooled_as_independent_complexes(tmp_path):
    fixture(tmp_path, cases=("A",), member_seeds=SEEDS[:2], complete=False)
    result = report(tmp_path, render=False)
    assert result["state"] == "partial"
    assert result["completed_member_cases"] == 2
    assert result["n_complete_complexes"] == 0
    assert result["figures"] == []
    assert any("three-member" in issue["reason"] for issue in result["issues"])


def test_completion_checksum_tampering_remains_an_explicit_partial_failure(tmp_path):
    output = fixture(tmp_path)
    path = output / "A/member-20261001/attempt-selected/report.json"
    altered = json.loads(path.read_text())
    altered["IG_attempts"][0]["absolute_completeness_error_pKd"] = 0
    write(path, altered)
    result = report(tmp_path, render=False)
    assert result["state"] == "partial"
    assert result["completed_member_cases"] == 5
    assert result["n_complete_complexes"] == 1
    assert any("checksum" in issue["reason"] for issue in result["issues"])


def test_completion_cannot_escape_case_directory(tmp_path):
    output = fixture(tmp_path, cases=("A",))
    path = output / "A/member-20261001/complete.json"
    marker = json.loads(path.read_text())
    marker["report"] = "../../outside.json"
    write(path, marker)
    result = report(tmp_path, render=False)
    assert any("leaves its case" in issue["reason"] for issue in result["issues"])


def test_completeness_figure_exports_geometry_and_600dpi_source_links(tmp_path):
    data = pd.DataFrame({"case": ["A", "B", "C"],
        "mean_absolute_completeness_error_pKd": [.001, .02, .0002],
        "mean_relative_completeness_error": [.01, .1, .003],
        "all_members_converged": [True, False, True]})
    source = tmp_path / "numeric_QC.csv"
    data.to_csv(source, index=False)
    stem = tmp_path / "IG_QC"
    _completeness_figure(data, stem, [source])
    metadata = json.loads(stem.with_suffix(".sources.json").read_text())
    assert metadata["export_qa"]["automatic_checks"] == "passed"
    assert metadata["export_qa"]["overlapping_text"] == []
    assert metadata["dpi"] == 600
    assert metadata["sources"][0]["sha256"] == sha256(source)
    assert metadata["visual_review_status"] == "pending"
    for ext in ("pdf", "svg", "png", "tiff"):
        assert stem.with_suffix("." + ext).exists()


def test_all_five_feature_branches_fit_sensitive_figure_without_overlaps(tmp_path):
    rows = []
    for branch in ("protein", "ligand", "fingerprint", "descriptors", "physical_mean"):
        for fraction in (.01, .05, .10, .20):
            for method, multiplier in (("top", 1.), ("random", .5), ("low", .1)):
                rows.append({"branch": branch, "unit_mode": "token" if branch in ("protein", "ligand") else "scalar",
                    "attribution_method": "integrated_gradients", "fraction": fraction, "method": method,
                    "outcome": "absolute_change_pKd", "median": fraction * multiplier,
                    "q25": fraction * multiplier * .8, "q75": fraction * multiplier * 1.2,
                    "n_complexes": 30, "n_complexes_with_IG_QC_failure": 2})
    frame = pd.DataFrame(rows)
    source = tmp_path / "synthetic_branch_distributions.csv"
    frame.to_csv(source, index=False)
    figures = _sensitivity_figures(frame, tmp_path, [source])
    assert len(figures) == 1
    metadata = json.loads(Path(figures[0]).with_suffix(".sources.json").read_text())
    assert metadata["export_qa"]["overlapping_text"] == []
    assert metadata["export_qa"]["automatic_checks"] == "passed"
    assert "not a confidence interval" in metadata["caption"]
