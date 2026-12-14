"""Source-linked numerical explanation QC and feature-intervention figures.

Only summary-listed cases and completion-selected attempts contribute. Ten
random controls are averaged within a member; three members are then averaged
within a complex. Complexes, rather than individual members or random draws,
are the units of the descriptive panel distributions. Numerical QC failures
remain in the exports and are never converted into physical binding claims.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from bindra.manuscript.artifacts import sha256, write_json

SEEDS = (20261001, 20261002, 20261003)
GROUP = ["attribution_method", "branch", "unit_mode", "fraction", "method"]
PERTURBATION_COLUMNS = {"attribution_method", "branch", "unit_mode", "fraction", "method",
    "repeat", "signed_change", "absolute_change", "label_scale", "selected_units", "eligible_units"}
CAPTION = ("Feature baseline masking can be outside the training distribution and is not a chemical edit "
           "or physical residue deletion. Random repetitions are averaged within a member, then all three "
           "members within a complex. Panel lines show complex medians; shading is the descriptive "
           "interquartile range, not a confidence interval. Signed and absolute prediction changes remain "
           "separate. Numerical IG QC failures are retained and counted. These findings do not establish "
           "a causal binding mechanism or experimental binding.")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("completion artifact path leaves its case directory")
    return path


def _verify(case_directory, marker, relative):
    path = _inside(case_directory, relative)
    expected = marker.get("artifacts", {}).get(str(relative))
    if expected is None or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"completion artifact missing or checksum changed: {relative}")
    return path


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite explanation statistic")
    return value


def _selected(root, summary, seeds):
    """Read exactly completion-selected report/parquet pairs, excluding archives."""
    records, perturbations, sources, issues = [], [], [], []
    seen = set()
    for declared in summary.get("results", []):
        identity = declared.get("identity", {})
        case, seed = identity.get("case"), identity.get("seed")
        try:
            if not isinstance(case, str) or Path(case).name != case or case in (".", ".."):
                raise ValueError("invalid declared complex identifier")
            seed = int(seed)
            if seed not in seeds:
                raise ValueError("summary member is outside the frozen three-member ensemble")
            if (case, seed) in seen:
                raise ValueError("duplicate summary member/complex")
            seen.add((case, seed))
            directory = root / case / f"member-{seed}"
            marker_path = directory / "complete.json"
            marker = _read(marker_path)
            report_path = _verify(directory, marker, marker["report"])
            report = _read(report_path)
            if (report.get("identity", {}).get("case"), report.get("identity", {}).get("seed")) != (case, seed):
                raise ValueError("selected report member/complex identity mismatch")
            attempts = report["IG_attempts"]
            final = attempts[-1]
            row = {"case": case, "seed": seed, "pdb_id": report.get("pdb_id"),
                "component": report.get("component"), "selected_steps": int(final["steps"]),
                "absolute_completeness_error_pKd": _finite(final["absolute_completeness_error_pKd"]),
                "relative_completeness_error": _finite(final["relative_completeness_error"]),
                "IG_numerically_converged": bool(report["IG_numerically_converged"]),
                "report_path": str(report_path)}
            if row["IG_numerically_converged"] != bool(final["passed"]):
                raise ValueError("selected IG convergence flags disagree")
            perturbation_path = report_path.parent / "feature_perturbations.parquet"
            relative = str(perturbation_path.relative_to(directory.resolve()))
            perturbation_path = _verify(directory, marker, relative)
            frame = pd.read_parquet(perturbation_path)
            if not PERTURBATION_COLUMNS.issubset(frame):
                raise ValueError("feature-perturbation columns missing")
            if set(frame.label_scale) - {"pKd"}:
                raise ValueError("frozen Davis explanations require raw pKd prediction changes")
            if "example_index" in frame and frame.example_index.nunique() > 1:
                raise ValueError("one complex/member report must contain one example")
            if "n_perturbation_rows" in report and len(frame) != report["n_perturbation_rows"]:
                raise ValueError("selected feature-perturbation row count changed")
            frame = frame.assign(case=case, seed=seed,
                IG_numerically_converged=row["IG_numerically_converged"])
            records.append(row)
            perturbations.append(frame)
            sources.extend([marker_path, report_path, perturbation_path])
            if frame.empty:
                issues.append({"case": case, "seed": seed, "reason": "no executed feature-perturbation rows"})
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            issues.append({"case": case, "seed": seed, "reason": str(error)})
    return pd.DataFrame(records), pd.concat(perturbations, ignore_index=True) if perturbations else pd.DataFrame(), sources, issues


def _complex_completeness(members, seeds):
    rows = []
    for case, group in members.groupby("case", sort=True):
        complete = set(group.seed) == set(seeds) and len(group) == len(seeds)
        rows.append({"case": case, "members": len(group), "complete_three_members": complete,
            "mean_absolute_completeness_error_pKd": float(group.absolute_completeness_error_pKd.mean()),
            "mean_relative_completeness_error": float(group.relative_completeness_error.mean()),
            "mean_selected_steps": float(group.selected_steps.mean()),
            "member_QC_failures": int((~group.IG_numerically_converged).sum()),
            "all_members_converged": bool(group.IG_numerically_converged.all())})
    return pd.DataFrame(rows)


def aggregate_perturbations(frame, seeds=SEEDS, random_controls=10):
    """Return member means, complete-complex means, and descriptive panel stats."""
    members, issues = [], []
    grouping = ["case", "seed", *GROUP]
    for key, part in frame.groupby(grouping, sort=True, dropna=False):
        case, seed, attribution, branch, mode, fraction, method = key
        expected = random_controls if method == "random" else 1
        try:
            if attribution not in {"integrated_gradients", "gradient_x_input"}:
                raise ValueError("unknown attribution method")
            if mode not in {"token", "scalar"}:
                raise ValueError("unknown feature-masking unit")
            if method not in {"top", "random", "low"}:
                raise ValueError("unknown feature-mask control")
            if len(part) != expected or part.repeat.nunique() != expected:
                raise ValueError(f"expected {expected} distinct control repetitions")
            if not 0 < fraction <= 1:
                raise ValueError("mask fraction outside (0,1]")
            if part.selected_units.nunique() != 1 or part.eligible_units.nunique() != 1:
                raise ValueError("random controls do not use an identical masking budget")
            eligible, selected = int(part.eligible_units.iloc[0]), int(part.selected_units.iloc[0])
            if not 0 < selected <= eligible:
                raise ValueError("nonpositive or oversized feature-masking budget")
            signed = part.signed_change.to_numpy(float)
            absolute = part.absolute_change.to_numpy(float)
            if not np.isfinite(signed).all() or not np.isfinite(absolute).all():
                raise ValueError("nonfinite feature-perturbation response")
            if not np.allclose(absolute, np.abs(signed), rtol=1e-6, atol=1e-7):
                raise ValueError("absolute_change differs from absolute signed change")
            members.append({**dict(zip(grouping, key)), "n_control_draws": len(part),
                "signed_change_pKd": float(signed.mean()),
                "absolute_change_pKd": float(absolute.mean()),
                "selected_units": selected, "eligible_units": eligible,
                "actual_mask_fraction": selected / eligible,
                "IG_numerically_converged": bool(part.IG_numerically_converged.all())})
        except ValueError as error:
            issues.append({"case": case, "seed": int(seed), "branch": branch,
                           "attribution_method": attribution, "reason": str(error)})
    member_frame = pd.DataFrame(members)
    if member_frame.empty:
        return member_frame, pd.DataFrame(), pd.DataFrame(), issues
    # Reject unequal top/random/low budgets before reducing across members.
    remove = set()
    for key, part in member_frame.groupby(["case", "seed", *GROUP[:-1]], sort=True):
        if (set(part.method) != {"top", "random", "low"} or len(part) != 3
                or part.selected_units.nunique() != 1 or part.eligible_units.nunique() != 1):
            remove.update(part.index)
            issues.append({"case": key[0], "seed": int(key[1]), "branch": key[3],
                           "attribution_method": key[2], "reason": "incomplete or unmatched top/random/low controls"})
    member_frame = member_frame.drop(index=list(remove)).reset_index(drop=True)
    complex_rows = []
    for key, part in member_frame.groupby(["case", *GROUP], sort=True):
        if set(part.seed) != set(seeds) or len(part) != len(seeds):
            issues.append({"case": key[0], "branch": key[2], "attribution_method": key[1],
                           "reason": "three-member complex average unavailable"})
            continue
        complex_rows.append({**dict(zip(["case", *GROUP], key)), "n_members": len(part),
            "n_control_draws": int(part.n_control_draws.sum()),
            "signed_change_pKd": float(part.signed_change_pKd.mean()),
            "absolute_change_pKd": float(part.absolute_change_pKd.mean()),
            "mean_actual_mask_fraction": float(part.actual_mask_fraction.mean()),
            "all_members_IG_converged": bool(part.IG_numerically_converged.all())})
    complexes = pd.DataFrame(complex_rows, columns=["case", *GROUP, "n_members", "n_control_draws",
        "signed_change_pKd", "absolute_change_pKd", "mean_actual_mask_fraction", "all_members_IG_converged"])
    panel_rows = []
    if not complexes.empty:
        for key, part in complexes.groupby(GROUP, sort=True):
            for outcome in ("signed_change_pKd", "absolute_change_pKd"):
                values = part[outcome].to_numpy(float)
                panel_rows.append({**dict(zip(GROUP, key)), "outcome": outcome,
                    "n_complexes": part.case.nunique(), "n_members_per_complex": len(seeds),
                    "n_complexes_with_IG_QC_failure": int((~part.all_members_IG_converged).sum()),
                    "mean": float(values.mean()), "median": float(np.median(values)),
                    "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75))})
    return member_frame, complexes, pd.DataFrame(panel_rows, columns=[*GROUP, "outcome", "n_complexes",
        "n_members_per_complex", "n_complexes_with_IG_QC_failure", "mean", "median", "q25", "q75"]), issues


def _completeness_figure(complexes, stem, sources, *, absolute_tolerance=.01, relative_tolerance=.05):
    from bindra.manuscript.figures import style, save, plt, COLORS
    from matplotlib.lines import Line2D
    style()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), layout="constrained")
    x = np.arange(1, len(complexes) + 1)
    failed = ~complexes.all_members_converged.to_numpy(bool)
    colors = np.where(failed, COLORS[1], COLORS[0])
    for ax, column, tolerance, title, ylabel in zip(axes,
        ("mean_absolute_completeness_error_pKd", "mean_relative_completeness_error"),
        (absolute_tolerance, relative_tolerance), ("A  Absolute residual", "B  Relative residual"),
        ("Mean |IG residual| (pKd)", "Mean relative IG residual")):
        ax.scatter(x, complexes[column], c=colors, s=23, linewidths=.4, edgecolors="white", zorder=3)
        ax.axhline(tolerance, color="#777777", linestyle="--", linewidth=.8)
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_ylim(bottom=0)
        ax.set(title=title, xlabel="Complex index", ylabel=ylabel, xlim=(.5, len(x) + .5))
        ax.set_xticks(sorted(set([1, max(1, len(x) // 2), len(x)])))
    fig.suptitle(f"IG numerical QC | {len(complexes)} complexes, three members each", fontsize=10)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color=COLORS[0], label="All members pass"),
                         Line2D([], [], marker="o", linestyle="", color=COLORS[1], label="At least one member fails"),
                         Line2D([], [], linestyle="--", color="#777777", label="Per-member tolerance")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    save(fig, stem, sources, "Member-average absolute and relative integrated-gradient completeness residuals. "
         "Per-member QC passes when either the absolute or relative tolerance is met; plotted complex means "
         "do not replace that rule. QC failures remain visible. Zero adapted-feature baseline is not a physical "
         "unbound state. " + CAPTION)


def _sensitivity_figures(panel, out, sources):
    from bindra.manuscript.figures import style, save, plt, COLORS
    from matplotlib.lines import Line2D
    figures = []
    names = {"protein": "Protein residues", "ligand": "Ligand tokens", "fingerprint": "Fingerprint readout",
             "descriptor": "Descriptor readout", "descriptors": "Descriptor readout", "physical_mean": "Physical-mean readout"}
    for (method, outcome), data in panel.groupby(["attribution_method", "outcome"], sort=True):
        branches = sorted(set(zip(data.branch, data.unit_mode)))
        columns = min(3, len(branches)); rows = math.ceil(len(branches) / columns)
        style()
        plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9})
        fig, axes = plt.subplots(rows, columns, figsize=(7.1, 2.65 * rows + .45),
                                  layout="constrained", squeeze=False)
        for ax, (branch, mode) in zip(axes.flat, branches):
            part = data[(data.branch == branch) & (data.unit_mode == mode)]
            for index, control in enumerate(("top", "random", "low")):
                line = part[part.method == control].sort_values("fraction")
                x = 100 * line.fraction.to_numpy(float)
                ax.plot(x, line["median"], color=COLORS[index], marker="o", markersize=3, linewidth=1.2)
                ax.fill_between(x, line.q25.to_numpy(float), line.q75.to_numpy(float),
                                color=COLORS[index], alpha=.12, linewidth=0)
            count_min, count_max = int(part.n_complexes.min()), int(part.n_complexes.max())
            count = str(count_min) if count_min == count_max else f"{count_min}–{count_max}"
            qc = int(part.n_complexes_with_IG_QC_failure.max())
            ax.set(title=f"{names.get(branch, branch)}\nn={count}; QC fail={qc}",
                   xlabel=f"Masked {mode} budget (%)", ylabel="Change in pKd" if outcome == "signed_change_pKd" else "|Change in pKd|")
            ax.set_xticks(sorted(set(100 * part.fraction)))
            if outcome == "signed_change_pKd":
                ax.axhline(0, color="#999999", linewidth=.6)
            else:
                ax.set_ylim(bottom=0)
        for unused in list(axes.flat)[len(branches):]:
            unused.set_axis_off()
        label = "Integrated gradients" if method == "integrated_gradients" else "Gradient × input" if method == "gradient_x_input" else method
        fig.suptitle(f"{label} | {'signed' if outcome == 'signed_change_pKd' else 'absolute'} feature-masking sensitivity", fontsize=10)
        fig.legend(handles=[Line2D([], [], color=COLORS[i], marker="o", label=control.title())
                            for i, control in enumerate(("top", "random", "low"))],
                   loc="outside lower center", ncol=3, fontsize=8, frameon=False)
        stem = out / f"explanations_{method}_{outcome}"
        save(fig, stem, sources, CAPTION)
        figures.append(str(stem.with_suffix(".pdf")))
    return figures


def report(root, *, render=True):
    """Export only executed explanation observations; partials stay explicit."""
    root = Path(root)
    source = root / "explanations/summary.json"
    out = root / "explanations/report"
    out.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        result = {"state": "NOT EVALUATED", "complete": False, "reason": "explanation summary absent",
                  "figures": [], "tables": [], "n_complete_complexes": 0}
        write_json(out / "status.json", result)
        return result
    summary = _read(source)
    manifest_path = root / "explanations/manifest.json"
    manifest = _read(manifest_path) if manifest_path.exists() else {}
    seeds = tuple(int(member["seed"]) for member in manifest.get("members", [])) or SEEDS
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("explanation panel requires exactly three independent member identities")
    policy = manifest.get("policy", {})
    member_qc, perturbations, sources, issues = _selected(root / "explanations", summary, seeds)
    sources = [source, *([manifest_path] if manifest_path.exists() else []), *sources]
    sources = list(dict.fromkeys(Path(p) for p in sources))
    tables, figures = [], []
    expected = int(summary.get("expected_member_cases", 90))
    for failure in summary.get("failures", []):
        issues.append({**failure, "reason": failure.get("error", "case execution failed")})
    def table(name, frame):
        path = out / (name + ".csv")
        frame.to_csv(path, index=False)
        tables.append(str(path))
        return path
    complete_qc = pd.DataFrame()
    if not member_qc.empty:
        table("member_completeness", member_qc)
        complex_qc = _complex_completeness(member_qc, seeds)
        completeness_csv = table("complex_completeness", complex_qc)
        complete_qc = complex_qc[complex_qc.complete_three_members].copy()
        complete_qc.insert(0, "complex_index", np.arange(1, len(complete_qc) + 1))
        if render and not complete_qc.empty:
            stem = root / "figures/explanations_IG_numerical_QC"
            _completeness_figure(complete_qc, stem, [*sources, completeness_csv],
                absolute_tolerance=policy.get("completeness_absolute_pKd", .01),
                relative_tolerance=policy.get("completeness_relative", .05))
            figures.append(str(stem.with_suffix(".pdf")))
    panel = pd.DataFrame()
    if not perturbations.empty:
        table("selected_perturbations", perturbations)
        member_effects, complex_effects, panel, controls_issues = aggregate_perturbations(
            perturbations, seeds, int(policy.get("random_controls", 10)))
        issues.extend(controls_issues)
        table("member_perturbation_means", member_effects)
        table("complex_perturbation_means", complex_effects)
        panel_csv = table("panel_perturbation_distributions", panel)
        if render and not panel.empty:
            figures.extend(_sensitivity_figures(panel, root / "figures", [*sources, panel_csv]))
    if issues:
        table("exclusions_and_QC_issues", pd.DataFrame(issues))
    done = bool(summary.get("complete") and expected > 0 and len(member_qc) == expected
                and len(complete_qc) * len(seeds) == expected and not panel.empty and not issues)
    result = {"state": "complete" if done else "partial",
        "complete": done,
        "completed_member_cases": len(member_qc), "expected_member_cases": expected,
        "n_complete_complexes": len(complete_qc),
        "IG_member_QC_failures": int((~member_qc.IG_numerically_converged).sum()) if not member_qc.empty else 0,
        "n_complexes_with_IG_QC_failure": int((~complete_qc.all_members_converged).sum()) if not complete_qc.empty else 0,
        "perturbation_panel_rows": len(panel), "issues": issues,
        "aggregation": "random repetitions within member; exactly three members within complex; descriptive complex distributions",
        "interpretation": CAPTION, "tables": tables, "figures": figures,
        "sources": [{"path": str(path), "sha256": sha256(path)} for path in sources]}
    write_json(out / "status.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.root, render=not args.no_render), indent=2))
