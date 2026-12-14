"""Render BINDRA vs. the curated Davis literature registry (600 dpi, colorblind-safe).

Inputs
  data/benchmarks/literature/davis_kiba_literature.json  (19 primary-source models)
  BINDRA / BINDRA-iBAM Davis warm-test metrics from docs/FINAL_MODEL_STUDIES.md

Outputs (docs/figures/literature/)
  davis_literature_comparison.png  600 dpi raster for slides
  davis_literature_comparison.pdf  vector
  davis_literature_comparison.svg  vector

Encoding
  * Literature models: gray context marks. Filled circle = registry marks the row as
    on the DeepDTA setting-1 folds; open circle = the registry flags the row
    (protocol not directly comparable, unverified, or partially flagged).
  * BINDRA: Okabe-Ito vermillion diamond; BINDRA-iBAM: Okabe-Ito blue square.
    Identity is carried by marker shape and direct labels, never color alone.
  * Rows sorted by Davis MSE (best at top). CI is shown in a second panel on its own
    axis (no dual axes). A metric a paper did not report is labelled "n.r.".

Usage: python scripts/render_literature_comparison.py [--width 12.0] [--height 6.6]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/benchmarks/literature/davis_kiba_literature.json"
OUT = ROOT / "docs/figures/literature"

# Source: docs/FINAL_MODEL_STUDIES.md (official 5,010-pair Davis warm test,
# equal-weight 3-seed prediction ensembles, seeds 20261001-20261003).
BINDRA = [
    dict(name="BINDRA", mse=0.19663, ci=0.90802, color="#D55E00", marker="D"),
    dict(name="BINDRA-iBAM", mse=0.19586, ci=0.91253, color="#0072B2", marker="s"),
]

# Rows whose registry split_note is flagged (not directly comparable / unverified /
# partially flagged). Derived from the registry text, checked below.
FLAG_WORDS = ("FLAGGED",)

INK = "#1A1A1A"
MUTED = "#5A5A5A"
LIT_GRAY = "#8C8C8C"
GRID = "#E3E3E3"


def load_literature() -> list[dict]:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    rows = []
    for m in reg["models"]:
        if m.get("davis_mse") is None:
            continue
        note = m.get("split_note", "")
        rows.append(
            dict(
                name=m["name"],
                year=m["year"],
                mse=m["davis_mse"],
                ci=m.get("davis_ci"),
                flagged=any(w in note for w in FLAG_WORDS) or not m.get("used_standard_splits", True),
                bindra=False,
            )
        )
    assert len(rows) == 19, f"expected 19 literature models with Davis MSE, got {len(rows)}"
    return rows


def render(width: float, height: float, footnote: bool = True, suffix: str = "") -> None:
    lit = load_literature()
    rows = lit + [dict(name=b["name"], year=2026, mse=b["mse"], ci=b["ci"], flagged=False,
                       bindra=True, **{k: b[k] for k in ("color", "marker")}) for b in BINDRA]
    rows.sort(key=lambda r: r["mse"])
    n = len(rows)
    y = {id(r): n - 1 - i for i, r in enumerate(rows)}  # best (lowest MSE) at top

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(width, height),
                                   gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.06 if width >= 11 else 0.1))

    best_lit_mse = min(r["mse"] for r in lit if not r["flagged"])
    best_lit_ci = max(r["ci"] for r in lit if r["ci"] is not None and not r["flagged"])

    for ax, key in ((ax1, "mse"), (ax2, "ci")):
        for r in rows:
            yy = y[id(r)]
            v = r[key]
            if r["bindra"]:
                ax.axhspan(yy - 0.45, yy + 0.45, color="#F2F2F2", zorder=0, lw=0)
            if v is None:
                ax.text(0.5, yy, "n.r.", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", fontsize=9.5, color=MUTED, style="italic")
                continue
            if r["bindra"]:
                ax.plot(v, yy, marker=r["marker"], ms=10, mfc=r["color"], mec="white",
                        mew=1.2, zorder=4, ls="none")
            else:
                ax.plot(v, yy, marker="o", ms=7.5, ls="none", zorder=3,
                        mfc="white" if r["flagged"] else LIT_GRAY,
                        mec=LIT_GRAY, mew=1.6)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

    # reference lines: best on-protocol literature value
    ax1.axvline(best_lit_mse, color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax1.text(best_lit_mse + 0.003, n - 0.35, f"best on-protocol\nliterature {best_lit_mse:.3f}",
             ha="right", va="bottom", fontsize=9, color=MUTED, linespacing=1.0,
             transform=ax1.transData)
    ax2.axvline(best_lit_ci, color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax2.text(best_lit_ci - 0.0007, n - 0.35, f"best on-protocol\nliterature {best_lit_ci:.3f}",
             ha="right", va="bottom", fontsize=9, color=MUTED, linespacing=1.0)

    # direct value labels for BINDRA rows only
    for r in rows:
        if r["bindra"]:
            ax1.text(r["mse"] - (0.005 if width >= 11 else 0.0065), y[id(r)], f"{r['mse']:.4f}", va="center", ha="left",
                     fontsize=10, color=INK, fontweight="bold")
            ax2.text(r["ci"] - (0.0018 if width >= 11 else 0.0022), y[id(r)], f"{r['ci']:.4f}", va="center",
                     ha="right", fontsize=10, color=INK, fontweight="bold")

    ax1.set_yticks(range(n))
    labels = [""] * n
    for r in rows:
        labels[y[id(r)]] = r["name"] if r["bindra"] else f"{r['name']} ({r['year']})"
    ax1.set_yticklabels(labels)
    for t, r in zip(ax1.get_yticklabels(), sorted(rows, key=lambda r: y[id(r)])):
        if r["bindra"]:
            t.set_fontweight("bold")
    ax1.set_ylim(-0.7, n + 0.9)

    ax1.set_xlim(0.40, 0.165 if width >= 11 else 0.15)  # inverted so "better" points right in both panels
    ax1.set_xlabel("Davis test MSE (pKd²), lower is better  →" if width >= 11
                   else "Davis test MSE (pKd²), lower →", fontsize=11)
    ax1.set_xticks([0.40, 0.35, 0.30, 0.25, 0.20])
    ax2.set_xticks([0.87, 0.88, 0.89, 0.90, 0.91, 0.92])
    ax2.set_xlim(0.865, 0.92)
    ax2.set_xlabel("Concordance index, higher is better  →" if width >= 11
                   else "Concordance index (CI), higher →", fontsize=11)

    handles = [
        Line2D([], [], marker="D", ms=9, ls="none", mfc=BINDRA[0]["color"], mec="white",
               label="BINDRA (pooled)"),
        Line2D([], [], marker="s", ms=9, ls="none", mfc=BINDRA[1]["color"], mec="white",
               label="BINDRA-iBAM (attention)"),
        Line2D([], [], marker="o", ms=7.5, ls="none", mfc=LIT_GRAY, mec=LIT_GRAY,
               label="Published, DeepDTA folds"),
        Line2D([], [], marker="o", ms=7.5, ls="none", mfc="white", mec=LIT_GRAY, mew=1.6,
               label="Published, protocol flagged"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4 if width >= 11 else 2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.56 if width >= 11 else 0.6, 1.0), handletextpad=0.3, columnspacing=1.4)
    if footnote:
        fig.text(0.01, 0.005,
                 "Davis warm test (5,010 pairs). Literature: author-reported values from a 19-model "
                 "primary-source registry; n.r. = not reported.\nBINDRA: 3-seed prediction ensembles; "
                 "retrospective (test set inspected during development).",
                     fontsize=8.2, color=MUTED, ha="left", va="bottom")
    wide = width >= 11
    fig.subplots_adjust(left=0.20 if wide else 0.29, right=0.985 if wide else 0.965, top=0.92 if wide else 0.895,
                        bottom=(0.155 if wide else 0.12) if footnote else 0.10)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"davis_literature_comparison{suffix}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf/.svg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=float, default=12.0)
    p.add_argument("--height", type=float, default=6.6)
    p.add_argument("--slide", action="store_true",
                   help="also write an 8.8 x 5.9 in slide variant without footnote (_slide)")
    a = p.parse_args()
    render(a.width, a.height)
    if a.slide:
        render(8.8, 5.9, footnote=False, suffix="_slide")
