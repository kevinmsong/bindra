# BINDRA submission quality requirements

DTA prediction is the primary outcome. The manuscript must distinguish the
historical adapted-encoder ensemble from the controlled frozen-encoder models.
The active follow-up remains Davis warm-start, cold-drug and cold-protein only.
Deferred protocols and attribution expansions are not silently reinstated.

For the completed replacement study, run the CPU-only research-package checker:

```powershell
.venv\Scripts\python.exe scripts/check_final_package.py
```

The current review ledger is
`runs/manuscript/20261023/final-model-studies/research_package_review.json`.
`qa/final-package-check.json` records numeric/source checks; the adjacent
artifact inventory binds evidence to hashes. No GPU worker is required.
This research review is distinct from journal submission readiness.

The older `submission_readiness` module's default roots point to historical
studies; its October 21 output must not be used as the replacement-study status.
Its per-figure deep inspection and architecture checks are reused by the current
checker. Once a venue and complete submission manuscript are available, extend
the editorial checklist below with that evidence. No submission readiness pass
is inferred from completion of experiments or research-package checks.

Every publication figure requires PDF/SVG plus 600-dpi PNG/TIFF, matching export
hashes, current source hashes, embedded fonts, no clipping/overlap, and a visual
review of the exact PDF. The audit uses an 8-pt minimum at the exported physical
size; body labels should generally be 9-10 pt. Tiny annotations are correction
items, even if an older mechanical export check passed. Do not enlarge raster
metadata to simulate resolution. Check colors, units, sample sizes and final-size
legibility visually. Molecular/structural imagery may legitimately be raster
within a vector figure; labels and plots should remain editable.

Tables need machine-readable values, consistent precision, units, sample counts,
metric directions and protocol footnotes. Distinguish ensemble metrics, seed SD
and cluster-bootstrap intervals. Keep AP and trapezoidal PR-AUC separate. Censoring,
within-target ranking, historical test exposure and pretraining must be disclosed.
Published scalar metrics cannot support significance claims. Unverified or
incompatible literature protocols remain qualified or withheld, never pooled
into a SOTA ranking.

The final narrative must retain failed redocking, preparation failures, mixed
fishing results, zero strict-Kd analog recovery and conditioning-control results.
Attention correspondence, model sensitivity, molecular validity, docking
plausibility and experimentally established binding are separate evidence.

Editorial reviews live in `submission_reviews.json` beside the audit output.
Each required item listed in `submission_readiness.REVIEW_ITEMS` needs a reviewer,
date, explanatory notes and checksum-bound evidence, for example:

```json
{
  "statistical_methods": {
    "status": "passed",
    "reviewer": "Name or documented reviewing agent",
    "reviewed_at": "YYYY-MM-DDTHH:MM:SSZ",
    "notes": "Describe the checks actually performed and remaining limits.",
    "evidence": [{"path": "docs/manuscript/ENSEMBLE_METHODS_DRAFT.md", "sha256": "actual file checksum"}]
  }
}
```

Never generate pass records merely because files exist. Review final manuscript
and supplement consistency, data/code availability, licenses, archive plans,
author declarations and the selected journal's instructions. Venue-specific
requirements remain pending until a venue and final submission files are chosen.
Readiness gates improve submission quality; they cannot guarantee acceptance.
