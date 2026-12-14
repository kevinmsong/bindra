# BINDRA manuscript study: Davis

DTA prediction is the primary outcome. **BINDRA** is the fixed three-model
C-matched pooled predictor selected by three-seed validation. Its official
5,010-pair Davis test MSE is **0.19662694**, with CI **0.90801904**.
**BINDRA-iBAM**, the retained no-FiLM F ensemble, supplies interaction-attention
studies and generator conditioning; its test MSE is **0.19586127**, with
CI **0.91252648**. Both use seeds 20261001–20261003 and arithmetic averaging
of pKd predictions. Test scores do not select the primary model.

The active [final-model study](FINAL_MODEL_STUDIES.md) is versioned under
`runs/manuscript/20261023/final-model-studies/`. The
[live dashboard](http://127.0.0.1:8770/) distinguishes structural cases,
new conditioning, all 18 generator fits, held-out sampling, docking and review.
The benchmark source remains `runs/manuscript/20261018/architecture-generalization/`.
No external DTA models are run. KIBA/BindingDB benchmark follow-up is cancelled.

Former case studies are superseded in the active narrative and preserved as
historical evidence. Their results cannot be relabeled as final-model results.
The previous study guide is [archived](archive/20261023-pre-replacement/MANUSCRIPT.md).
New maps, fishing rankings, generator conditioning/weights/samples, and docking
outcomes have been recomputed with the documented model roles. The completed
held-out evaluation does not establish a target-conditioning benefit for
strict-Kd measured-analog recovery.

Current [methods](manuscript/FINAL_MODEL_METHODS.md),
[results](manuscript/FINAL_MODEL_RESULTS_NOTES.md),
[claims and limitations](manuscript/EVIDENCE_AND_CLAIMS.md), and
[reproducibility instructions](manuscript/REPRODUCIBILITY.md) supersede the old
adapted-encoder narrative. The final root's `tables/TABLES.md` links exact CSV
values and source provenance; `research_package_review.json` records the
current research-package review separately from journal submission readiness.

Final methods/results must distinguish published scalar benchmarks from local
results, seed variation from dependency-aware intervals, and structural
agreement from model sensitivity. Attention, predictions and docking are
computational evidence; none establishes experimentally confirmed binding.
Raw maps, all draws and failures, chemical files, machine-readable tables and
600-dpi/vector figures accompany manuscript claims. The
[submission audit](SUBMISSION_READINESS.md) and exact-render visual reviews
remain required after computations finish.
