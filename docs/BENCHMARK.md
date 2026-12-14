# Davis benchmark: active study

The active benchmark is **Davis only**, using the official DeepDTA setting-1
partition: **25,046 training-pool pairs and 5,010 fixed test pairs**. Labels are
published pKd values. MSE is primary; concordance index and other declared
metrics accompany it.

Original configurations 1, 2, 3 and 4 completed five validation folds each.
Configurations 5 and 6 are discontinued and excluded from selection; retain and
disclose their additional completed/partial trials. Four configurations received
full evaluation; six were attempted. Select the
winner by mean validation MSE, refit with the single prespecified baseline seed
20261001 and report its official-test result without seed SD. Skip the other four
initial refits as requested before test release. Next perform validation-only screening of candidates 000-019 from the frozen 36-candidate list and confirm the best eight across five folds, retaining the
original winner as a control. The optimized selection receives a separate
five-seed full-pool refit/test evaluation.

Neither benchmark test phase selects configurations, architectures, checkpoints,
durations or seeds. The search is frozen before the initial test release; both
phases and earlier public-data exposure are disclosed. Five-seed variation and
sampling intervals are different quantities. Ensemble performance is separate
from mean individual-model performance.

Published SOTA comparisons use the Davis-only literature registry, with explicit
source, publication status, exact-split evidence, input, pretraining and
selection-policy qualifications. Author-reported values are not local
reproductions. Unverified protocols and additional structural inputs cannot
support a direct superiority claim.

See [the manuscript protocol](MANUSCRIPT.md),
[the architecture overview](architecture/README.md), and
`runs/manuscript/20261012/broad-esmc-last/` for policies and artifacts.
The earlier exploratory benchmark note is retained in `docs/archive/` as a
historical artifact, not an active comparison arm.


## Screening cutoff amendment: October 16, 2026

The user requested advancing after candidate-019 inclusive. Only candidates 000-019 (20 total) are scheduled; 020-035 (16 total) are skipped, with original specifications and dispositions retained. After 019 completes, promote the best eight completed screening candidates using validation MSE and run fresh five-fold confirmation. The initial CV winner remains an eligible control; the optimized winner receives five final seeds. All architecture variants (024-035) are skipped, so this phase is hyperparameter optimization of wider192, not completed architecture optimization. The original 36-candidate plan is preserved; execution_amendments.json and screening_budget_amendment.json record the change.


## Top-five confirmation amendment: October 17, 2026

Only the top five screening candidates receive confirmation: 000, 013, 003, 014 and 015, ranked by screening validation MSE. This supersedes the earlier top-eight budget: 25 fresh five-fold fits, retaining existing progress. Candidates 016, 002 and 012 keep their screening results but are skipped for confirmation. The original eight-entry promotion artifact and frozen search are preserved. Final evaluation remains five independent seeds; test outcomes do not select candidates.


## Three-fold confirmation amendment: October 17, 2026

The current user instruction supersedes the earlier five-fold confirmation budget. Evaluate candidates 000, 013, 003, 014 and 015 on fixed official validation folds 0,1,2 (human folds 1-3): 15 total fits. Each fit trains on the other four official folds; this is a fixed three-fold subset, not a new three-part split. Keep existing checkpoints and completed fits. Restrict the original initial-grid control to the same three validation scores and durations for optimized selection. Preserve the historical five-fold initial results. Final official-test evaluation remains five seeds. Folds 3,4 (human 4-5) are skipped for confirmation; the subset was selected by order, not observed scores.


## Candidate-000 only amendment: October 17, 2026

The user explicitly selected candidate-000 and stopped all remaining confirmation candidates. Its three completed folds determine 124 final epochs per seed (best epochs 124,131,72). Evaluate five final seeds on the official Davis test. Keep screening and partial confirmation histories, including discontinued candidate-013, as audit artifacts. The original-grid control is retained for context; candidate-000 is a user choice, not an automatic lowest-validation-MSE selection. Initial test exposure and the truncated search are disclosed. The dashboard shows one retained candidate, 3/3 confirmation fits and the separate five-seed final phase.


## Three-seed final evaluation amendment: October 17, 2026

Final evaluation uses exactly seeds 20261001, 20261002 and 20261003. Retain already completed predictions and resume the current third seed. Seeds 20261004 and 20261005 are skipped. Candidate-000 and 124 training epochs per seed are unchanged. This supersedes earlier five-seed final budgets. The first three seed IDs are retained without selecting by test performance; two had already been scored when the amendment was requested. Aggregate metrics require all three frozen prediction exports; seed SD and bootstrap uncertainty remain distinct.
