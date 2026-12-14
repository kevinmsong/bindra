# BINDRA controlled architecture and generalization follow-up

BINDRA means **Binding INference Design Retrieval and Attention**. DTA
prediction is the primary outcome. This is a new, independently versioned study
under `runs/manuscript/20261018/architecture-generalization/`; implementation and
CPU verification do not constitute completed training experiments.

The original equal-weight Davis ensemble, its member checkpoints, predictions,
generator conditioning and case studies remain unchanged. Its historical test
MSE **0.19841386** and CI **0.90714462** are a separate adapted-encoder reference.
Independent inference agreed within one BF16 output quantization step; this is
numerical agreement, not bitwise reproduction. Public Davis test results and
the earlier search have already been seen and cannot become historically
untouched by creating new splits.

Active scope, amended October 20, 2026: **Davis only**. KIBA and BindingDB follow-up training, evaluation, and required comparisons are cancelled. Their prepared data and earlier audits remain as historical artifacts. The original frozen `study.json` is preserved; `scope_amendment.json` records the authorized reduction and binds it to the original study checksum.

## Reduced execution budget — October 20

The user requested trimming later stages to minimize ETA. The active protocols are now **warm-start, cold-drug, and cold-protein**. Keep all eight warm-start arms, six validation configurations per arm, three final seeds, frozen test selection, and core uncertainty/leakage checks. The schedule is **96 tuning fits and up to 42 final neural fits**. Cold-both, scaffold, ranking-loss optimization, classical-control sweeps, and the new full-panel attribution expansion are **deferred, not completed**. Existing crystal/iBAM/bond-map studies remain the structural evidence; new architecture models must not inherit unmeasured explanation claims. `execution_amendment.json` binds this reduction to the original frozen study. Later sections retain the original broader design for provenance.

## Execution and resumption

### October 22: whichever validation winner becomes BINDRA

`winner_publication_amendment.json` supersedes the no-FiLM-only manuscript
condition without changing the frozen validation-selection rule or existing
fit identities. The selected arm leads manuscript tables, the architecture
overview, uncertainty figures and final refit/cold execution order. Automatic
post-selection checks verify validation provenance, fresh inference, final
prediction order, ensemble arithmetic and metrics. Submission readiness requires
the checks and a model-case alignment review for every winning architecture.
Also retain **BINDRA-iBAM**, the best E/F/G model by three-seed validation MSE,
and its case studies. Shared winners reuse one ensemble; distinct winners keep
separate checkpoints, results, diagrams and model-specific evidence.
The exact workflow and capability boundaries are in
[winner-driven framing](manuscript/WINNER_DRIVEN_FRAMING.md).

Cold protocols retain the original comparison arms and include both retained
models if absent. A winner outside E/F/G/C-matched adds up to twelve tuning
fits; two retained models absent from local comparisons add up to twelve final
fits. A C-matched/F retained pair adds no tuning and at most six final fits.
The original budgets and earlier
amendments remain preserved for provenance.

### October 21: three-seed validation selection and conditional no-FiLM focus

The user authorized three-seed validation replication before final architecture
selection. After the eight warm arms finish tuning, reuse each selected tuning
seed and add the other two seeds: **16 new validation fits**. The mean of all
three validation MSEs selects the architecture, and the ceiling-median best epoch
sets each arm's full-pool refit duration. Test predictions do not enter this
decision. `selection_replication_amendment.json` binds the extension to the
original study and reduced scope; original `selection.json` files remain intact.
Run stage `confirm` to execute only this replication, or use `all` to run it
automatically before warm full-pool training. New fits save optimizer/RNG state
and reuse the same checksum-bound frozen feature banks and acceleration policy.

If no-FiLM F wins, it runs first in final refits and cold comparisons. Retain a
locally selected G control; where needed, add F as a fourth cold arm (at most
six extra final fits). The baseline final budget is 42, conditionally up to 48,
plus the 16 validation replications. The dashboard reports confirmation and
final fits separately. The concrete manuscript/case-study rules are in
[the conditional framing plan](manuscript/NO_FILM_CONDITIONAL_FRAMING.md).
This amendment was introduced after single-seed validation results were seen;
that chronology remains disclosed. It does not promote F before the three-seed
comparison or transfer historical case studies to new models.

New GPU jobs wait until the original study has completed verification,
preparation, structures, exposure, fishing, all conditioning caches, **all declared generator
fits with sampling**, generated-compound docking and reporting, and its worker
has exited. A failed native redocking case remains an exported failure and is
not replaced to improve results. Manual manuscript review gaps remain visible.
Only one GPU training job runs at a time.

```powershell
.venv\Scripts\python.exe -u -m bindra.manuscript.followup_study --stage all --device auto --wait-for-current
.venv\Scripts\python.exe -u -m bindra.manuscript.followup_dashboard --port 8769
```

The new dashboard is <http://127.0.0.1:8769/>; the original study stays at
<http://127.0.0.1:8768/>. The new dashboard reads live files every five seconds.
Automatic device selection checks physical capability and memory. Under this
machine's PCI bus ordering the 16-GiB RTX 5060 Ti is `cuda:1`, while `cuda:0`
is the 4-GiB T1200. Ordinals are not stable GPU identities. Selected hardware is
recorded in `device.json` after the predecessor gate permits GPU work.
`python -m bindra manuscript followup-study` exposes the same study interface.
Stages are `audit`, `prepare`, `pilot`, `train`, `evaluate`, `explain`, `report`.
GPU-capable stages always apply the predecessor gate, even when invoked alone.
To inspect or refresh existing results without GPU work, use `--stage report`.

Resume only the same configuration/data/cache identity. Checkpoints save model,
optimizer, Python/NumPy/PyTorch RNG states and completed epoch history. An
interrupted epoch is replayed from its last committed boundary. Changed inputs,
label scales, feature contracts or training implementation require a new study
identity. Frozen prediction and checkpoint checksums are validated on resumption.

The October 20 resume uses a recorded device-only RNG compatibility wrapper
(`resume_compatibility.json`). It moves saved RNG ByteTensors back to CPU after
CUDA checkpoint loading, then delegates to the original restoration function.
The immutable fit implementation, model weights, optimizer state, data, loss,
and training settings retain their original identities.

The same execution layer isolates Dynamo's cache before each numerically gated
score-layer compilation and sets a per-fit recompile allowance of 64. This
prevents previous configurations' guards from exhausting the limit when a new
model switches from training to inference. `compiler_runtime.json` records the
runtime policy and source checksum. It retains the existing Inductor/Triton
backend and forward/gradient checks; model, loss, data and optimizer are unchanged.

## October 21 acceleration execution revision

`performance_policy.json` records a training-only speed/numerical pilot and
binds its result to the original study. All 379 Davis proteins and 68 ligands
fit in a 0.606-GiB ragged GPU feature bank; only frozen upstream features are
resident. GPU collation retains exact FP32 feature values, all masks, full
lengths, duplicate rows and pair order. The host cache holds at least 512
proteins. A reusable pinned-memory transfer path is available if residency
exceeds its budget.

On identical sampled training update groups, the legacy cache/data path measured
229.5 pairs/s, the larger host cache 265.7, and resident physical batches 32,
64 and 128 measured 736.4, 693.6 and 585.5 pairs/s. These are disposable
training-only measurements, excluding validation/checkpoints, startup, and
compiler warmup; they are not whole-study speedups or ETAs. Batch 32 remained
fastest, so the active physical/effective batches remain 32/128. Larger-batch
packing preserves original optimizer pair groups, including partial batches.

Extended deterministic adapter/FFN Triton prefixes passed the complete-model
BF16 numerical gate but measured only 750.9 pairs/s, less than the prespecified
2% gain over resident batch 32. They remain available but disabled by the active
policy. Existing numerically gated score-head Inductor/Triton remains enabled;
dropout is never compiled. Pilot prediction agreement was within one BF16 output
ULP, and global gradient relative L2 differences were below 1%. This is numerical
agreement, not bitwise training reproduction.

Per-fit `runtime_execution.json` records source checksums, the policy identity,
checkpoint migration boundary and any numerical/stochastic execution differences.
Saved model/optimizer/RNG states, trainable parameter names, feature contracts,
model/loss implementations, learned preprocessing, splits and selection budget
remain preserved. Existing fits retain their configured physical batch on resume.

## Data and protocol definitions

The active sequence is **Davis only**. The following dataset definitions also document the original, broader plan; KIBA and BindingDB are outside the active follow-up scope. Davis and BindingDB use pKd;
KIBA uses a dedicated `KIBA_score` regression head. No research KIBA model is
exposed through the production pKd ensemble API. Ki and IC50 are supporting
original-study data, never substituted for Kd in new BindingDB affinity fits.

| Protocol | Separation and selection |
|---|---|
| Official Davis/KIBA warm | Preserve original entity order, finite-matrix pair indices and official test membership. Fold 0 validates six configurations; folds 1–4 train. Refit the selected duration on all five training folds. |
| New warm, BindingDB | Hold out normalized drug–construct pairs, keeping assay replicates/aliases together. |
| Cold drug | Normalized chemical-parent identities are disjoint; scaffolds may recur. |
| Cold protein | Exact construct sequences are disjoint; homologs may recur. |
| Cold both | Assign drug and protein identities independently; keep only within-partition interactions. Export every cross-partition interaction as quarantined. |
| Scaffold | Chemical identities and connected Bemis–Murcko scaffold groups are disjoint. This is separate from cold-drug identity splitting. |

New protocols target **70/10/10/10 train/validation/calibration/test**. Group sizes
cause departures from exact percentages; manifests disclose actual counts. The
cold-both axis allocation uses normalized square roots of these proportions to
target the retained-pair proportions; it does not claim 70% of each independent
entity axis. Missing chemical normalization is explicit and excluded only from
protocols requiring it. Official warm labels and entities are preserved.

| Dataset | Regression rows | Official warm test | Notes |
|---|---:|---:|---|
| Davis | 30,056 | 5,010 | 68 published ligand entries, 442 target IDs and 379 exact construct sequences. |
| KIBA | 118,254 | 19,709 | KIBA score, not a molar affinity endpoint. |
| BindingDB Kd | 69,883 | New grouped split | 123,092 source Kd rows → 79,053 exact eligible observations → within-assay replicate medians. Exclusions and source measurements are retained. |

The canonical Davis/KIBA full-pool refits have **no independent calibration**.
New partitions reserve calibration without training or checkpoint selection.
Nearest-training Morgan Tanimoto and protein identity (at least 80% coverage of
the shorter construct) accompany every protocol. Cross-dataset sequence/family
membership is a separate audit; a ≥40% identity flag is an operational homology
indicator, not proof of biological family membership or absence.

Pretraining exposure is stratified by exact chemistry, normalized parents and
scaffolds. Unmapped identities are unknown, not clean. Original ESM-C sequence
pretraining exposure is unknown. BindingDB chemical exposure to the broad ligand
pretraining corpus is disclosed; supervised-cold does not mean pretraining-unseen.

## Controlled models and training budget

All new neural models initialize from **original pretrained ESM-C 600M and the
actual five-epoch broad-corpus LiGhT checkpoint**, not a Davis-adapted member.
Both encoders are frozen. Cache only their upstream outputs; train adapters,
fusion, pooling and the scale-specific regression head. The production ensemble
and generator bundles are not changed by these research modules.

| Arm | Definition | Trainable parameters |
|---|---|---:|
| A | Protein only | 347,843 |
| B | Ligand only | 348,035 |
| C | Pooled protein–ligand concatenation | 695,365 |
| D | Pooled fusion with identity-initialized sigmoid gates | 697,287 |
| E | Existing FiLM, bidirectional attention and all six readouts/bypasses | 2,451,205 |
| F | E with FiLM disabled | 2,228,293 |
| G | E with three pair-dependent readout-group gates, initialized to identity | 2,454,664 |
| C-matched | Concatenation with capacity matched to E/G | 2,455,221 |

Dimensions: protein encoder **1,152**; ligand tokens **96**, with three **96-d**
global readouts; shared model width **192**; two cross-attention layers; eight
heads; 256-unit regression hidden layer. G retains the existing six readouts
and head dimensions. C-matched differs from G by about 0.023% in trainable
parameters. Detailed model configurations and source hashes are in fit manifests.

Each arm receives learning rate `{1e-4, 3e-4, 1e-3}` × dropout `{0.1, 0.2}`.
Selection uses validation MSE with a fixed pilot seed. AdamW uses weight decay
0.01, target effective batch 128, maximum 200 epochs and patience 15. Physical
batches are profiled on full inputs within 90% of GPU memory; inputs are not
silently truncated. The output stays in raw pKd/KIBA units; training-only label
statistics initialize the head bias and scale the residual loss.

The full eight-arm panel runs on Davis warm-start. All other dataset/protocol
comparisons run E, C-matched and the locally validation-selected F/G alternative;
warm test results do not select cold models. Each final comparison uses seeds
**20261001, 20261002, 20261003**, followed by their uniform prediction ensemble.
The active Davis-only schedule is **144 planned tuning fits and up to 60 final neural fits** (the original three-dataset plan contained 384 tuning fits and 150 final fits), plus a
separate four-weight Davis ranking diagnostic and classical controls. Runtime
estimates remain pending actual GPU profiles rather than extrapolating CPU tests.

The ranking diagnostic uses weights `{0, .05, .10, .20}`, matched target-grouped
batches and valid within-construct label gaps >0.5 pKd. Detection-limit pairs
are excluded. A nonzero weight is retained only if validation MSE improves
without reducing within-target CI. Its results do not rewrite the MSE-only
architecture panel.

Morgan fingerprints plus amino-acid/dipeptide composition feed ridge and random
forest controls with validation-only tuning. Ridge is one deterministic fit;
RF has three seeds and a separate three-model mean. No published external DTA
model is run locally. The original source-linked literature registry remains
context and preserves unverified protocols and review gaps.

## Evaluation, explanations and uncertainty

Frozen pair-ID-indexed exports include member and ensemble predictions, MSE,
RMSE, MAE, CI, Pearson/Spearman, within-target ranking and sample counts. Both
documented r_m² definitions and distinct AP/trapezoidal PR-AUC are retained.
Three-seed variation is separate from paired crossed construct/scaffold
bootstrap intervals. Dataset scales are not pooled.

The prespecified 30-complex panel and FAK1–P4N case receive integrated gradients,
gradient×input, signed/absolute branch exports, physical mappings and numerical
completeness diagnostics. The attribution boundary is adapted input features;
global fingerprint/descriptor/physical-mean bypass contributions are retained
separately and never fabricated as atom or residue contributions. Zero-feature
baselines are mathematical references, not physical unbound states. Top, low
and ten matched random masks cover 1%, 5%, 10% and 20%, recording signed and
absolute changes and the possibility of out-of-distribution interventions.
Ligand swaps compare shared protein coordinates; target swaps compare shared
ligand coordinates. Ligand-only bond representations remain target-independent.
Numerical failures and all attempted integration resolutions are retained.

Member disagreement/error association and risk–coverage are descriptive. Optional
nonnegative sum-to-one weights use eligible validation predictions only. 90%
split-conformal intervals require independent calibration, verified actual
checkpoint training provenance and normalized-pair isolation. Unbounded
small-calibration intervals remain explicitly unbounded. Distribution shift
can invalidate nominal coverage. Historical full-pool members are not calibrated
on their own supervised observations.

Reports export editable PDF/SVG and 600-dpi PNG/TIFF, source data/checksums,
automatic dimensions/DPI/fonts/clipping/overlap checks and independent visual
review records. `acceptance.json` separates computed experiments from reviewed
manuscript readiness. Unexecuted stages are **NOT EVALUATED**; negative results,
failures and limitations remain in the package. Attention, model sensitivity,
structural agreement, docking plausibility and experimentally confirmed binding
remain different kinds of evidence.

The October 18 user-approved predecessor amendment requires 12 generator fits (six initial matched-seed conditions, then two additional seeds for structured, global-only and shuffled-iBAM). Completion requires the exact declared identities, not a marker count. Follow-up DTA comparisons still use three seeds.

## October 18 compact generator revision

The active generator is `generator/revisions/compact-v1`, selected by the explicit `generator/current_revision.json` pointer. Original affinity models and all historical generator fits remain at their original paths. The revised branch uses the same 12-fit schedule and unchanged train/validation/test assignments. The follow-up GPU gate counts only the active revision. See [GENERATOR_COMPACT.md](GENERATOR_COMPACT.md) for implementation, validation-only pilots, speed qualifications, and the disclosure that earlier held-out generator failures motivated the revision.

## October 18 restoration of full generator replication

The user restored the compact generator to all six conditions × seeds 20261001, 20261002, and 20261003: **18 independent fits**, each with 100 draws per held-out query (up to 90,000 draws across 50 queries). All conditions now receive three-seed replication. The first matched-seed round precedes the remaining replications. This supersedes the compact revision’s 12-fit budget without changing its model configuration, data assignments, DTA models, or saved checkpoints. The versioned amendment and prior schedule are preserved under `generator/revisions/compact-v1/schedule_amendments/`.
