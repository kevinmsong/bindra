# Compact, chemistry-constrained generator revision

The October 18 user request authorizes faster training and more valid molecular
generation. The active branch is
`runs/manuscript/20261017/ensemble-case-studies/generator/revisions/compact-v1/`.
`generator/current_revision.json` selects this branch explicitly. Historical
fits, checkpoints, samples, and unsuccessful experiments remain at their
original paths. The three-member pKd predictor is unchanged.

## Architecture and training

| Component | Historical | Compact v1 |
|---|---:|---:|
| Generator trainable parameters | 4,402,177 | 1,035,785 |
| Width / layers / heads | 256 / 4 / 8 | 128 / 3 / 4 |
| Residue conditioning tokens per affinity member | 128 | 32 |
| Physical batch size | 32 | 64 |
| Forward diffusion schedule | 500 | 500 |
| Reverse denoiser evaluations per draw | 500 | 100 |

All member-specific projections, actual seed chemistry, mapped atom-specific
iBAM context, endpoint labels, and six fusion readouts remain. Frozen target
residue pooling occurs once in the in-memory cache. Batched conditioning matches
the reference values and gradients in CPU tests. Bond-category counts replace
large intermediate bond embedding tensors. Training also uses length buckets,
batch-specific atom padding, a 2 GiB conditioning cache, bf16, fused AdamW, and
numerically gated Triton MLP compilation. Cache files retain their original
checksum-bound frozen features; no product-derived features become conditions.

The learning rate remains 1e-4, maximum duration 20 epochs, patience three, and
endpoint/series-balanced validation checkpoint selection. Each revised resume
identity binds the dataset, affinity ensemble, configuration, and implementation
hashes. The same prespecified 12-fit schedule applies to this separate branch;
historical fits do not count toward its completion. DTA comparisons still use
three seeds.

## Sampling and chemical support

The final categorical draw jointly samples atom and bond categories with
conservative charge/valence budgets and connectedness constraints. Atom support
comes from generator training observations. Seed-derived Kekule valence budgets
and mandatory aromatic nitrogen attachment ports prevent pyridone/pyrrole
construction errors. Scaffold-internal atom and bond categories remain fixed.
The saved absolute core CIP configuration is assigned during construction;
genuinely lost stereocenters remain rejected. Existing relative-tag decoding is
retained for historical configurations.

Editable bonds use single/double/triple categories. Aromatic scaffold bonds are
preserved; alternating editable bond patterns may aromatize during sanitization.
This is a restricted chemical sampling distribution. It is not a general
guarantee of medicinal chemistry suitability. Unsupported editable charge states
are masked, and infeasible draws are exported without retries or molecular
repair. Every requested draw stays in the validity denominator.

Reduced-step sampling uses composed transitions and an exact mixture of
categorical posteriors. The historical approximation and full-step path remain
available for provenance-separated comparisons. Reducing reverse steps speeds
sampling; training already draws a single random timestep per example.

Bulk affinity scoring is disabled in this compact schedule to avoid expensive
secondary inference on every valid molecule. Explicit secondary scoring remains
available and stays outside generator optimization.

## Profiling and validation-only diagnostics

Warm-cache GPU forward/backward measurements on training examples:

| Model | Pairs/s | Peak allocated GPU memory (GiB) |
|---|---:|---:|
| Historical | 48.4 | 0.931 |
| Compact | 655.0 | 0.444 |

The 13.5-fold pilot throughput increase excludes optimizer updates, cold reads,
validation, checkpoint writes, and complete epochs. It is not a full-run ETA.
Sources: `pilot/throughput.json` and its numerical acceleration gate.

Three validation queries were selected deterministically, one per endpoint,
before sampling. Each policy received 16 draws per query with identical frozen
historical generator weights. Both final policies used 100 reverse evaluations,
the exact posterior, and absolute core stereo assignment:

| Endpoint | Unconstrained valid draws | Constrained valid draws |
|---|---:|---:|
| Kd | 0/16 | 13/16 |
| Ki | 0/16 | 16/16 |
| IC50 | 4/16 | 16/16 |
| Total | 4/48 (8.3%) | 45/48 (93.8%) |

The three remaining constrained Kd failures lost scaffold stereocenters and
remain failures. These are small validation diagnostics of the revised sampler,
not held-out results for the newly trained compact generator. Validity does not
establish novelty, target specificity, analog recovery, potency, or binding.
Sources: `pilot/final-validation.json` and every per-draw CSV/Parquet/SDF export.
Earlier failed probes remain in `pilot/sampling_quality.json` and
`pilot/aromatic-port-correction.json`.

The revision was motivated by inspection of historical generator test failures.
The reused held-out panel is therefore exposure-disclosed. It cannot be
described as historically untouched. All new tuning and debugging use training
and validation data; test results do not select the revised checkpoints.

The categorical graph diffusion foundation is described in
[DiGress](https://arxiv.org/abs/2209.14734) and its
[official implementation](https://github.com/cvignac/DiGress).

## October 18 restoration of full generator replication

The user restored the compact generator to all six conditions × seeds 20261001, 20261002, and 20261003: **18 independent fits**, each with 100 draws per held-out query (up to 90,000 draws across 50 queries). All conditions now receive three-seed replication. The first matched-seed round precedes the remaining replications. This supersedes the compact revision’s 12-fit budget without changing its model configuration, data assignments, DTA models, or saved checkpoints. The versioned amendment and prior schedule are preserved under `generator/revisions/compact-v1/schedule_amendments/`.
