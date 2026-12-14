# Final-model publication studies — October 23, 2026

BINDRA means **Binding INference Design Retrieval and Attention**. DTA prediction
is the primary outcome. The three-seed validation decision retained two fixed,
equal-weight prediction ensembles:

| Role | Controlled arm | Davis warm-test MSE (pKd²) ↓ | CI ↑ | Test pairs |
|---|---|---:|---:|---:|
| BINDRA: primary predictor | C-matched, pooled fusion | 0.19663 | 0.90802 | 5,010 |
| BINDRA-iBAM: attention companion | F, bidirectional attention without FiLM | 0.19586 | 0.91253 | 5,010 |

Both use seeds 20261001–20261003. Selection used three-seed validation MSE;
the slightly lower F test MSE does not change the primary-model decision. The
paired warm-test difference is uncertain. Existing cold-drug and cold-protein
results and all unsuccessful arms remain in the controlled study. No new
affinity training or test-driven model selection is scheduled.

## Active replacement study

Root: `runs/manuscript/20261023/final-model-studies/`.
All computations finished October 24, 2026. All 18 generator fits and 90,000
draws, 30 structural cases, fishing and bounded docking are exported. Final
research review is recorded in `research_package_review.json`; this is
separate from author/venue/public-release submission requirements. See the
[current methods](manuscript/FINAL_MODEL_METHODS.md),
[results](manuscript/FINAL_MODEL_RESULTS_NOTES.md), and
[reproduction guide](manuscript/REPRODUCIBILITY.md).
[Live dashboard](http://127.0.0.1:8770/) refreshes every five seconds and supports
light/dark mode. `/api/status` is read-only. The
[controlled benchmark dashboard](http://127.0.0.1:8769/) remains an audit view.

The previous October 17 case studies are superseded in the active manuscript.
Their physical records are preserved under their original root, with explicit
replacement metadata. They are not final-model results. Only frozen input
pools, structural selections/mappings, original upstream encoder features,
provenance, chemical splits and model-independent graph targets are reused.
Predictions, attention, conditioning, generator fits/samples and docking outcomes
are recomputed. The active pointer is `runs/manuscript/active_study.json`.

Execution order:

1. Freeze identities and reproduce both ensembles' original Davis predictions.
2. Prepare frozen features and redo the 30-complex structural panel, iBAM
   sensitivity controls and target-independent ligand bond-map controls.
3. Audit exposure; rerun identical fishing pools and the FAK1–P4N case with both
   models. The pooled primary model has no cross-attention maps.
4. Rebuild generator conditioning from the F ensemble, preserving independent
   member coordinates, mapped seed atoms and product-free inputs.
5. Train all six generator conditions with three seeds each: structured,
   global-only, uniform, shuffled, seed-only and target-shuffled. Generate
   100 draws per frozen query/run, up to 90,000 draws for 50 queries and 18 runs.
6. Redo bounded native redocking and generated-compound docking; export failures.
7. Rebuild tables, figures, methods/results and the architecture overview.
   Review exact PDF renderings and source-linked numeric outputs before release.

Kd/Ki/IC50 generator strata remain separate. Affinity predictions are pKd only;
untrained Ki/IC50 heads are rejected. Generator validation loss is not DTA MSE
or evidence of chemical utility. Docking and attention do not establish binding.

## Speed and reproducibility

One study GPU worker uses the RTX 5060 Ti. Frozen upstream features are shared
between members and studies under the original encoder contract. Fingerprint
and descriptor vectors use the existing memory-mapped chemical cache. New
ligand encodings and member-specific conditioning use batched inference only
when numerical and throughput checks pass. Conditioning batches group protein
sequences and nearby token lengths, bound padded attention work, and reduce
size after CUDA memory exhaustion. Last-layer attention is reduced before CPU
transfer; complete maps remain exported for the structural case studies.

Generator execution retains BF16, fused AdamW, numerically checked
Inductor/Triton deterministic MLP segments, length bucketing, graph trimming,
32 pooled target-residue tokens, a bounded 2-GiB conditioning memory cache,
and the validated compact 128-wide/three-layer/four-head model. These are
implementation efficiencies; all 18 declared fits and sampling budgets remain.
Compiler failures and failed numerical gates must be recorded rather than
reported as active acceleration. The new conditioning batch path failed its
numerical gate, so scalar conditioning was used despite higher profiled batch
throughput. All 18 generator acceleration gates passed. No pending training ETA
remains.

`execution_identity.json`, ensemble checksums, feature contracts and generator
training identities protect resumption. Optimizer, EMA and CPU/CUDA RNG states
are checkpointed. Dashboard requests read metadata only. They never load model
weights or perform GPU inference.

Resume the matching study:

```powershell
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
.venv\Scripts\python.exe -u -m bindra.manuscript.final_study --device auto
```

Start the read-only dashboard separately:

```powershell
.venv\Scripts\python.exe -u -m bindra.manuscript.publication_dashboard --port 8770
```

Computational completion and manuscript review are separate states. Final
outputs require editable PDF/SVG and genuine 600-dpi PNG/TIFF, professional
colorblind-safe formatting, exact-render visual review, protocol/exposure
footnotes and honest reporting of weak or negative findings.
