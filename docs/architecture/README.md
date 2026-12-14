# Final BINDRA architecture overview

The default `bindra_architecture` figure describes the validation-retained
controlled models and independent generator. It is **7.1 × 5.5 inches**, with
embedded fonts, editable PDF/SVG and genuine 600-dpi PNG/TIFF exports. Main
labels are 9–10 pt; secondary labels are at least 8.5 pt.

**Caption.** BINDRA combines frozen ESM-C residue features and five-epoch
LiGhT-mini ligand representations through per-member adapters. The primary
predictor pools and concatenates its readouts. BINDRA-iBAM uses bidirectional
cross-attention without FiLM, retaining protein and global-ligand bypasses.
Each ensemble equally averages three independently trained pKd predictions.
The separate diffusion generator uses detached, member-specific BINDRA-iBAM
features, target residues, actual seed graph/tokens and endpoint. Bond maps
describe the shared frozen ligand encoder before target conditioning.

Checkpoint shapes and parameter counts are checked before rendering. They are
recorded in `bindra_architecture.contract.json`; source/export checksums and
geometry checks are in the companion JSON files. Visual review refers to the
exact PDF hash. See [dimensions and model roles](DIMENSIONS.md).

```powershell
.venv\Scripts\python.exe scripts/render_architecture.py
```

The former adapted-encoder/FiLM figure and original source are preserved under
`docs/archive/20261023-pre-replacement/architecture/`. They describe a historical
model. Use `--historical --out PATH` to render it separately.

The overview omits dropout, residual connections and individual normalization
steps for readability. Both encoders are fixed in controlled DTA fits; every
affinity-model parameter is fixed during cases and generator training. Only
predictions and aligned attention maps are averaged; independent latent bases
remain separate.
