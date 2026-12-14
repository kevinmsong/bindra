# Final architecture dimensions

Three-seed validation selected **C-matched as BINDRA** and retained **F as
BINDRA-iBAM**. Seeds 20261001–20261003 are averaged in pKd prediction space.
These controlled models use the original frozen encoders, rather than the
historical Davis-adapted ESM-C final blocks or adapted ligand weights.

| Component | Configuration | Training status |
|---|---|---|
| ESM-C 600M | 1,152D residues; original overlapping-window/merge policy | Frozen; shared checksum-bound upstream cache |
| LiGhT-mini | Width 96; eight layers; eight heads; original five-epoch broad ligand-pretraining checkpoint | Frozen in controlled DTA fits; shared across members |
| Ligand tokens | Bond triplets, isolated atoms, fingerprint/descriptor knowledge tokens | Padding masked; knowledge mass retained separately from physical attention |
| Ligand globals | Fingerprint, descriptor and physical-token mean, each 96D | Independently adapted per member |
| Protein adapter | LayerNorm and 1,152 → 192 projection | Fitted per DTA member |
| Ligand adapters | Local tokens and each global readout, 96 → 192 | Fitted per DTA member |
| BINDRA pooled fusion | Protein pool, ligand pool and three ligand globals; 5 × 192 = 960 | No cross-attention or FiLM; no fabricated iBAMs |
| BINDRA head | 960 → 1,648 → 256 → 1 pKd | 2,455,221 trainable DTA parameters/member including adapters/pools |
| BINDRA-iBAM fusion | Two bidirectional cross-attention layers; eight heads; width 192; FFN width 576 | FiLM absent; separate projections for the two directions |
| BINDRA-iBAM readouts | Fused protein and ligand, three ligand globals, pre-fusion protein pool; 6 × 192 = 1,152 | Protein/global bypasses retained |
| BINDRA-iBAM head | 1,152 → 256 → 1 pKd | 2,228,293 trainable DTA parameters/member including adapters/fusion/pools |
| Pooling | Masked attention pooling; two heads | Padding excluded; protein cache contains physical residues only |
| Affinity ensemble | Equal mean of three pKd predictions | All weights fixed in downstream cases/generator fits |
| iBAM aggregation | Last layer, mean heads per member, then aligned-map averaging | Individual directions/heads/members retained; physical contacts scored separately from knowledge mass |
| Bond maps | Shared frozen LiGhT self-attention, before target conditioning | Target-independent; identical ligand weights across members |
| Independent generator | Width 128; three layers; four heads; 1,035,785 trainable parameters; 64-atom cap | Separate optimizer, EMA and RNG checkpoints |
| Diffusion/sampling | 500 forward-schedule steps; 100 reverse evaluations | Fixed scaffold; valence/connected sampling; supported core stereochemistry; repair none |
| Generator training | LR 1e-4; batch 64; maximum 20 epochs; patience three | Six conditions × three seeds; endpoint/series-balanced validation |
| Generator conditioning | Three member projections; actual seed graph/tokens; mapped seed-atom context; 32 pooled residue tokens/member; six typed fusion blocks | Frozen F ensemble; product-free inputs; independent latent coordinates never averaged |

Kd/Ki/IC50 generator strata remain separate. Affinity predictions use only the
Davis pKd head. Requested-delta conditioning is disabled because no
source-verified groups qualify under the declared same-assay support rules.
Chemical utility and target-conditioning benefit require held-out controls;
denoising loss and affinity scores alone cannot establish either.

Checkpoint identities are in
`runs/manuscript/20261023/final-model-studies/{primary,attention}/ensemble.json`.
The original adapted ensemble (19,434,269 fitted parameters/member) and its
diagrams/results remain archived separately.
