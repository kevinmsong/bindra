"""``bindra pretrain``: knowledge-guided pre-training for the LiGhT arm.

The objective and the loop live in :mod:`bindra.training.pretrain`; this is the
command that assembles them. What it adds is the part that can go silently
wrong: deciding **which molecules may be pretrained on**.

The specification allows only training partitions to supply chemistry
pre-training. Self-supervision leaks no labels, but it does leak structure, so
:func:`~bindra.training.pretrain.train_only_molecules` keeps molecules that
appear in ``train`` and in no other partition -- about half the corpus for
``random_pair``. That set is a property of one split, which is why the regime
and the split id are written into the checkpoint and checked when
``bindra train`` loads it.

The held-out slice used to pick a checkpoint comes out of those *training*
molecules, never from the affinity split's ``val`` partition. Selecting on val
molecules would put their structures inside the encoder by the back door, which
is the same leak arriving through the selection rather than the gradient.

## Order

Pre-training is cheap relative to affinity training -- no protein side, so no
144 MiB residue tensors and batches an order of magnitude larger -- and it runs
**before** the affinity run, not after. Running it afterwards means training the
affinity model twice.
"""

from __future__ import annotations

import json
from pathlib import Path

OK = "  ok   "
INFO = " info  "
FAIL = " FAIL  "

#: Cached molecule list, written beside the run so a resumed run does not
#: re-scan the corpus. Keyed to the split that produced it; a different
#: ``split_id`` invalidates it, because the held-out molecules moved.
MOLECULE_CACHE = "molecules.txt.gz"
MOLECULE_CACHE_META = "molecules.json"


def _split_provenance(processed: Path, split_directory: Path) -> dict:
    """What this run depended on, recorded so the checkpoint can be traced."""
    from bindra.config.profiles import get_profile

    manifest = json.loads((split_directory / "manifest.json").read_text(encoding="utf-8"))
    profile = get_profile()
    payload = json.loads((processed / "qc_report.json").read_text(encoding="utf-8"))
    return {
        "snapshot_release": profile.snapshot_release,
        "curation_profile_hash": profile.profile_hash,
        "observations_combined_sha256": payload["artifacts"]["observations"][
            "combined_sha256"
        ],
        "split_regime": manifest["regime"],
        "split_id": manifest["split_id"],
        "split_manifest_sha256": manifest["manifest_sha256"],
        "split_seed": manifest["seed"],
    }


def _molecules(run_directory: Path, processed: Path, splits: Path, regime: str,
               split_id: str, refresh: bool = False) -> list[str]:
    """The train-only molecule list, computed once and cached beside the run.

    Scanning the observations and ligands tables costs minutes; a thirty-epoch
    run that is resumed four times should not pay it five times. The cache
    records the ``split_id`` it was built from and is ignored when that changes,
    because a rebuilt split holds out different molecules.
    """
    import gzip

    from bindra.training.pretrain import train_only_molecules

    cache = run_directory / MOLECULE_CACHE
    meta = run_directory / MOLECULE_CACHE_META
    if cache.exists() and meta.exists() and not refresh:
        recorded = json.loads(meta.read_text(encoding="utf-8"))
        if recorded.get("split_id") == split_id and recorded.get("regime") == regime and recorded.get("scope_version")=="identity-safe-v2":
            with gzip.open(cache, "rt", encoding="utf-8") as handle:
                molecules = [line.strip() for line in handle if line.strip()]
            print(
                f"[{OK}] {len(molecules):,} train-only molecules read from "
                f"{cache.name} (split {split_id})",
                flush=True,
            )
            return molecules
        print(
            f"[{INFO}] {cache.name} was built for split "
            f"{recorded.get('split_id')!r} or an older chemistry scope; rebuilding for {split_id!r}",
            flush=True,
        )

    print(
        f"[{INFO}] selecting molecules in {regime}/train and in no other "
        "partition (one pass over the corpus)...",
        flush=True,
    )
    molecules = train_only_molecules(processed, splits, regime)
    run_directory.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(molecules))
    meta.write_text(
        json.dumps(
            {"regime": regime, "split_id": split_id, "n_molecules": len(molecules),"scope_version":"identity-safe-v2"},
            indent=2,
        ),
        encoding="utf-8",
    )
    return molecules


def cmd_pretrain(args) -> int:
    import dataclasses

    import torch

    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.encoders.ligand_kpgt import KPGTConfig
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.runtime.device import (
        DeviceRequirement,
        describe_device,
        DeviceSelectionError,
        select_device,
    )
    from bindra.training.pretrain import (
        MoleculeLoader,
        PretrainConfig,
        PretrainError,
        PretrainRunner,
        split_molecules,
    )

    processed = Path(args.processed)
    splits = Path(args.splits)
    split_directory = splits / args.regime
    if not (split_directory / "manifest.json").exists():
        print(f"[{FAIL}] no split at {split_directory}; run `bindra make-splits build`")
        return 1

    name = f"pretrain-{args.regime}-{args.tag}" if args.tag else f"pretrain-{args.regime}"
    run_directory = Path(args.out) / name

    if args.device:
        device = torch.device(args.device)
    else:
        try:
            device = select_device(DeviceRequirement(min_memory_gib=4.0))
        except DeviceSelectionError as exc:
            print(f"[{FAIL}] {exc}")
            return 1
    print(f"[{OK}] device {describe_device(device)}", flush=True)
    if device.type=="cuda":torch.cuda.set_device(device)

    provenance = _split_provenance(processed, split_directory)
    if args.all_molecules:
        # OFF-SPEC, ON PURPOSE, AND RECORDED. The module docstring above states
        # the rule this breaks: only training partitions may supply chemistry
        # pre-training, because self-supervision leaks structure even though it
        # leaks no labels. Pre-training on every molecule puts the graphs of
        # held-out molecules inside the encoder, and the affinity numbers that
        # follow are inflated by an unknown amount.
        #
        # It exists because the published baselines this is being compared
        # against (SSM-DTA, kNN-DTA) pretrain on unlabeled corpora with no
        # test exclusion, so a restricted BINDRA is handicapped on the axis
        # those methods are built around. The scope is written into the
        # checkpoint so every artifact downstream carries the disclosure
        # rather than looking clean.
        from bindra.training.pretrain import all_corpus_molecules

        molecules = all_corpus_molecules(processed)
        provenance["molecule_scope"] = "all_partitions"
        provenance["molecule_scope_warning"] = (
            "Pretrained on every molecule in the corpus, including those in "
            "val, cal, test and quarantine. Structure leaked; labels did not. "
            "Any held-out number from a model using this encoder is inflated."
        )
        print(
            f"[{FAIL}] --all-molecules: pre-training on ALL {len(molecules):,} "
            "corpus molecules, including held-out ones. This is off-spec. The "
            "encoder will have seen structures the affinity split evaluates "
            "on, and the scope is recorded in the checkpoint.",
            flush=True,
        )
    else:
        provenance["molecule_scope"] = "train_only"
        provenance["molecule_selection_version"] = "identity-safe-v2"
        if getattr(args,'molecule_corpus',None):
            import gzip
            from bindra.manuscript.artifacts import sha256
            corpus=json.loads(Path(args.molecule_corpus).read_text())
            if corpus.get('schema')!='bindingdb-train-only-benchmark-excluded-v1' or corpus['source_split_id']!=provenance['split_id']:
                raise PretrainError('broad molecule corpus split/schema mismatch')
            if corpus.get('labels_used') or any(corpus['benchmark_overlap_counts'].values()):raise PretrainError('broad pretraining exposure audit failed')
            if sha256(corpus['molecules_file'])!=corpus['molecules_sha256']:raise PretrainError('broad corpus checksum mismatch')
            with gzip.open(corpus['molecules_file'],'rt',encoding='utf-8') as handle:molecules=[x.strip() for x in handle if x.strip()]
            if len(molecules)!=corpus['eligible_molecules'] or len(molecules)!=len(set(molecules)):raise PretrainError('broad molecule count/deduplication mismatch')
            provenance.update(molecule_corpus_sha256=sha256(args.molecule_corpus),benchmark_exclusions=corpus['benchmark_exclusion_policy'],
                corpus_type='broad BindingDB training-only, benchmark chemistry/series excluded')
        else:
            molecules = _molecules(run_directory, processed, splits, args.regime,
                provenance["split_id"], refresh=args.refresh_molecules)
    if args.limit:
        molecules = molecules[: args.limit]
        print(f"[{INFO}] limited to {len(molecules):,} molecules", flush=True)
    if len(molecules) < 2:
        print(f"[{FAIL}] {len(molecules)} molecules is not a pre-training set")
        return 1

    ligand = KPGTConfig.mini()
    builder = LigandBatchBuilder.for_config(ligand)
    if args.knowledge_cache:
        directory = Path(args.knowledge_cache)
        if not (directory / "compact-keys.npy").exists():
            print(
                f"[{FAIL}] no compact index at {directory}. Pre-training reads "
                "fingerprints and descriptors for every molecule every epoch, and "
                "computing them live costs 57.74 ms each. Build it with "
                "`bindra cache knowledge --compact-index`, or pass "
                "--knowledge-cache '' to accept the cost.",
                flush=True,
            )
            return 2
        builder = dataclasses.replace(builder, knowledge_cache=str(directory))
        print(
            f"[{OK}] knowledge cache at {directory}: both targets read rather "
            "than recomputed",
            flush=True,
        )
    else:
        print(
            f"[{INFO}] no knowledge cache; descriptors computed live at ~57.74 "
            "ms/mol, which is 81% of featurization",
            flush=True,
        )

    config = PretrainConfig(
        epochs=args.epochs,
        schedule_epochs=getattr(args,'schedule_epochs',None),
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        descriptor_weight=args.descriptor_weight,
        fingerprint_mask_share=args.fingerprint_mask_share,
        val_fraction=args.val_fraction,
        patience=args.patience,
        seed=args.seed,
        log_every=args.log_every,
        verbose=args.verbose,
    )
    train_smiles, val_smiles = split_molecules(
        molecules, val_fraction=config.val_fraction, seed=config.seed
    )
    # The provenance of the held-back slice differs by mode, and saying the
    # wrong one is worse than saying nothing: under --all-molecules the pool is
    # every partition, so the selection slice is NOT train-only and the usual
    # reassurance would be false.
    if args.all_molecules:
        selection_note = (
            "The held-back slice is drawn from ALL molecules, held-out ones "
            "included, so it does not certify anything about leakage."
        )
    else:
        selection_note = (
            "The held-back slice comes from train, never from the affinity "
            "split's val partition."
        )
    print(
        f"[{OK}] {len(train_smiles):,} molecules to pretrain on, "
        f"{len(val_smiles):,} held back to select a checkpoint. {selection_note}",
        flush=True,
    )

    import random
    import numpy as np
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    provenance["initialization_seed"] = args.seed
    arm = KPGTLigandArmModule(ligand)
    provenance.update(
        {
            "n_molecules": len(molecules),
            "n_pretrain_train": len(train_smiles),
            "n_pretrain_val": len(val_smiles),
            "knowledge_cache": str(args.knowledge_cache) or None,
            "ligand_config": ligand.to_dict(),
        }
    )
    runner = PretrainRunner(
        arm, config, device=device, run_directory=run_directory,
        provenance=provenance,
    )
    print(
        f"[{OK}] LiGhT-mini: {runner.n_trainable:,} trainable parameters for this "
        f"objective ({len(runner.frozen)} left frozen: "
        f"{', '.join(runner.frozen) or 'none'})",
        flush=True,
    )

    train_loader = MoleculeLoader(
        train_smiles, builder, batch_size=config.batch_size, seed=config.seed,
        featurize_workers=args.featurize_workers,
        prefetch_workers=args.prefetch_workers,
    )
    val_loader = MoleculeLoader(
        val_smiles, builder, batch_size=config.batch_size, shuffle=False,
        seed=config.seed, featurize_workers=args.featurize_workers,
        prefetch_workers=args.prefetch_workers,
    )
    print(
        f"[{OK}] {len(train_loader):,} train batches, {len(val_loader):,} val "
        f"batches at batch size {config.batch_size}",
        flush=True,
    )

    if args.resume:
        runner.load_checkpoint(Path(args.resume))
        print(
            f"[{OK}] resumed from {args.resume} at epoch {runner.epoch}, "
            f"step {runner.global_step}",
            flush=True,
        )

    print(f"[{INFO}] writing to {run_directory}", flush=True)
    print(
        f"[{INFO}] objective: mask one knowledge node per molecule and predict it "
        "from the graph plus the other. Fingerprint accuracy is reported beside "
        "the majority-bit baseline, never alone: these fingerprints are dense "
        "(83.9% of bits set), so a constant predictor already scores 0.839.",
        flush=True,
    )
    try:
        if not (args.resume and (run_directory/'complete.json').exists()):
            runner.fit(train_loader, val_loader)
            from bindra.manuscript.artifacts import write_json,timestamp
            write_json(run_directory/'complete.json',{'finished_at':timestamp(),'epochs_completed':runner.epoch,
                'eligible_molecules':len(molecules),'unsupervised_train_molecules':len(train_smiles),
                'unsupervised_validation_molecules':len(val_smiles),'provenance':provenance})
    except PretrainError as exc:
        print(f"[{FAIL}] {exc}")
        return 1
    finally:
        train_loader.close()
        val_loader.close()

    dropped = len(train_loader.dropped) + len(val_loader.dropped)
    if dropped:
        print(
            f"[{INFO}] {dropped} molecule(s) would not featurize and were dropped; "
            f"first: {(train_loader.dropped + val_loader.dropped)[:3]}",
            flush=True,
        )
    if args.refit_all:
        from bindra.manuscript.artifacts import write_json,sha256,timestamp
        selected=torch.load(run_directory/'best.pt',map_location='cpu',weights_only=False)
        selected_epochs=int(selected['epoch'])
        refit_cap=getattr(args,'refit_max_epochs',None)
        if refit_cap is not None and refit_cap<1:raise PretrainError('refit epoch cap must be positive')
        refit_epochs=min(selected_epochs,refit_cap) if refit_cap is not None else selected_epochs
        refit_horizon=getattr(args,'refit_schedule_epochs',None)
        if refit_horizon is not None and refit_horizon<refit_epochs:raise PretrainError('refit schedule horizon must cover its epoch cap')
        refit_directory=run_directory/'refit-all-eligible'
        scope={**provenance,'phase':'full eligible corpus refit','n_pretrain_train':len(molecules),'n_pretrain_val':0,
            'selected_epochs':selected_epochs,'selection_checkpoint_sha256':sha256(run_directory/'best.pt'),
            'selection_policy':'duration selected on training-pool-only unsupervised validation; use final last.pt'}
        if refit_cap is not None or refit_horizon is not None:
            scope.update(refit_epochs=refit_epochs,user_epoch_cap=refit_cap,refit_schedule_epochs=refit_horizon or refit_epochs,
                duration_policy='validation-selected duration bounded by explicit user cap; no affinity validation/test selection')
        if (refit_directory/'complete.json').exists() and json.loads((refit_directory/'scope.json').read_text())!=scope:
            raise PretrainError('completed full-corpus refit scope mismatch')
        if not (refit_directory/'complete.json').exists():
            random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
            refit_config=dataclasses.replace(config,epochs=refit_epochs,schedule_epochs=refit_horizon,patience=0)
            refit=PretrainRunner(KPGTLigandArmModule(ligand),refit_config,device=device,run_directory=refit_directory,provenance=scope)
            if (refit_directory/'last.pt').exists():refit.load_checkpoint(refit_directory/'last.pt')
            if refit.epoch>refit_epochs:raise PretrainError('refit checkpoint already exceeds the requested cap; preserve it and explicitly choose an earlier checkpoint')
            print(f"[{INFO}] full-corpus refit: {refit.epoch} completed, cap {refit_epochs}; validation selected {selected_epochs}; LR horizon {refit_horizon or refit_epochs}",flush=True)
            full_loader=MoleculeLoader(molecules,builder,batch_size=config.batch_size,seed=config.seed,
                featurize_workers=args.featurize_workers,prefetch_workers=args.prefetch_workers)
            try:refit.fit(full_loader,None)
            finally:full_loader.close()
            write_json(refit_directory/'scope.json',scope)
            write_json(refit_directory/'dropped_molecules.json',{'smiles':sorted(set(full_loader.dropped))})
            write_json(refit_directory/'complete.json',{'finished_at':timestamp(),'selected_epochs':scope['selected_epochs'],'epochs_completed':refit.epoch,
                'eligible_molecules':len(molecules),'checkpoint':'last.pt'})
    best = runner.best_metric
    print(
        f"[{OK}] done. best held-out loss {best:.4f}"
        if best is not None
        else f"[{OK}] done.",
        flush=True,
    )
    print(
        f"[{INFO}] train the affinity model from it with\n"
        f"         bindra train --regime {args.regime} "
        f"--ligand-checkpoint {run_directory / 'best.pt'}",
        flush=True,
    )
    return 0


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="bindra pretrain",
        description="Knowledge-guided pre-training for the LiGhT ligand arm.",
    )
    parser.add_argument("--processed", default="data/processed/202610")
    parser.add_argument("--splits", default="data/splits/202610")
    parser.add_argument('--refit-all',action='store_true',help='After unsupervised validation selects duration, refit on every eligible training molecule; use refit-all-eligible/last.pt.')
    parser.add_argument('--refit-max-epochs',type=int,default=None,help='Bound full-corpus refitting by an explicit user epoch cap, preserving the validation-selected duration in provenance.')
    parser.add_argument('--refit-schedule-epochs',type=int,default=None,help='Preserve the original refit LR horizon when shortening an already running refit.')
    parser.add_argument('--molecule-corpus',help='Audited, checksum-pinned broad training-only corpus manifest; benchmark exposures must be zero.')
    parser.add_argument("--out", default="runs")
    parser.add_argument(
        "--regime", default="random_pair",
        help="Which split defines the train-only molecules. A checkpoint "
             "pretrained for one regime is refused by another, because the two "
             "hold out different molecules.",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument(
        "--all-molecules", action="store_true",
        help="OFF-SPEC. Pretrain on every molecule in the corpus rather than "
             "only the regime's train-only ones. Self-supervision leaks no "
             "labels but it does leak structure, so this puts held-out "
             "molecules' graphs inside the encoder and inflates every later "
             "held-out number by an unmeasured amount. The scope is written "
             "into the checkpoint, and `bindra train` refuses such a "
             "checkpoint unless passed "
             "--allow-unrestricted-ligand-checkpoint.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Measured at ~525 mol/s, so ~17.1 min an epoch over the 540,166 "
             "train-only molecules of random_pair -- 30 epochs is ~8.6 hours. "
             "The cosine schedule is sized to this number, so lowering it is a "
             "different learning-rate curve, not a truncation of the same one.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=512,
        help="Molecules per step. There is no protein side here, so this is an "
             "order of magnitude above an affinity batch; measured flat from 256 "
             "to 1024, so the step is compute-bound rather than launch-bound.",
    )
    parser.add_argument('--schedule-epochs',type=int,default=None,
        help='Keep the original cosine learning-rate horizon when shortening a resumed run; does not increase the epoch cap.')
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--val-fraction", type=float, default=0.02,
        help="Share of the train-only molecules held back to select a "
             "checkpoint. Taken from train, never from the affinity val set.",
    )
    parser.add_argument(
        "--descriptor-weight", type=float, default=1.0,
        help="Weight on the descriptor regression against the fingerprint term. "
             "512 sparse binary targets and 200 dense continuous ones are not "
             "comparable in raw magnitude.",
    )
    parser.add_argument(
        "--fingerprint-mask-share", type=float, default=0.5,
        help="Share of molecules whose fingerprint node is masked; the rest have "
             "their descriptor node masked. Exactly one is masked per molecule.",
    )
    parser.add_argument(
        "--knowledge-cache", default="data/cache/knowledge",
        help="Precomputed fingerprints and descriptors. Here they are both the "
             "input and the target, so the cache matters more than it does for "
             "affinity training. Pass '' to compute live.",
    )
    parser.add_argument(
        "--featurize-workers", type=int, default=8,
        help="Processes building triplet graphs; this is what the loop waits "
             "on. Raising it does not help: measured 444 mol/s at 6 workers, "
             "526 at 8, 490 at 16. The pool scales 3.5x across 8 physical "
             "cores, not 8x, and no batch size or prefetch depth moved it.",
    )
    parser.add_argument("--prefetch-workers", type=int, default=2,
                        help="Threads assembling batches ahead of the GPU.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap molecules, for smoke runs.")
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--refresh-molecules", action="store_true",
        help="Re-scan the corpus instead of reading the cached molecule list.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return cmd_pretrain(build_parser().parse_args(argv))


__all__ = ["build_parser", "cmd_pretrain", "main"]
