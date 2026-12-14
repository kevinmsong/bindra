"""Resumable computational manuscript study around the immutable Davis ensemble."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch

from bindra.manuscript.artifacts import sha256, timestamp, write_json
from bindra.ensemble import BenchmarkEnsembleSession, freeze_ensemble

DEFAULT_ROOT = Path("runs/manuscript/20261017/ensemble-case-studies")
STAGES = ("verify", "prepare", "structures", "exposure", "fishing", "cache", "generator", "docking", "report")


def bf16_reproduction(reference, predicted):
    """A single output quantization step, with explicit non-bitwise disclosure.

    BF16 has seven fraction bits. A 1e-4 absolute gate is an FP32 criterion,
    smaller than one representable step at the model's pKd output scale.
    """
    reference=np.asarray(reference,dtype=float);predicted=np.asarray(predicted,dtype=float)
    if reference.shape!=predicted.shape or not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError('nonfinite or misaligned reproduction predictions')
    step=np.exp2(np.floor(np.log2(np.maximum(np.abs(reference), np.finfo(np.float32).tiny)))-7)
    difference=np.abs(reference-predicted)
    return {'criterion':'at most one BF16 output ULP; exact pair identity and checkpoint hashes',
            'max_output_ULPs':float((difference/step).max()),'max_absolute_prediction_difference':float(difference.max()),
            'mean_absolute_prediction_difference':float(difference.mean()),'changed_predictions':int((difference!=0).sum()),
            'bitwise_exact':bool((difference==0).all()),'strict_1e_4_passed':bool((difference<=1e-4).all()),
            'passed':bool((difference<=step).all()),'original_test_predictions_preserved':True}


def verify_frozen_predictions(session, root):
    """Original pair batching and preprocessing; same forward path and weights."""
    from bindra.manuscript.benchmark_training import EntityInputs, predict
    from bindra.manuscript.protocol import load_benchmark, regression_metrics
    from bindra.encoders.protein_last import UpstreamWindowCache
    from bindra.manuscript.speed import configure_acceleration
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.encoders.ligand_kpgt import KPGTConfig
    benchmark = load_benchmark("davis")
    inputs = object.__new__(EntityInputs)
    inputs.benchmark, inputs.model_name = benchmark, "bindra"
    inputs.proteins = benchmark.frame.drop_duplicates("target_index").set_index("target_index").sequence.to_dict()
    inputs.drugs = benchmark.frame.drop_duplicates("drug_index").set_index("drug_index").smiles.to_dict()
    # Only lengths are used for batching; full frozen output arrays are irrelevant
    # because every member recomputes its trained final block from upstream states.
    inputs.residues = {key: torch.empty(len(sequence), 0) for key, sequence in inputs.proteins.items()}
    inputs.parts = torch.load("data/cache/manuscript/davis/ligand_parts.pt", map_location="cpu", weights_only=False)
    inputs.builder = LigandBatchBuilder.for_config(KPGTConfig.mini())
    inputs.upstream_windows = UpstreamWindowCache(session.manifest["upstream_cache"])
    torch.set_num_threads(4);torch.set_float32_matmul_precision("highest")
    configure_acceleration(session.manifest["benchmark_root"], session.device)
    records, predictions = [], []
    for index, member in enumerate(session.members):
        print(f"Verifying frozen Davis member {index+1}/3", flush=True)
        # Recreate the original scorer's requires_grad flags as well as weights:
        # compilation may specialize frozen parameters differently in bf16.
        from bindra.manuscript.benchmark_training import build_model
        payload = torch.load(member["path"], map_location="cpu", weights_only=False, mmap=True)
        model = build_model("bindra", payload["config"]["dropout"],
                            protein_last_initial=session.manifest["protein_last_initial"], architecture="wider192").to(session.device)
        model.load_state_dict(payload["model"], strict=True)
        del payload
        ids, values = predict(model, inputs, benchmark.test, session.device, 64)
        previous = pd.read_parquet(member["predictions"]).sort_values("pair_id")
        if not np.array_equal(ids, previous.pair_id):
            raise ValueError("frozen prediction identity/order mismatch")
        difference = float(np.max(np.abs(values-previous.predicted.to_numpy())))
        comparison = previous.copy()
        comparison["reproduced_predicted"] = values
        comparison["difference"] = values-previous.predicted.to_numpy()
        comparison.to_parquet(Path(root)/"verification"/f"seed-{member['seed']}-comparison.parquet", index=False)
        record = {"seed": member["seed"], "checkpoint_sha256": member["sha256"],
                  "n_pairs": len(ids), **bf16_reproduction(previous.predicted, values)}
        write_json(Path(root)/"verification"/f"seed-{member['seed']}.json", record)
        if not record["passed"]:
            raise ValueError(f"frozen Davis prediction gate failed: {record}")
        records.append(record);predictions.append(previous.predicted.to_numpy())
        del model
    frame = benchmark.frame.iloc[ids].copy()
    for index, values in enumerate(predictions):
        frame[f"member_{index+1}_pKd"] = values
    frame["predicted"] = np.stack(predictions).mean(0)
    frame.to_parquet(Path(root)/"verification"/"ensemble_test_predictions.parquet", index=False)
    metrics = regression_metrics(frame.label, frame.predicted, scale="pKd", threshold=7.)
    for grouping in ("target_id", "drug_id"):
        table = []
        for name, block in frame.groupby(grouping):
            table.append({grouping: name, **regression_metrics(block.label, block.predicted, scale="pKd", threshold=7.)})
        pd.json_normalize(table).to_csv(Path(root)/"verification"/f"per_{grouping}.csv", index=False)
    plateau = frame.at_detection_limit.to_numpy()
    metrics["detection_limit_analysis"] = {"n_at_limit": int(plateau.sum()), "n_non_limit": int((~plateau).sum()),
        "non_limit_metrics": regression_metrics(frame.label.to_numpy()[~plateau], frame.predicted.to_numpy()[~plateau], scale="pKd", threshold=7.),
        "limit_prediction_mean": float(frame.predicted.to_numpy()[plateau].mean()),
        "bound_violation_fraction": float((frame.predicted.to_numpy()[plateau] > 5).mean())}
    write_json(Path(root)/"verification"/"complete.json", {"members": records, "ensemble_metrics": metrics,
        "ensemble_sha256": session.checksum, "completed_at": timestamp(), "historically_untouched_test": False})
    return metrics


def prepare(root):
    from bindra.generation.ensemble_cohorts import prepare_cohort
    from bindra.manuscript.ensemble_cases import prepare_cases
    pair_path = prepare_cohort(Path(root)/"generator/cohort")
    cases = prepare_cases(root, Path(root)/"ensemble.json")
    return {"pair_path": str(pair_path), "fishing": cases}


def cache_features(session, root):
    from bindra.generation.ensemble_analog import EnsembleAnalogDataset, SEEDS
    from bindra.generation.ensemble_cohorts import select_queries
    from bindra.generation.analog import sequences
    from bindra.manuscript.protocol import load_benchmark
    import hashlib
    lookup = sequences()
    pairs = pd.read_parquet(Path(root)/"generator/cohort/analog_pairs.parquet")
    dataset=EnsembleAnalogDataset(pairs[pairs.partition.isin(['train','val'])],session,Path(root)/'generator/condition_cache',sequence_lookup=lookup)
    encodable=dataset.pairs
    pd.DataFrame(dataset.exclusions).to_parquet(Path(root)/'generator/graph_exclusions.parquet',index=False)
    write_json(Path(root)/'generator/graph_qc.json',{'source_pairs':len(pairs[pairs.partition.isin(['train','val'])]),
        'encodable_pairs':len(encodable),'counts':encodable.partition.value_counts().to_dict(),'excluded':len(dataset.exclusions)})
    requests = {(lookup[r.sequence_sha256], r.seed_smiles) for r in encodable.itertuples()}
    queries, selection = select_queries(pairs, set(load_benchmark("davis").frame.sequence))
    destination = Path(root)/"generator/queries.parquet"
    if destination.exists() and not pd.read_parquet(destination).equals(queries):
        raise ValueError("generator query identity changed")
    queries.to_parquet(destination, index=False)
    write_json(destination.with_name("query_selection.json"), selection)
    from bindra.manuscript.generator_support import prepare as prepare_support
    prepare_support(root)
    requests.update((lookup[r.sequence_sha256], r.seed_smiles) for r in queries.itertuples())
    # Fixed per-example shuffled targets avoid an ever-growing per-epoch cache.
    targets = dataset.training_targets
    from bindra.generation.ensemble_analog import shuffled_target
    for row in encodable.itertuples():
        other=shuffled_target(row.sequence_sha256,row.seed_smiles,targets)
        requests.add((lookup[other], row.seed_smiles))
    for row in queries.itertuples():
        requests.add((lookup[shuffled_target(row.sequence_sha256,row.seed_smiles,targets)],row.seed_smiles))
    session.precache_conditioning(requests, Path(root)/"generator/condition_cache")
    return {"contexts": len(requests), "n_queries": len(queries)}


def report(root):
    from bindra.manuscript.report import build_report
    build_report(root)
    from bindra.manuscript.ensemble_results import summarize_study
    return summarize_study(root)


def run(root=DEFAULT_ROOT, stage="all", device=None):
    root = Path(root);root.mkdir(parents=True, exist_ok=True)
    manifest = freeze_ensemble(root/"ensemble.json")
    write_json(root/"study_sources.json", {"benchmark_root": manifest["benchmark_root"],
        "ensemble_manifest": str(root/"ensemble.json"), "primary_model": "equal-weight three-model pKd ensemble",
        "external_DTA_models_run": False, "supporting_experiments_deferred": False})
    write_json(root/"execution_amendments.json", {"datasets": ["davis"], "benchmark_seeds": [20261001,20261002,20261003],
        "baseline_benchmark_seeds": [20261001], "supporting_experiments_deferred": False,
        "models_to_train": ["independent_analog_generator"], "affinity_training_scheduled": False})
    lock = root/"worker.lock"
    descriptor = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode());os.close(descriptor)
    path = root/"status.json"
    state = json.loads(path.read_text()) if path.exists() else {"steps": {}}
    state.update(state="running", pid=os.getpid(), primary_outcome="DTA prediction performance",
                 ensemble_sha256=manifest["sha256"], started_at=timestamp())
    state.pop('error',None);state.pop('finished_at',None)
    state.pop('paused_by_user',None);state.pop('paused_at',None)
    session = None
    def affinity():
        nonlocal session
        if session is None:
            session = BenchmarkEnsembleSession(root/"ensemble.json", device=device, cache_root=root/"cache")
            from bindra.runtime.device import describe_device
            write_json(root/'device.json',{'requested':str(device) if device is not None else 'auto',
                'selected':str(session.device),'description':describe_device(session.device),
                'CUDA_DEVICE_ORDER':os.environ.get('CUDA_DEVICE_ORDER'),'at':timestamp()})
        return session
    def verified():
        if not (root/"verification/complete.json").exists():
            raise ValueError("prediction reproduction gate must pass before downstream inference")
        if json.loads((root/"verification/complete.json").read_text())["ensemble_sha256"] != manifest["sha256"]:
            raise ValueError("verification belongs to a different ensemble")
    try:
        for name in STAGES:
            if stage not in ("all", name):
                continue
            if state["steps"].get(name, {}).get("state") == "complete":
                continue
            state["active_step"] = name
            state["steps"][name] = {"state": "running", "started_at": timestamp()}
            from bindra.manuscript.pipeline import archive_source
            state['steps'][name]['source_archive']=archive_source(root)
            write_json(path, state)
            print(f"BINDRA ensemble manuscript stage: {name}", flush=True)
            if name == "verify": result = verify_frozen_predictions(affinity(), root)
            elif name == "prepare": result = prepare(root)
            elif name == "exposure":
                from bindra.manuscript.ensemble_exposure import audit
                result = audit(root)
            elif name == "cache": verified();result = cache_features(affinity(), root)
            elif name in ("structures", "fishing"):
                verified()
                from bindra.manuscript import ensemble_cases
                result = getattr(ensemble_cases, "run_"+name)(affinity(), root)
            elif name == "generator":
                verified()
                from bindra.generation.ensemble_analog import run_study
                from bindra.manuscript.generator_schedule import resolve_root
                result = str(run_study(root/"generator/cohort/analog_pairs.parquet", affinity(),
                    out=resolve_root(root/'generator'),shared_root=root/'generator'))
            elif name == "docking":
                from bindra.manuscript.ensemble_docking import run_docking
                result = run_docking(root)
            else: result = str(report(root))
            state["steps"][name].update(state="complete", finished_at=timestamp())
            write_json(path, state)
        state.update(state="complete" if stage == "all" else "stage_complete", active_step=None, finished_at=timestamp())
    except BaseException as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}", finished_at=timestamp())
        if state.get("active_step"):
            state["steps"][state["active_step"]].update(state="failed", error=state["error"])
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        write_json(path, state);lock.unlink(missing_ok=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run(args.root, args.stage, args.device)


if __name__ == "__main__":
    main()
