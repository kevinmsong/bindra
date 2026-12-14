"""Official benchmark indexing, scale-aware metrics, and locked study policy."""
from __future__ import annotations
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256, write_json
from bindra.eval.metrics import _concordance_index

SEEDS = (20261001, 20261002, 20261003)
BENCHMARK_SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005)
TUNING = tuple({"learning_rate": lr, "dropout": dropout} for lr in (1e-4, 3e-4, 1e-3) for dropout in (0.1, 0.3))

def study_amendments(root):
    path = Path(root) / "execution_amendments.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def benchmark_datasets(root):
    datasets = tuple(study_amendments(root).get("datasets", ["davis"]))
    if datasets != ("davis",):
        raise ValueError("the active study is Davis-only; other datasets are excluded")
    return datasets


def benchmark_seeds(root):
    seeds = tuple(study_amendments(root).get("benchmark_seeds", BENCHMARK_SEEDS))
    if len(seeds) not in (3,5) or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("benchmark evaluation requires three or five distinct nonnegative integer seeds")
    return seeds


def baseline_benchmark_seeds(root):
    """Declared initial refits, independent of the final seed-budget amendment."""
    seeds = tuple(study_amendments(root).get("baseline_benchmark_seeds", benchmark_seeds(root)))
    if len(seeds) not in (1, 3, 5) or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("initial benchmark requires one, three or five distinct nonnegative integer seeds")
    if not set(seeds).issubset(benchmark_seeds(root)):
        raise ValueError("initial benchmark seeds must belong to the declared benchmark seed set")
    return seeds


def benchmark_configurations(root):
    """Original configuration IDs remain stable when a trial is discontinued."""
    ids=tuple(study_amendments(root).get('initial_configuration_ids',range(1,len(TUNING)+1)))
    if not ids or len(set(ids))!=len(ids) or any(type(i) is not int or i not in range(1,len(TUNING)+1) for i in ids):
        raise ValueError('invalid initial configuration IDs')
    return ids


def screening_candidate_ids(root,candidates):
    """Apply a user-declared inclusive cutoff without changing frozen settings."""
    ids=tuple(c['id'] for c in candidates)
    cutoff=study_amendments(root).get('optimization',{}).get('screening_stop_after_candidate')
    if cutoff is None:return ids
    if cutoff not in ids:raise ValueError('screening cutoff must name a frozen candidate')
    return ids[:ids.index(cutoff)+1]


def confirmation_candidate_count(root,original_limit=8):
    """Reduce confirmation by screening rank without regenerating promotion."""
    count=study_amendments(root).get('optimization',{}).get('confirmation_candidate_count',original_limit)
    if type(count) is not int or not 1<=count<=original_limit:
        raise ValueError('confirmation count must be within the original promotion budget')
    return count


def confirmation_fold_ids(root,original_folds=(0,1,2,3,4)):
    """Use a fixed prefix of official validation folds, never the best folds."""
    folds=tuple(study_amendments(root).get('optimization',{}).get('confirmation_folds',original_folds))
    if len(folds) not in (3,5) or any(type(f) is not int for f in folds) or folds!=tuple(original_folds)[:len(folds)]:
        raise ValueError('confirmation requires the first three or all five declared folds')
    return folds

def benchmark_models(root):
    """Apply recorded execution amendments without changing the original protocol."""
    path = Path(root) / "execution_amendments.json"
    models = json.loads(path.read_text(encoding="utf-8")).get("models_to_train", ["bindra"]) if path.exists() else ["bindra"]
    if not models or len(models) != len(set(models)) or set(models) - {"bindra", "bindra_global"}:
        raise ValueError("invalid active benchmark models in execution amendments")
    return tuple(models)

def benchmark_stages(root):
    return tuple(f"{dataset}_{'global' if model == 'bindra_global' else 'bindra'}"
        for dataset in benchmark_datasets(root) for model in benchmark_models(root))

@dataclass
class Benchmark:
    name: str
    frame: pd.DataFrame
    folds: tuple[np.ndarray, ...]
    test: np.ndarray
    manifest: dict

    @property
    def train(self):
        return np.concatenate(self.folds)

    def inner(self, fold):
        if fold not in range(5):
            raise ValueError("validation fold must be 0..4")
        train = np.concatenate([x for i, x in enumerate(self.folds) if i != fold])
        val = self.folds[fold]
        assert not set(train) & set(val)
        assert not (set(train) | set(val)) & set(self.test)
        return train, val

def load_benchmark(name, root="data/external"):
    if name not in ("davis", "kiba"):
        raise ValueError("dataset must be davis or kiba")
    root = Path(root) / name
    paths = [root / f for f in ("Y", "ligands_can.txt", "proteins.txt", "folds/train_fold_setting1.txt", "folds/test_fold_setting1.txt")]
    with paths[0].open("rb") as f:
        y = np.asarray(pickle.load(f, encoding="latin1"), dtype=np.float64)
    drugs, proteins = json.loads(paths[1].read_text()), json.loads(paths[2].read_text())
    if y.shape != (len(drugs), len(proteins)):
        raise ValueError("affinity matrix does not match ordered entities")
    rows, cols = np.where(np.isfinite(y))  # Published indexing is over observed cells, not the dense matrix.
    labels = 9 - np.log10(y[rows, cols]) if name == "davis" else y[rows, cols]
    if not np.isfinite(labels).all():
        raise ValueError("invalid benchmark values")
    folds = tuple(np.asarray(x, dtype=np.int64) for x in json.loads(paths[3].read_text()))
    test = np.asarray(json.loads(paths[4].read_text()), dtype=np.int64)
    ids = np.concatenate((*folds, test))
    if len(folds) != 5 or len(ids) != len(labels) or not np.array_equal(np.sort(ids), np.arange(len(labels))):
        raise ValueError("fold files must be a disjoint exhaustive partition of observed cells")
    frame = pd.DataFrame({"pair_id": np.arange(len(labels)), "drug_index": rows, "target_index": cols,
        "drug_id": np.asarray(list(drugs))[rows], "target_id": np.asarray(list(proteins))[cols],
        "smiles": np.asarray(list(drugs.values()))[rows], "sequence": np.asarray(list(proteins.values()))[cols],
        "label": labels, "at_detection_limit": y[rows, cols] == 10000 if name == "davis" else False})
    manifest = {"dataset": name, "scale": "pKd" if name == "davis" else "KIBA_score",
        "unique_target_ids":len(proteins),"unique_target_sequences":len(set(proteins.values())),
        "sequence_duplicates_retained":"preserve published entity order and folds; identical construct strings can occur under multiple target IDs",
        "observations": len(frame), "test_size": len(test), "fold_sizes": [len(x) for x in folds],
        "indexing": "np.where(isfinite(Y)) in row-major order; preserve JSON entity insertion order",
        "source": "https://github.com/hkmztrk/DeepDTA/tree/master/data",
        "files": {str(p): sha256(p) for p in paths}, "classification_threshold": 7.0 if name == "davis" else 12.1,
        "threshold_operator": ">=", "pr_metrics": ["average_precision", "trapezoidal_pr_auc"],
        "pr_note": "AP and trapezoidal PR AUC are distinct; neither is silently substituted for historical auc.jar integration."}
    return Benchmark(name, frame, folds, test, manifest)

def regression_metrics(y, p, *, scale, threshold=None, magnitude=True):
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import average_precision_score, precision_recall_curve, auc
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("metrics require nonempty matching finite arrays")
    out = {"n": len(y), "scale": scale, "concordance_index": _concordance_index(y, p)}
    out["pearson"] = float(pearsonr(y, p).statistic) if np.std(y) and np.std(p) else None
    out["spearman"] = float(spearmanr(y, p).statistic) if np.std(y) and np.std(p) else None
    if magnitude:
        out.update(mse=float(np.mean((y-p)**2)), rmse=float(np.sqrt(np.mean((y-p)**2))), mae=float(np.mean(abs(y-p))))
        sst, p2 = float(np.sum((y-y.mean())**2)), float(np.sum(p*p))
        r2 = out["pearson"]**2 if out["pearson"] is not None else None
        r02 = 1 - float(np.sum((y - p * (y @ p / p2))**2)) / sst if sst and p2 else None
        out["rm2_deepdta"] = float(r2 * (1-np.sqrt(abs(r2*r2-r02*r02)))) if r2 is not None and r02 is not None else None
        out["rm2_conventional"] = float(r2 * (1-np.sqrt(abs(r2-r02)))) if r2 is not None and r02 is not None else None
        out["rm2_note"] = "Both definitions exported. rm2_deepdta matches official emetrics.py; conventional uses abs(r²-r0²)."
    if threshold is not None:
        labels = y >= threshold
        out.update(threshold=threshold, threshold_operator=">=", prevalence=float(labels.mean()))
        if labels.any() and not labels.all():
            precision, recall, _ = precision_recall_curve(labels, p)
            out["average_precision"] = float(average_precision_score(labels, p))
            out["trapezoidal_pr_auc"] = float(auc(recall, precision))
        else:
            out.update(average_precision=None, trapezoidal_pr_auc=None)
    return {k: None if isinstance(v, float) and not np.isfinite(v) else v for k,v in out.items()}

def prepare(out="runs/manuscript"):
    out = Path(out)
    policy = {"schema": "bindra-manuscript-v1", "platform": "Binding INference Design Retrieval and Attention", "primary_outcome": "DTA prediction",
        "datasets": list(benchmark_datasets(out)), "primary_metrics": {"davis": "MSE"},
        "required_secondary_metrics": ["comparable-pair concordance_index", "MAE", "Pearson", "Spearman", "rm2", "PR metrics"],
        "literature_cutoff": "2026-10-12", "training_seeds": benchmark_seeds(out),
        "tuning_configurations": TUNING, "selection": "five-fold mean validation MSE; test never selects checkpoints",
        "final_duration": "median best validation epoch, rounded up; retrain on all five training folds",
        "maximum_epochs": 200, "patience": 20,
        "historical_original_checkpoint": {"path":"runs/random_pair-v2/best.pt","role":"historical artifact; excluded from comparison tracks",
            "sha256":sha256("runs/random_pair-v2/best.pt") if Path("runs/random_pair-v2/best.pt").exists() else None},
        "tracks": ["fresh_supervised_benchmark", "clean_companion_reserved_series"],
        "core_models": ["bindra"],
        "literature_comparison": "author-reported benchmarks; no literature baseline reruns",
        "generator": {"arms": ["structured", "global", "uniform", "shuffled", "seed_only", "target_shuffled"],
            "queries": 50, "samples_per_query": 100, "max_atoms": 64, "timesteps": 500},
        "structural": {"max_complexes": 30, "max_per_target": 3, "minimum_target_groups": 10,
            "resolution_max": 2.5, "contact_distance": 4.0, "sensitivity_distances": [3.5, 5.0]},
        "prior_test_exposure": "Public benchmark transfer reports already exist; these tests are not historically untouched."}
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(policy)):
        raise ValueError("refusing to overwrite an existing protocol; use a new study directory")
    write_json(path, policy)
    for name in benchmark_datasets(out):
        benchmark = load_benchmark(name)
        write_json(out / name / "manifest.json", benchmark.manifest)
        benchmark.frame.to_parquet(out / name / "pairs.parquet", index=False)
    return policy
