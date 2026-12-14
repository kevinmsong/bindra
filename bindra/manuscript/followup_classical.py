"""Validation-selected local classical DTA controls (never external DTA models).

``run_classical(frame, assignments, out, scale, canonical_full_refit=False)``
accepts one row per observation (unique ``pair_id``), molecular ``smiles``, exact
protein ``sequence``, and numerical ``label``. Assignments contain ``pair_id`` and
``partition`` in train/val/cal/test/quarantine, with optional ``full_train`` for
canonical warm refits. Pass ``columns`` to rename the four frame columns.

Fixed descriptors are ECFP4/Morgan-2048 binary bits + AAC20 + ordered DPC400.
No learned protein/ligand model is used. The feature cache contains no labels.
Ridge scaling is fitted on the applicable supervised training rows only.
Six Ridge alphas and six random-forest configurations are selected on validation
MSE, never calibration/test. RF tuning uses the mean over all three seeds.
Ridge is deterministic: one final model, explicitly not three independent seeds.

Callers enforce the predecessor-study execution gate before starting these fits.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


FEATURE_SCHEMA = "bindra-classical-ecfp2048-r2-aac20-dpc400-v1"
RUN_SCHEMA = "bindra-followup-classical-v1"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
N_FEATURES = 2048 + 20 + 400
SEEDS = (20261001, 20261002, 20261003)
RIDGE_CONFIGS = tuple({"alpha": alpha} for alpha in (.1, 1., 10., 100., 1000., 10000.))
RF_CONFIGS = tuple({"n_estimators": 300, "max_features": features,
                    "min_samples_leaf": leaf}
                   for features in ("sqrt", .25, .5) for leaf in (1, 3))
PARTITIONS = {"train", "val", "cal", "test", "quarantine"}


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_value, allow_nan=False),
                         encoding="utf-8")
    os.replace(temporary, path)


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_rows(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(list(row), ensure_ascii=True, separators=(",", ":"),
                                 default=_json_value).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def sequence_features(sequence: str) -> np.ndarray:
    """AAC20/DPC400, ordered alphabet above; unknown residues contribute zero.

    Denominators are full length and full adjacent-pair count, respectively,
    so unknown residues do not inflate canonical amino-acid frequencies.
    """
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("sequence must be a nonempty string")
    indices = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    sequence = sequence.upper()
    output = np.zeros(420, dtype=np.float32)
    codes = [indices.get(aa, -1) for aa in sequence]
    for code in codes:
        if code >= 0:
            output[code] += 1 / len(codes)
    if len(codes) > 1:
        for left, right in zip(codes[:-1], codes[1:]):
            if left >= 0 and right >= 0:
                output[20 + 20 * left + right] += 1 / (len(codes) - 1)
    return output


def molecule_features(smiles: str) -> np.ndarray:
    """Fixed Morgan radius2/2048 binary bits; invalid molecules are not imputed."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"invalid or empty SMILES in classical feature cache: {smiles!r}")
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
    output = np.zeros(2048, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, output)
    return output


def feature_cache(frame: pd.DataFrame, out: Path | str) -> tuple[np.ndarray, dict]:
    """Immutable row-ordered NPY memmap; content identity excludes labels.

    ``frame`` must use canonical names pair_id/smiles/sequence. A complete marker
    is written only after all rows and their file checksum are flushed.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    feature_inputs = frame[["pair_id", "smiles", "sequence"]]
    expected = {"schema": FEATURE_SCHEMA, "rows": len(frame), "features": N_FEATURES,
                "ordered_inputs_sha256": _digest_rows(feature_inputs.itertuples(index=False,
                                                                                  name=None)),
                "rdkit": rdBase.rdkitVersion, "dtype": "float32",
                "aac_alphabet": AMINO_ACIDS,
                "unknown_residue_policy": "zero numerator; full-length denominators"}
    manifest_file, array_file = out / "complete.json", out / "features.npy"
    if manifest_file.exists():
        previous = json.loads(manifest_file.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in expected.items()):
            raise ValueError("classical feature cache input/schema mismatch; choose a new versioned directory")
        if not array_file.exists() or _sha_file(array_file) != previous["features_sha256"]:
            raise ValueError("classical feature cache checksum mismatch")
        features = np.load(array_file, mmap_mode="r")
        if features.shape != (len(frame), N_FEATURES):
            raise ValueError("classical feature array shape mismatch")
        return features, previous
    # Incomplete caches may be safely rebuilt: no complete marker advertised them.
    features = np.lib.format.open_memmap(array_file, mode="w+", dtype=np.float32,
                                         shape=(len(frame), N_FEATURES))
    molecule_cache, protein_cache = {}, {}
    for i, (smiles, sequence) in enumerate(frame[["smiles", "sequence"]].itertuples(
            index=False, name=None)):
        if smiles not in molecule_cache:
            molecule_cache[smiles] = molecule_features(smiles).astype(np.uint8)
        if sequence not in protein_cache:
            protein_cache[sequence] = sequence_features(sequence)
        features[i, :2048] = molecule_cache[smiles]
        features[i, 2048:] = protein_cache[sequence]
    features.flush()
    del features
    expected.update(features_sha256=_sha_file(array_file), unique_smiles=len(molecule_cache),
                    unique_sequences=len(protein_cache))
    _write_json(manifest_file, expected)
    return np.load(array_file, mmap_mode="r"), expected


def _prepare(frame: pd.DataFrame, assignments: pd.DataFrame,
             columns: Mapping[str, str] | None) -> pd.DataFrame:
    column_map = {name: name for name in ("pair_id", "smiles", "sequence", "label")}
    column_map.update(columns or {})
    renamed = frame.rename(columns={source: name for name, source in column_map.items()})
    data = renamed[["pair_id", "smiles", "sequence", "label"]].copy()
    assignment = assignments.copy()
    for table in (data, assignment):
        if table["pair_id"].isna().any():
            raise ValueError("pair_id must never be missing")
        table["pair_id"] = table["pair_id"].astype(str)
        if table["pair_id"].duplicated().any():
            raise ValueError("pair_id must identify each observation uniquely")
    if set(data.pair_id) != set(assignment.pair_id):
        raise ValueError("assignments must match frame pair_ids exactly")
    if not set(assignment.partition).issubset(PARTITIONS):
        raise ValueError(f"unknown partition; expected {sorted(PARTITIONS)}")
    data = data.merge(assignment[["pair_id", "partition"] +
                                 (["full_train"] if "full_train" in assignment else [])],
                      on="pair_id", how="left", validate="one_to_one", sort=False)
    data["label"] = pd.to_numeric(data.label, errors="raise")
    if not np.isfinite(data.loc[data.partition != "quarantine", "label"]).all():
        raise ValueError("eligible regression labels must be finite")
    if not any(data.partition == "train") or not any(data.partition == "val"):
        raise ValueError("classical tuning requires nonempty train and val partitions")
    return data


def _fit(method: str, params: dict, seed: int | None, x: np.ndarray, y: np.ndarray,
         *, n_jobs: int) -> dict:
    if method == "ridge":
        # Copy avoids rewriting immutable shared memmaps; fit only supervised x.
        scaler = StandardScaler(with_mean=False)
        scaled = scaler.fit_transform(x)
        estimator = Ridge(**params, solver="lsqr", tol=1e-5)
        estimator.fit(scaled, y)
    else:
        scaler = None
        estimator = RandomForestRegressor(**params, random_state=seed, n_jobs=n_jobs)
        estimator.fit(x, y)
    return {"estimator": estimator, "scaler": scaler}


def _predict(model: dict, x: np.ndarray, *, chunk: int = 8192) -> np.ndarray:
    prediction = []
    for start in range(0, len(x), chunk):
        part = x[start:start + chunk]
        if model["scaler"] is not None:
            part = model["scaler"].transform(part)
        prediction.append(np.asarray(model["estimator"].predict(part), dtype=np.float64))
    return np.concatenate(prediction) if prediction else np.empty(0, dtype=np.float64)


def run_classical(frame: pd.DataFrame, assignments: pd.DataFrame, out: Path | str,
                  scale: str, canonical_full_refit: bool = False, *,
                  columns: Mapping[str, str] | None = None,
                  seeds: Sequence[int] = SEEDS, n_jobs: int = 4,
                  ridge_configs: Sequence[dict] = RIDGE_CONFIGS,
                  rf_configs: Sequence[dict] = RF_CONFIGS) -> dict:
    """Fit/resume validation-only controls; export checkpoints and all predictions.

    Parameter overrides allow small CPU test fixtures; manifests record them.
    Final full-pool refits use ``full_train`` when provided, otherwise train+val.
    Calibration/test/quarantine rows are forbidden in supervised full refits.
    Validation selection predictions are stored separately from final refits.
    """
    if scale not in ("pKd", "KIBA_score"):
        raise ValueError("classical score scale must be pKd or KIBA_score")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a nonempty unique sequence")
    if n_jobs < 1 or not ridge_configs or not rf_configs:
        raise ValueError("n_jobs/configuration lists must be positive/nonempty")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = _prepare(frame, assignments, columns)
    features, cache_manifest = feature_cache(data, out / "feature_cache")
    train = np.flatnonzero(data.partition.eq("train"))
    val = np.flatnonzero(data.partition.eq("val"))
    final_train = train
    if canonical_full_refit:
        if "full_train" in data:
            if data.full_train.isna().any() or not all(isinstance(x, (bool, np.bool_))
                                                        for x in data.full_train):
                raise ValueError("full_train must contain explicit booleans")
            final_train = np.flatnonzero(data.full_train.to_numpy(dtype=bool))
        else:
            final_train = np.flatnonzero(data.partition.isin(["train", "val"]))
        if len(final_train) == 0 or not set(data.iloc[final_train].partition).issubset({"train", "val"}):
            raise ValueError("full refit cannot use calibration, test or quarantined observations")
        if not set(train).issubset(set(final_train)):
            raise ValueError("full refit must retain all training observations")
    labels = data.label.to_numpy(dtype=np.float64)
    manifest = {
        "schema": RUN_SCHEMA, "feature_schema": FEATURE_SCHEMA, "label_scale": scale,
        "features_inputs_sha256": cache_manifest["ordered_inputs_sha256"],
        "supervision_sha256": _digest_rows(data[["pair_id", "partition", "label"]].itertuples(
            index=False, name=None)),
        "final_train_pair_ids_sha256": _digest_rows((x,) for x in data.iloc[final_train].pair_id),
        "canonical_full_refit": canonical_full_refit,
        "seeds": list(seeds), "ridge_configs": list(ridge_configs), "rf_configs": list(rf_configs),
        "sklearn": sklearn.__version__, "n_jobs": n_jobs,
        "implementation_sha256": _sha_file(Path(__file__)),
        "selection_metric": "mean validation MSE over RF seeds; deterministic Ridge once",
        "ridge_scaling": "StandardScaler(with_mean=False), fitted only supervised training rows",
        "ridge_seed_policy": "deterministic once; no fabricated independent seeds",
    }
    manifest_file = out / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("classical run manifest mismatch; choose a new versioned directory")
    _write_json(manifest_file, manifest)
    complete = out / "complete.json"
    if complete.exists():
        result = json.loads(complete.read_text())
        for rel, digest in result["artifact_sha256"].items():
            if not (out / rel).exists() or _sha_file(out / rel) != digest:
                raise ValueError(f"completed classical artifact checksum mismatch: {rel}")
        return result
    start = time.monotonic()
    history, predictions, selections = [], [], {}
    x_train, y_train, x_val = features[train], labels[train], features[val]
    for method, configs, method_seeds in (("ridge", ridge_configs, (None,)),
                                           ("random_forest", rf_configs, tuple(seeds))):
        for number, params in enumerate(configs):
            for seed in method_seeds:
                directory = out / "tuning" / method / f"config-{number:03d}" / str(seed)
                directory.mkdir(parents=True, exist_ok=True)
                marker, prediction_file = directory / "complete.json", directory / "validation.parquet"
                if marker.exists():
                    record = json.loads(marker.read_text())
                    if _sha_file(prediction_file) != record["prediction_sha256"]:
                        raise ValueError("classical tuning prediction checksum mismatch")
                else:
                    fit_start = time.monotonic()
                    fitted = _fit(method, dict(params), seed, x_train, y_train, n_jobs=n_jobs)
                    values = _predict(fitted, x_val)
                    pd.DataFrame({"pair_id": data.iloc[val].pair_id.to_numpy(),
                                  "prediction": values, "label_scale": scale,
                                  "partition": "val"}).to_parquet(prediction_file, index=False)
                    record = {"method": method, "configuration": number, "seed": seed,
                              "parameters": dict(params), "validation_mse": float(np.mean(
                                  (values - labels[val]) ** 2)),
                              "seconds": time.monotonic() - fit_start,
                              "prediction_sha256": _sha_file(prediction_file)}
                    _write_json(marker, record)
                history.append(record)
        method_history = pd.DataFrame([r for r in history if r["method"] == method])
        means = method_history.groupby("configuration", sort=True).validation_mse.mean()
        selected = int(means.idxmin())  # deterministic first configuration on ties.
        selections[method] = {"configuration": selected, "parameters": dict(configs[selected]),
                              "mean_validation_mse": float(means.loc[selected])}
        for seed in method_seeds:
            directory = out / "models" / method / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            model_file = directory / "model.joblib"
            prediction_file, final_marker = directory / "predictions.parquet", directory / "complete.json"
            if final_marker.exists():
                checkpoint = json.loads(final_marker.read_text())
                if _sha_file(model_file) != checkpoint["model_sha256"] or _sha_file(
                        prediction_file) != checkpoint["predictions_sha256"]:
                    raise ValueError("classical final model checkpoint checksum mismatch")
                result = pd.read_parquet(prediction_file)
            else:
                fitted = _fit(method, dict(configs[selected]), seed,
                              features[final_train], labels[final_train], n_jobs=n_jobs)
                joblib.dump({**fitted, "feature_schema": FEATURE_SCHEMA, "label_scale": scale,
                             "training_pair_ids_sha256": manifest["final_train_pair_ids_sha256"],
                             "seed": seed, "parameters": dict(configs[selected])}, model_file)
                result = data[["pair_id", "partition", "label"]].copy()
                result["prediction"] = _predict(fitted, features)
                result["method"], result["seed"] = method, seed
                result["label_scale"] = scale
                result["supervised_training_row"] = np.isin(np.arange(len(data)), final_train)
                result["validation_eligible_for_ensemble_weights"] = (
                    result.partition.eq("val") & ~result.supervised_training_row)
                result["calibration_eligible"] = result.partition.eq("cal") & ~result.supervised_training_row
                result.to_parquet(prediction_file, index=False)
                _write_json(final_marker, {"model_sha256": _sha_file(model_file),
                                          "predictions_sha256": _sha_file(prediction_file)})
            predictions.append(result)
    # An ensemble is meaningful for the three independent RF fits only.
    all_predictions = pd.concat(predictions, ignore_index=True)
    forest = all_predictions[all_predictions.method.eq("random_forest")]
    rf_ensemble = forest.groupby("pair_id", sort=False).prediction.agg(["mean", "std"]).reset_index()
    rf_ensemble.columns = ["pair_id", "prediction", "member_disagreement"]
    rf_ensemble = data[["pair_id", "partition", "label"]].merge(rf_ensemble, on="pair_id",
                                                                  validate="one_to_one", sort=False)
    rf_ensemble["label_scale"] = scale
    rf_ensemble["supervised_training_row"] = np.isin(np.arange(len(data)), final_train)
    rf_ensemble["validation_eligible_for_ensemble_weights"] = (
        rf_ensemble.partition.eq("val") & ~rf_ensemble.supervised_training_row)
    rf_ensemble["calibration_eligible"] = (
        rf_ensemble.partition.eq("cal") & ~rf_ensemble.supervised_training_row)
    rf_ensemble.to_parquet(out / "random_forest_ensemble_predictions.parquet", index=False)
    all_predictions.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(history).drop(columns=["prediction_sha256"]).to_json(out / "tuning_history.json",
                                                                     orient="records", indent=2)
    pd.DataFrame(history).drop(columns=["parameters", "prediction_sha256"]).to_csv(
        out / "tuning_history.csv", index=False)
    _write_json(out / "selection.json", selections)
    final_counts = {"train": len(train), "validation": len(val), "final_supervised": len(final_train),
                    "calibration": int(data.partition.eq("cal").sum()),
                    "test": int(data.partition.eq("test").sum())}
    artifacts = [out / "predictions.parquet", out / "random_forest_ensemble_predictions.parquet",
                 out / "selection.json", out / "tuning_history.json", out / "tuning_history.csv"]
    artifacts += list((out / "models").rglob("*.joblib"))
    artifacts += list((out / "models").rglob("predictions.parquet"))
    summary = {"schema": RUN_SCHEMA, "state": "complete", "label_scale": scale,
               "selection": selections, "counts": final_counts,
               "ridge_final_fits": 1, "random_forest_final_fits": len(seeds),
               "seconds": time.monotonic() - start,
               "artifact_sha256": {str(path.relative_to(out)): _sha_file(path) for path in artifacts}}
    _write_json(complete, summary)
    return summary


__all__ = ["FEATURE_SCHEMA", "N_FEATURES", "RIDGE_CONFIGS", "RF_CONFIGS", "SEEDS",
           "sequence_features", "molecule_features", "feature_cache", "run_classical"]
