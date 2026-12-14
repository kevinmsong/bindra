"""CPU-only data and leakage-audited partitions for the controlled follow-up.

This module deliberately does not import affinity models or alter the active
ensemble study. Official warm-test indices are preserved; the other protocols
are new, supervised-entity partitions, not claims of unseen pretraining data.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from bindra.manuscript.artifacts import sha256, write_json

SCHEMA = "bindra-controlled-followup-data-v1"
PARTITIONS = ("train", "val", "cal", "test")
PROTOCOLS = ("warm", "cold_drug", "cold_protein", "cold_both", "scaffold")
FRACTIONS = (.7, .1, .1, .1)
DEFAULT_SEED = 20261018


def digest(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _frame_hash(frame):
    """Row-order-independent identity over every canonical value."""
    table = frame.sort_values("pair_id").reindex(sorted(frame.columns), axis=1)
    return hashlib.sha256(table.to_json(orient="records", double_precision=15).encode()).hexdigest()


def _source_files(paths):
    return {str(p): sha256(p) for p in paths}


def chemical_keys(smiles):
    """Reuse curated normalization; retain failed official molecules explicitly.

    Failed multicomponent standardization never invents a parent identity. Such
    official rows stay in the published warm benchmark and are quarantined from
    chemical-identity/scaffold protocols. Parent normalization is the existing
    InChI connectivity policy, not a new tautomer-enumeration claim.
    """
    from bindra.data.bindingdb.standardize import standardize_smiles
    records = []
    for value in sorted(set(smiles)):
        item = standardize_smiles(value)
        records.append({"smiles": value, "standardized_smiles": item.standardized_smiles,
                        "identity_key": item.identity_key, "leakage_key": item.leakage_key,
                        "scaffold_key": item.scaffold_key, "scaffold_kind": item.scaffold_kind,
                        "standardization_status": item.status})
    return pd.DataFrame(records)


def _load_bindingdb(processed):
    processed = Path(processed)
    paths = sorted((processed / "observations").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no curated observations in {processed}")
    # Read Kd only, but retain every provenance/assay field from the curated table.
    source = pd.concat([pd.read_parquet(p, filters=[("endpoint", "==", "Kd")]) for p in paths], ignore_index=True)
    required = {"observation_id", "is_exact", "is_censored", "primary_regression_eligible",
                "p_value", "sequence_sha256", "identity_key", "replicate_group_id"}
    if not required.issubset(source):
        raise ValueError(f"BindingDB source missing {sorted(required - set(source))}")
    reasons = []
    for row in source.itertuples():
        reason = []
        exact = bool(row.is_exact) if pd.notna(row.is_exact) else False
        censored = bool(row.is_censored) if pd.notna(row.is_censored) else False
        eligible_flag = bool(row.primary_regression_eligible) if pd.notna(row.primary_regression_eligible) else False
        if not exact or censored: reason.append("nonexact_or_censored")
        if not eligible_flag: reason.append("not_primary_regression_eligible")
        if not np.isfinite(row.p_value): reason.append("nonfinite_label")
        if pd.isna(row.identity_key) or pd.isna(row.sequence_sha256): reason.append("unmapped_entity")
        reasons.append(";".join(reason))
    source["followup_exclusion_reason"] = reasons
    excluded = source[source.followup_exclusion_reason.ne("")].copy()
    eligible = source[source.followup_exclusion_reason.eq("")].copy()
    if eligible.replicate_group_id.isna().any():
        raise ValueError("exact eligible BindingDB measurement lacks replicate group")
    # Same-assay-group replicates contribute once. Cross-source/assay groups
    # remain distinct, with the same molecular pair kept together by every split.
    eligible = eligible.sort_values("observation_id")
    grouped = eligible.groupby("replicate_group_id", sort=True)
    for column in ("identity_key", "sequence_sha256", "endpoint", "comparability_group_id"):
        if column in eligible and (grouped[column].nunique(dropna=False) > 1).any():
            raise ValueError(f"curated replicate group mixes {column}")
    frame = grouped.first().reset_index()
    frame["label"] = frame.replicate_group_id.map(grouped.p_value.median())
    frame["n_exact_source_measurements"] = frame.replicate_group_id.map(grouped.size()).astype(int)
    frame["source_observation_ids"] = frame.replicate_group_id.map(grouped.observation_id.agg(lambda x: json.dumps(sorted(x))))
    frame["pair_id"] = "bindingdb:" + frame.replicate_group_id.astype(str)
    lig_paths = sorted((processed / "ligands").glob("*.parquet"))
    ligands = pd.concat([pd.read_parquet(p, columns=["identity_key", "standardized_smiles", "status"])
                         for p in lig_paths], ignore_index=True)
    ligands = ligands[ligands.status.eq("OK")].drop_duplicates("identity_key")
    sequences_path = processed / "sequences_raw.parquet"
    sequences = pd.read_parquet(sequences_path, columns=["sequence_sha256", "sequence"])
    sequences = sequences.drop_duplicates("sequence_sha256")
    frame = frame.merge(ligands[["identity_key", "standardized_smiles"]], on="identity_key", how="left", validate="many_to_one")
    frame = frame.merge(sequences, on="sequence_sha256", how="left", validate="many_to_one")
    missing = frame.standardized_smiles.isna() | frame.sequence.isna()
    if missing.any():
        raise ValueError("regression-eligible curated Kd rows lack ligand/sequence mappings")
    frame["smiles"] = frame.standardized_smiles
    frame["standardization_status"] = "OK"
    frame["scale"], frame["dataset"], frame["endpoint"] = "pKd", "bindingdb", "Kd"
    frame["at_detection_limit"] = False  # No single shared BindingDB detection limit.
    source_paths = [*paths, *lig_paths, sequences_path]
    for name in ("profile.json", "qc_report.json", "standardization_report.json"):
        if (processed / name).exists(): source_paths.append(processed / name)
    frame.attrs["source_manifest"] = {
        "dataset": "bindingdb", "scale": "pKd", "source_files": _source_files(source_paths),
        "source_Kd_rows": len(source), "eligible_exact_Kd_rows": len(eligible), "regression_rows": len(frame),
        "excluded_Kd_rows": len(excluded), "other_endpoints": "excluded from affinity training; original sources preserved",
        "replicates": "median of exact eligible measurements within curated replicate_group_id; retain independent assay/source groups",
        "assay_scope": "curated comparability groups are metadata proxies, not source-verified experimental assay identity",
        "normalization": "reuse curated identity and InChI parent connectivity keys; residual keto-enol tautomer limitation retained"}
    frame.attrs["exclusions"] = excluded
    frame.attrs["measurements"] = source
    return frame


def load_dataset(name, *, processed="data/processed/202610", external="data/external"):
    """Return canonical rows, with source manifests/exclusions in ``attrs``.

    ``pair_id`` is always a stable string. Official integer indices remain in
    ``official_pair_index``; numeric labels retain their dataset-specific scale.
    """
    name = name.lower()
    if name == "bindingdb":
        frame = _load_bindingdb(processed)
    elif name in ("davis", "kiba"):
        from bindra.manuscript.protocol import load_benchmark
        benchmark = load_benchmark(name, root=external)
        frame = benchmark.frame.copy()
        frame["official_pair_index"] = frame.pair_id.astype(np.int64)
        frame["pair_id"] = name + ":" + frame.pair_id.astype(str)
        frame["scale"] = benchmark.manifest["scale"]
        frame["dataset"], frame["endpoint"] = name, "Kd" if name == "davis" else "KIBA"
        frame["sequence_sha256"] = frame.sequence.map(digest)
        frame["official_fold"] = -1
        for i, positions in enumerate(benchmark.folds): frame.loc[positions, "official_fold"] = i
        frame["official_test"] = frame.official_pair_index.isin(benchmark.test)
        frame = frame.merge(chemical_keys(frame.smiles), on="smiles", how="left", sort=False, validate="many_to_one")
        frame.attrs["source_manifest"] = {**benchmark.manifest, "source_files": benchmark.manifest["files"],
            "official_test_pair_ids": [f"{name}:{int(x)}" for x in benchmark.test],
            "normalization": "official SMILES retained; curated standardization keys attached; unmapped chemistry quarantined only from chemical-cold protocols"}
        frame.attrs["exclusions"] = pd.DataFrame(columns=["pair_id", "followup_exclusion_reason"])
    else:
        raise ValueError("dataset must be davis, kiba, or bindingdb")
    validate_frame(frame)
    return frame


def validate_frame(frame):
    required = {"pair_id", "smiles", "sequence", "label", "scale", "dataset", "endpoint",
                "identity_key", "leakage_key", "scaffold_key"}
    if not required.issubset(frame): raise ValueError(f"missing canonical columns: {sorted(required-set(frame))}")
    if frame.empty or frame.pair_id.duplicated().any(): raise ValueError("canonical pair IDs must be nonempty and unique")
    if not frame.pair_id.map(lambda x: isinstance(x, str)).all(): raise ValueError("canonical pair IDs must be strings")
    if not np.isfinite(frame.label.to_numpy(float)).all(): raise ValueError("labels must be finite")
    if not frame.smiles.map(lambda x: isinstance(x, str) and bool(x)).all(): raise ValueError("missing SMILES")
    if not frame.sequence.map(lambda x: isinstance(x, str) and bool(x)).all(): raise ValueError("missing sequence")
    expected = {"davis": ("pKd", "Kd"), "kiba": ("KIBA_score", "KIBA"), "bindingdb": ("pKd", "Kd")}
    if frame.dataset.nunique() != 1: raise ValueError("one dataset required")
    dataset = frame.dataset.iloc[0]
    if dataset not in expected or set(zip(frame.scale, frame.endpoint)) != {expected[dataset]}:
        raise ValueError("dataset/label-scale/endpoint mismatch")


def weighted_groups(groups, *, seed=DEFAULT_SEED, fractions=FRACTIONS):
    """Greedy row-count balancing, with group size/hash ordering and no labels."""
    values = pd.Series(groups, dtype=str)
    counts = values.value_counts()
    targets = np.asarray(fractions, float) * len(values)
    if len(targets) != 4 or (targets < 0).any() or not np.isclose(sum(fractions), 1):
        raise ValueError("four partition fractions must sum to one")
    filled = np.zeros(4, dtype=float)
    result = {}
    order = sorted(counts.index, key=lambda key: (-int(counts[key]), digest(f"{seed}:{key}")))
    for key in order:
        # Largest remaining absolute row deficit, deterministic tie by partition.
        part = int(np.argmax(targets - filled))
        result[key] = PARTITIONS[part]
        filled[part] += int(counts[key])
    return result


def _scaffold_components(frame):
    """Union exact identities via normalized parents and nonempty scaffolds."""
    from bindra.generation.ensemble_cohorts import chemical_components
    return chemical_components(frame[["identity_key", "leakage_key", "scaffold_key"]])


def _pair_groups(frame):
    # Parent keys when usable, raw SMILES otherwise. Replicate assays and
    # duplicate target IDs sharing an exact construct never straddle warm sets.
    chemistry = frame.leakage_key.fillna(frame.smiles.map(lambda x: "unmapped:" + digest(x)))
    return chemistry.astype(str) + ":" + frame.sequence.map(digest)


def build_splits(frame, protocol, *, seed=DEFAULT_SEED):
    """Return assignments, quarantines, policy. No feature fitting or GPU use."""
    validate_frame(frame)
    if protocol not in PROTOCOLS: raise ValueError("unknown follow-up protocol")
    dataset = frame.dataset.iloc[0]
    frame = frame.copy()
    frame.attrs = {}
    policy = {"schema": SCHEMA, "protocol": protocol, "dataset": dataset, "scale": frame.scale.iloc[0],
              "seed": seed, "fractions_requested": dict(zip(PARTITIONS, FRACTIONS)),
              "allocation": "group-weighted greedy deficits; stable size/hash order; labels never consulted"}
    if protocol == "warm" and dataset in ("davis", "kiba"):
        required = {"official_pair_index", "official_fold", "official_test"}
        if not required.issubset(frame): raise ValueError("official warm partitions require original indices/folds")
        assignments = frame[["pair_id", "official_pair_index", "official_fold"]].copy()
        assignments["partition"] = np.where(frame.official_test, "test", np.where(frame.official_fold.eq(0), "val", "train"))
        assignments["full_train"] = ~frame.official_test
        policy.update(official=True, calibration_eligible=False,
            tuning="all five official folds exported; fold0 val/folds1-4 train default; runner may iterate all five",
            final_refit="all five official training folds; duration from validation only",
            calibration="no independent calibration rows in canonical full-pool refit",
            fractions_requested=None)
        excluded = pd.DataFrame(columns=["pair_id", "exclusion_reason"])
    else:
        chemical = protocol in ("cold_drug", "cold_both", "scaffold")
        valid = frame.leakage_key.notna() & frame.identity_key.notna() if chemical else pd.Series(True, index=frame.index)
        if protocol == "scaffold": valid &= frame.scaffold_key.notna()
        excluded = frame.loc[~valid, ["pair_id"]].copy()
        excluded["exclusion_reason"] = "unmapped_chemical_normalization"
        rows = frame[valid].copy()
        assignments = rows[["pair_id"]].copy()
        if rows.empty: raise ValueError(f"no usable rows for {protocol}")
        if protocol == "warm":
            groups = _pair_groups(rows)
            assignments["partition"] = groups.map(weighted_groups(groups, seed=seed))
        elif protocol == "cold_drug":
            # Critically: no scaffold unions in the identity-only protocol.
            assignments["partition"] = rows.leakage_key.map(weighted_groups(rows.leakage_key, seed=seed))
        elif protocol == "cold_protein":
            assignments["partition"] = rows.sequence.map(weighted_groups(rows.sequence, seed=seed))
        elif protocol == "scaffold":
            groups = rows.identity_key.map(_scaffold_components(rows))
            assignments["partition"] = groups.map(weighted_groups(groups, seed=seed))
        else:
            # For independent axes, same-bin pair probabilities are a_i**2.
            # sqrt(f_i), renormalized, targets the requested retained-row ratios
            # on a dense uniform graph. Heterogeneous real graphs are reported.
            axis_fractions = np.sqrt(FRACTIONS)
            axis_fractions /= axis_fractions.sum()
            chemical_part = rows.leakage_key.map(weighted_groups(rows.leakage_key, seed=seed, fractions=axis_fractions))
            protein_part = rows.sequence.map(weighted_groups(rows.sequence, seed=seed + 1, fractions=axis_fractions))
            assignments["drug_partition"], assignments["protein_partition"] = chemical_part, protein_part
            assignments["partition"] = np.where(chemical_part.eq(protein_part), chemical_part, "excluded")
            cross = assignments[assignments.partition.eq("excluded")].drop(columns="partition").copy()
            cross["exclusion_reason"] = "cold_both_cross_partition_edge"
            excluded = pd.concat([excluded, cross], ignore_index=True)
            assignments = assignments[assignments.partition.ne("excluded")].copy()
            policy["axis_partition_counts"] = {"drug": dict(Counter(chemical_part)), "protein": dict(Counter(protein_part))}
            policy["axis_fractions_nominal"] = dict(zip(PARTITIONS, axis_fractions.tolist()))
            policy["cold_both_note"] = "independent axis fractions proportional to square-root requested retained fractions; cross-axis edges quarantined; heterogeneous retained-row ratios reported rather than assumed exact"
        assignments["full_train"] = assignments.partition.eq("train")
        policy.update(official=False, calibration_eligible=bool(assignments.partition.eq("cal").any()))
    assignments = assignments.reset_index(drop=True)
    excluded = excluded.reset_index(drop=True)
    policy["counts"] = {p: int(assignments.partition.eq(p).sum()) for p in PARTITIONS}
    policy["excluded_count"] = len(excluded)
    policy["empty_partitions"] = [p for p, n in policy["counts"].items() if n == 0]
    policy["runnable"] = not policy["empty_partitions"] if not policy.get("official") else all(policy["counts"][p] for p in ("train", "val", "test"))
    policy["audit"] = audit_splits(frame, assignments, excluded, protocol)
    return assignments, excluded, policy


def audit_splits(frame, assignments, exclusions, protocol):
    """Recompute forbidden relations from canonical entities, not group labels."""
    frame = frame.copy(deep=False)
    frame.attrs = {}
    if assignments.pair_id.duplicated().any() or exclusions.pair_id.duplicated().any():
        raise ValueError("duplicate partition pair IDs")
    ids, rejected = set(assignments.pair_id), set(exclusions.pair_id)
    if ids & rejected or ids | rejected != set(frame.pair_id):
        raise ValueError("partitions/quarantines must exhaust canonical pairs exactly once")
    if not set(assignments.partition).issubset(PARTITIONS): raise ValueError("unknown partition")
    rows = assignments.merge(frame, on="pair_id", validate="one_to_one", suffixes=("", "_source"))
    checks = {}
    relations = []
    if protocol in ("cold_drug", "cold_both", "scaffold"): relations.extend(["identity_key", "leakage_key"])
    if protocol in ("cold_protein", "cold_both"): relations.append("sequence")
    if protocol == "scaffold": relations.append("scaffold_key")
    if protocol == "warm" and frame.dataset.iloc[0] == "bindingdb":
        rows["normalized_pair"] = _pair_groups(rows)
        relations.append("normalized_pair")
    for relation in relations:
        if rows[relation].isna().any(): raise ValueError(f"missing required {relation} mapping")
        violation = int((rows.groupby(relation).partition.nunique() > 1).sum())
        checks[relation + "_cross_partition_groups"] = violation
        if violation: raise ValueError(f"{relation} leakage across {protocol} partitions")
    if protocol == "cold_both":
        if not (assignments.partition.eq(assignments.drug_partition) & assignments.partition.eq(assignments.protein_partition)).all():
            raise ValueError("cold-both retained edge violates independently assigned axes")
        cross = exclusions[exclusions.exclusion_reason.eq("cold_both_cross_partition_edge")]
        if cross.drug_partition.eq(cross.protein_partition).any(): raise ValueError("noncross edge incorrectly quarantined")
    if protocol == "warm" and frame.dataset.iloc[0] in ("davis", "kiba"):
        expected = set(frame.loc[frame.official_test, "pair_id"])
        if set(assignments.loc[assignments.partition.eq("test"), "pair_id"]) != expected:
            raise ValueError("official warm test indexing changed")
        if set(assignments.loc[assignments.full_train, "pair_id"]) != set(frame.pair_id) - expected:
            raise ValueError("canonical full refit pool changed")
        checks["official_test_exact"] = True
    return {"passed": True, "checked_retained_rows": len(rows), "quarantined_rows": len(exclusions), **checks}


def exposure_audit(frame, references: Mapping[str, pd.DataFrame], *,
                   pretraining_manifest="runs/manuscript/20261012/broad-esmc-last/broad_corpus.json",
                   processed="data/processed/202610"):
    """Actual reference membership; unknown exposure is never encoded as clean."""
    rows = frame[["pair_id", "smiles", "identity_key", "leakage_key", "scaffold_key", "sequence"]].copy()
    rows["sequence_sha256"] = rows.sequence.map(digest)
    for name, ref in sorted(references.items()):
        for key in ("identity_key", "leakage_key", "scaffold_key", "sequence"):
            known = set(ref[key].dropna())
            rows[f"{name}_{key}_exposed"] = rows[key].isin(known).where(rows[key].notna(), pd.NA).astype("boolean")
        pairs = set(zip(ref.leakage_key.dropna(), ref.loc[ref.leakage_key.notna(), "sequence"]))
        rows[f"{name}_normalized_pair_exposed"] = pd.array(
            [pd.NA if pd.isna(k) else (k, s) in pairs for k, s in zip(rows.leakage_key, rows.sequence)], dtype="boolean")
    path = Path(pretraining_manifest)
    metadata = {"references": {name: _frame_hash(ref) for name, ref in references.items()},
                "protein_pretraining_exposure": "historical ESM-C sequence exposure unknown",
                "interpretation": "reference dataset exposure is not necessarily this run's supervised training exposure; partition flags must be joined before claims"}
    if not path.exists():
        for field in ("exact_smiles", "identity_key", "leakage_key", "scaffold_key"):
            rows[f"ligand_pretraining_{field}_exposed"] = pd.array([pd.NA] * len(rows), dtype="boolean")
        metadata["pretraining"] = "unknown: source manifest unavailable"
        metadata["pretraining_audit_state"] = "pending_missing_manifest"
    else:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        molecules = Path(manifest["molecules_file"])
        if sha256(molecules) != manifest["molecules_sha256"]: raise ValueError("ligand-pretraining molecule checksum changed")
        with gzip.open(molecules, "rt") as handle: pretrained = {s.strip() for s in handle if s.strip()}
        std = frame.standardized_smiles if "standardized_smiles" in frame else frame.smiles
        rows["ligand_pretraining_exact_smiles_exposed"] = std.isin(pretrained).where(std.notna(), pd.NA).astype("boolean")
        keys = {key: set() for key in ("identity_key", "leakage_key", "scaffold_key")}
        for source in sorted((Path(processed) / "ligands").glob("*.parquet")):
            ligand = pd.read_parquet(source, columns=["standardized_smiles", *keys])
            ligand = ligand[ligand.standardized_smiles.isin(pretrained)]
            for key in keys: keys[key].update(ligand[key].dropna())
        for key, values in keys.items():
            # Missing curated references mean unknown, rather than false.
            rows[f"ligand_pretraining_{key}_exposed"] = (rows[key].isin(values).where(rows[key].notna(), pd.NA).astype("boolean")
                if values else pd.array([pd.NA] * len(rows), dtype="boolean"))
        metadata["pretraining"] = {"manifest_sha256": sha256(path), "molecule_sha256": manifest["molecules_sha256"],
                                    "molecules": len(pretrained), "scope": manifest.get("schema"),
                                    "broad_corpus_scope": "eligible BindingDB corpus, not all public chemistry"}
        metadata["pretraining_audit_state"] = "complete" if all(keys.values()) else "partial_missing_curated_key_reference"
    return rows.drop(columns=["smiles", "identity_key", "leakage_key", "scaffold_key", "sequence"]), metadata


def nearest_training_similarity(frame, assignments, *, max_protein_comparisons=None):
    """Exhaustive Morgan Tanimoto and semi-global protein identity, CPU only.

    Comparisons use the supervised ``train`` partition only. Protein identity
    is maximized over alignments with >=80% shorter-construct coverage. Without
    a qualifying alignment the maximum is null, not a fabricated zero.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from bindra.data.homology import align_pair
    frame = frame.copy(deep=False)
    frame.attrs = {}
    rows = assignments.merge(frame[["pair_id", "smiles", "sequence"]], on="pair_id", validate="one_to_one")
    train = rows[rows.partition.eq("train")]
    evaluation = rows[rows.partition.ne("train")]
    if train.empty: raise ValueError("nearest similarity requires supervised training rows")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = sorted(set(rows.smiles))
    fingerprints = {s: generator.GetFingerprint(mol) for s in smiles if (mol := Chem.MolFromSmiles(s)) is not None}
    training_smiles = sorted(set(train.smiles) & set(fingerprints))
    training_fp = [fingerprints[s] for s in training_smiles]
    chemical = {}
    for value in sorted(set(evaluation.smiles)):
        if value not in fingerprints or not training_fp: chemical[value] = (None, None)
        else:
            similarities = DataStructs.BulkTanimotoSimilarity(fingerprints[value], training_fp)
            index = int(np.argmax(similarities))
            chemical[value] = (float(similarities[index]), digest(training_smiles[index]))
    train_sequences = sorted(set(train.sequence))
    query_sequences = sorted(set(evaluation.sequence))
    needed = sum(len(train_sequences) for s in query_sequences if s not in set(train_sequences))
    if max_protein_comparisons is not None and needed > max_protein_comparisons:
        raise ValueError(f"exhaustive protein similarity requires {needed} comparisons; budget {max_protein_comparisons}; no approximate nearest result emitted")
    protein = {}
    for value in query_sequences:
        if value in set(train_sequences): protein[value] = (1., digest(value))
        else:
            best, other = None, None
            for target in train_sequences:
                result = align_pair(value, target)
                if result.coverage >= .8 and (best is None or result.identity > best): best, other = result.identity, digest(target)
            protein[value] = (best, other)
    result = evaluation[["pair_id", "partition"]].copy()
    result["maximum_training_Morgan_Tanimoto"] = [chemical[x][0] for x in evaluation.smiles]
    result["nearest_training_chemical_sha256"] = [chemical[x][1] for x in evaluation.smiles]
    result["maximum_training_protein_identity_coverage80"] = [protein[x][0] for x in evaluation.sequence]
    result["nearest_training_sequence_sha256"] = [protein[x][1] for x in evaluation.sequence]
    return result


def _verify_artifacts(root, manifest):
    for filename, checksum in manifest["artifact_sha256"].items():
        path = root / filename
        if not path.exists() or sha256(path) != checksum: raise ValueError(f"immutable prepared artifact changed: {path}")


def _locked_json(path, value):
    # Normalize numpy scalars and tuples exactly as the atomic JSON writer does.
    if path.exists():
        candidate = path.with_suffix(".candidate.json")
        write_json(candidate, value)
        expected = json.loads(candidate.read_text(encoding="utf-8"))
        candidate.unlink()
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"immutable preparation metadata changed: {path}")
    else:
        write_json(path, value)


def _locked_parquet(path, frame):
    table = frame.copy()
    table.attrs = {}
    if path.exists():
        candidate = path.with_suffix(".candidate.parquet")
        table.to_parquet(candidate, index=False)
        same = sha256(path) == sha256(candidate)
        candidate.unlink()
        if not same: raise ValueError(f"immutable preparation table changed: {path}")
    else:
        table.to_parquet(path, index=False)


def prepare_dataset(name, out, *, processed="data/processed/202610", external="data/external",
                    seed=DEFAULT_SEED, similarities=False, exposure=True):
    """Freeze dataset + five protocol directories; resume only matching sources.

    Returned protocol manifests expose ``counts``, ``runnable``, and
    ``calibration_eligible``. Missing similarity audits are explicit acceptance
    gaps; expensive exhaustive alignments can be requested independently later.
    """
    name = name.lower()
    out = Path(out) / name
    out.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(name, processed=processed, external=external)
    source = frame.attrs["source_manifest"]
    fingerprint = _frame_hash(frame)
    policy = {"schema": SCHEMA, "dataset": name, "scale": frame.scale.iloc[0], "seed": seed,
              "canonical_frame_sha256": fingerprint, "source_manifest": source,
              "similarities_requested": bool(similarities), "exposure_requested": bool(exposure)}
    path = out / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["identity"] != policy: raise ValueError("prepared dataset policy/sources differ; use a new versioned output")
        _verify_artifacts(out, previous)
        return {"dataset": name, "state": "prepared", "pairs": str(out / "pairs.parquet"), "manifest": str(path),
                "protocols": {p: str(out / p / "manifest.json") for p in PROTOCOLS}}
    # Freeze identity before writing artifacts. Interrupted preparations resume
    # only this identity, validating already-written files rather than changing
    # them. The final manifest remains the dataset completion marker.
    _locked_json(out / "preparation_identity.json", policy)
    attributes = frame.attrs.copy()
    frame.attrs = {}
    _locked_parquet(out / "pairs.parquet", frame)
    _locked_parquet(out / "source_exclusions.parquet", attributes["exclusions"])
    if "measurements" in attributes: _locked_parquet(out / "source_Kd_measurements.parquet", attributes["measurements"])
    for protocol in PROTOCOLS:
        directory = out / protocol
        directory.mkdir(parents=True, exist_ok=True)
        assigned, rejected, split = build_splits(frame, protocol, seed=seed)
        _locked_parquet(directory / "assignments.parquet", assigned)
        _locked_parquet(directory / "exclusions.parquet", rejected)
        if similarities:
            _locked_parquet(directory / "nearest_training_similarity.parquet", nearest_training_similarity(frame, assigned))
        split.update(source_frame_sha256=fingerprint, source_files=source["source_files"],
                     assignments_sha256=sha256(directory / "assignments.parquet"),
                     exclusions_sha256=sha256(directory / "exclusions.parquet"),
                     similarity_audit="complete" if similarities else "pending: required before generalization acceptance")
        _locked_json(directory / "manifest.json", split)
    exposure_state = "not_requested"
    if exposure:
        references = {}
        for other in ("davis", "kiba", "bindingdb"):
            if other != name: references[other] = load_dataset(other, processed=processed, external=external)
        audit, metadata = exposure_audit(frame, references, processed=processed)
        _locked_parquet(out / "exposure.parquet", audit)
        _locked_json(out / "exposure.json", metadata)
        exposure_state = metadata["pretraining_audit_state"] + "_with_unknown_ESM_historical_exposure"
    files = sorted(p for p in out.rglob("*") if p.is_file())
    write_json(path, {"identity": policy, "observations": len(frame), "unique_ligand_identities": frame.identity_key.nunique(),
                     "unique_normalized_parents": frame.leakage_key.nunique(), "unique_exact_sequences": frame.sequence.nunique(),
                     "exposure_audit": exposure_state, "similarity_audits": "complete" if similarities else "pending",
                     "artifact_sha256": {str(p.relative_to(out)): sha256(p) for p in files}})
    return {"dataset": name, "state": "prepared", "pairs": str(out / "pairs.parquet"), "manifest": str(path),
            "protocols": {p: str(out / p / "manifest.json") for p in PROTOCOLS}}
