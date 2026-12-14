"""Versioned, exposure-audited cohorts for the fixed Davis ensemble generator.

The source pair table is an existing retrospective BindingDB cohort, not a
prospectively sealed assay panel. Citation/condition groups remain explicitly
labelled proxies. Only a separately supplied, source-reviewed assay registry
can enable measured-delta conditioning.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bindra.manuscript.artifacts import sha256, write_json

SCHEMA = "bindra-ensemble-analog-cohort-v1"


def _digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def chemical_components(ligands):
    """Transitive identities/parents/scaffolds, including intermediary ligands."""
    from bindra.data.homology import UnionFind
    table = ligands.drop_duplicates("identity_key").dropna(subset=["identity_key"])
    identities = table.identity_key.tolist()
    index = {key: i for i, key in enumerate(identities)}
    union = UnionFind(len(index))
    for column in ("leakage_key", "scaffold_key"):
        first = {}
        for identity, value in zip(table.identity_key, table[column]):
            if pd.isna(value) or not str(value):
                continue
            position = index[identity]
            if value in first:
                union.union(position, first[value])
            else:
                first[value] = position
    # The minimum identity makes component IDs invariant to parquet row order.
    minimum = {}
    for identity, position in index.items():
        root = union.find(position)
        minimum[root] = min(minimum.get(root, identity), identity)
    return {identity: _digest(minimum[union.find(position)]) for identity, position in index.items()}


def audit_components(pairs):
    """Reject cross-partition identity/parent/series components and reverse edits."""
    if pairs.pair_id.duplicated().any():
        raise ValueError("duplicate analog pair IDs")
    if (pairs.seed_identity == pairs.product_identity).any():
        raise ValueError("self analog pair")
    if not (pairs.seed_component == pairs.product_component).all():
        raise ValueError("seed/product edit crosses chemical components")
    assignments = pairs.groupby("series_component").partition.nunique()
    if (assignments > 1).any():
        raise ValueError("chemical component leakage across generator partitions")
    reverse = {}
    for row in pairs.itertuples():
        key = (row.sequence_sha256, row.endpoint, row.comparability_group_id,
               *sorted((row.seed_identity, row.product_identity)))
        if key in reverse and reverse[key] != row.partition:
            raise ValueError("reverse edits cross partitions")
        reverse[key] = row.partition


def cap_whole_series(pairs, cap=32):
    """Cap the whole connected series, preserving complete reverse-pair units."""
    if cap < 2 or cap % 2:
        raise ValueError("directed series cap must be positive and even")
    frame = pairs.copy()
    frame["edit_key"] = [
        _digest((r.sequence_sha256, r.endpoint, r.comparability_group_id,
                 *sorted((r.seed_identity, r.product_identity)))) for r in frame.itertuples()
    ]
    chosen = []
    for _, block in frame.groupby(["partition", "series_component"], sort=True):
        edits = []
        for edit, group in block.groupby("edit_key", sort=True):
            directions = set(zip(group.seed_identity, group.product_identity))
            if len(directions) != 2:
                continue  # A truncated source edit cannot satisfy the paired policy.
            edits.append((edit, group.sort_values("pair_id").drop_duplicates(["seed_identity", "product_identity"])))
        # Hash ordering is independent of affinity, delta and model performance.
        for _, group in sorted(edits)[:cap // 2]:
            chosen.append(group)
    if not chosen:
        raise ValueError("no complete reverse-paired analog series")
    result = pd.concat(chosen, ignore_index=True)
    if result.groupby(["partition", "series_component"]).size().max() > cap:
        raise AssertionError("whole-series cap failed")
    return result


def make_cohort(source_pairs, ligands, pretraining_smiles, davis_keys, *,
                verified_assays=None, series_cap=32):
    """Pure construction helper, also used by small deterministic tests.

    ``verified_assays`` maps source observation IDs to a reviewed assay ID and
    source link. It is not inferred from shared DOI, pH, or BindingDB AIDs.
    """
    frame = source_pairs.copy()
    required = {"pair_id", "partition", "seed_smiles", "product_smiles", "seed_identity",
                "product_identity", "sequence_sha256", "endpoint", "delta", "scaffold_key",
                "comparability_group_id", "seed_observation_id", "product_observation_id"}
    if not required.issubset(frame):
        raise ValueError(f"source pairs missing {sorted(required - set(frame))}")
    if not np.isfinite(frame.delta.to_numpy(float)).all():
        raise ValueError("nonfinite measured analog delta")
    if not set(frame.endpoint).issubset({"Kd", "Ki", "IC50"}):
        raise ValueError("unsupported generator endpoint")
    if not set(frame.partition).issubset({"train", "val", "test"}):
        raise ValueError("unsupported generator partition")
    table = ligands[ligands.status == "OK"].copy() if "status" in ligands else ligands.copy()
    components = chemical_components(table)
    frame["seed_component"] = frame.seed_identity.map(components)
    frame["product_component"] = frame.product_identity.map(components)
    if frame[["seed_component", "product_component"]].isna().any().any():
        raise ValueError("source chemical identities missing from ligand provenance")
    frame["series_component"] = frame.seed_component
    audit_components(frame)
    pre = table[table.standardized_smiles.isin(set(pretraining_smiles))]
    pretrained_components = set(pre.identity_key.map(components))
    exposed = pd.Series(False, index=table.index)
    for column in ("identity_key", "leakage_key", "scaffold_key"):
        exposed |= table[column].isin(set(davis_keys[column]))
    supervised_components = set(table.loc[exposed, "identity_key"].map(components))
    frame["ligand_pretraining_exposed"] = frame.series_component.isin(pretrained_components)
    frame["davis_supervised_chemistry_exposed"] = frame.series_component.isin(supervised_components)
    # Training chemistry may be pretrained. Evaluation chemistry must be clean
    # with respect to both the generator and the fixed conditioning ensemble.
    reject = frame.partition.ne("train") & (frame.ligand_pretraining_exposed | frame.davis_supervised_chemistry_exposed)
    rejected = frame.loc[reject].copy()
    rejected["exclusion_reason"] = "conditioning_ensemble_chemical_component_exposure"
    frame = frame.loc[~reject].copy()
    registry = {} if verified_assays is None else verified_assays.set_index("observation_id").to_dict("index")
    assay_ids, sources = [], []
    for row in frame.itertuples():
        left, right = registry.get(row.seed_observation_id, {}), registry.get(row.product_observation_id, {})
        valid = bool(left.get("verified_assay_id") and left.get("source_url") and
                     left.get("verified_assay_id") == right.get("verified_assay_id") and right.get("source_url"))
        assay_ids.append(left["verified_assay_id"] if valid else None)
        sources.append(json.dumps(sorted({left["source_url"], right["source_url"]})) if valid else None)
    frame["verified_assay_id"] = assay_ids
    frame["verified_assay_sources"] = sources
    frame["delta_eligible"] = frame.verified_assay_id.notna()
    before_cap = len(frame)
    frame = cap_whole_series(frame, series_cap)
    audit_components(frame)
    report = {"schema": SCHEMA, "source_directed_pairs": len(source_pairs),
              "conditioning_exposure_excluded_pairs": len(rejected),
              "whole_series_cap": series_cap, "capped_or_unpaired_rows": before_cap - len(frame),
              "counts": frame.partition.value_counts().to_dict(),
              "verified_delta_pairs": int(frame.delta_eligible.sum()),
              "assay_policy": "citation/condition proxy unless an observation-level reviewed assay registry verifies both measurements",
              "conditioning": "fixed three-model Davis pKd ensemble; no Ki/IC50 prediction heads",
              "external_protein_pretraining_exposure": "historical ESM-C sequence exposure unknown",
              "source_pair_scope": "existing capped retrospective BindingDB analog source; not all possible BindingDB edits"}
    return frame.reset_index(drop=True), rejected, report


def prepare_cohort(out, *, source_pairs="runs/manuscript/20261012/analog_pairs.parquet",
                   processed="data/processed/202610", pretraining_manifest=None,
                   verified_assays=None, series_cap=32):
    """Build a new immutable supporting-study cohort; never edits old artifacts."""
    from bindra.manuscript.protocol import load_benchmark
    from bindra.data.bindingdb.standardize import standardize_smiles
    from rdkit import Chem
    out, processed, source_pairs = Path(out), Path(processed), Path(source_pairs)
    out.mkdir(parents=True, exist_ok=True)
    if pretraining_manifest is None:
        pretraining_manifest = "runs/manuscript/20261012/broad-esmc-last/broad_corpus.json"
    destination=out/'analog_pairs.parquet'
    if destination.exists() and (out/'cohort_manifest.json').exists():
        previous=json.loads((out/'cohort_manifest.json').read_text())
        if (previous['source_pairs']['sha256']!=sha256(source_pairs) or previous['pair_table_sha256']!=sha256(destination)
            or previous['ligand_pretraining_manifest']['sha256']!=sha256(pretraining_manifest)
            or previous['whole_series_cap']!=series_cap
            or (previous.get('verified_assay_registry') is None)!=(verified_assays is None)):
            raise ValueError('frozen generator cohort provenance/configuration changed')
        for source in previous['ligand_sources']:
            if sha256(source['path'])!=source['sha256']:raise ValueError('ligand provenance changed')
        return destination
    manifest = json.loads(Path(pretraining_manifest).read_text())
    molecules = Path(manifest["molecules_file"])
    if sha256(molecules) != manifest["molecules_sha256"]:
        raise ValueError("ligand pretraining corpus checksum mismatch")
    with gzip.open(molecules, "rt", encoding="utf-8") as handle:
        pretraining = {line.strip() for line in handle if line.strip()}
    columns = ["standardized_smiles", "identity_key", "leakage_key", "scaffold_key", "status"]
    paths = sorted((processed / "ligands").glob("*.parquet"))
    ligands = pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)
    benchmark = load_benchmark("davis")
    davis_keys = {column: set() for column in ("identity_key", "leakage_key", "scaffold_key")}
    for smiles in sorted(set(benchmark.frame.smiles)):
        ligand = standardize_smiles(smiles)
        records = [ligand] if ligand.ok else []
        if not records:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                records = [standardize_smiles(Chem.MolToSmiles(fragment)) for fragment in Chem.GetMolFrags(mol, asMols=True)]
        for ligand in records:
            if ligand.ok:
                for column in davis_keys:
                    davis_keys[column].add(getattr(ligand, column))
    registry = pd.read_csv(verified_assays) if verified_assays else None
    if registry is not None:
        needed = {"observation_id", "verified_assay_id", "source_url"}
        if not needed.issubset(registry) or registry.observation_id.duplicated().any():
            raise ValueError("verified assay registry requires unique observation IDs, assay IDs and source URLs")
    pairs, rejected, report = make_cohort(pd.read_parquet(source_pairs), ligands, pretraining, davis_keys,
                                        verified_assays=registry, series_cap=series_cap)
    # Attach measurement provenance, without treating citation as assay identity.
    observation_ids = set(pairs.seed_observation_id) | set(pairs.product_observation_id)
    observation_columns = ["observation_id", "is_exact", "sequence_sha256", "endpoint", "comparability_group_id",
                           "article_doi", "pmid", "pubchem_aid", "patent_number", "citation_kind",
                           "comparability_scope", "metadata_confidence", "ph", "temp_c", "p_value",
                           "replicate_group_id", "replicate_n_exact", "replicate_p_median", "first_evidence_date"]
    observations = []
    for path in sorted((processed / "observations").glob("*.parquet")):
        block = pd.read_parquet(path, columns=observation_columns)
        observations.append(block[block.observation_id.isin(observation_ids)])
    observations = pd.concat(observations, ignore_index=True)
    if set(observations.observation_id) != observation_ids or not observations.is_exact.all():
        raise ValueError("analog measurements must have complete exact observation provenance")
    lookup = observations.set_index("observation_id")
    for row in pairs.itertuples():
        for observation in (row.seed_observation_id, row.product_observation_id):
            metadata = lookup.loc[observation]
            if any(metadata[key] != getattr(row, key) for key in ("sequence_sha256", "endpoint", "comparability_group_id")):
                raise ValueError("seed/product construct, endpoint or assay proxy provenance mismatch")
    report.update(source_pairs={"path": str(source_pairs), "sha256": sha256(source_pairs)},
                  ligand_sources=[{"path": str(path), "sha256": sha256(path)} for path in paths],
                  ligand_pretraining_manifest={"path": str(pretraining_manifest), "sha256": sha256(pretraining_manifest)},
                  verified_assay_registry={"path": str(verified_assays), "sha256": sha256(verified_assays)} if verified_assays else None,
                  davis_manifest=benchmark.manifest,
                  measurement_delta_note="source deltas use identity-aggregated compatible-proxy measurements; individual retained observation values need not equal aggregate values")
    destination = out / "analog_pairs.parquet"
    if destination.exists():
        old = pd.read_parquet(destination)
        if not old.equals(pairs):
            raise ValueError("refusing to replace a frozen generator cohort")
        return destination
    pairs.to_parquet(destination, index=False)
    rejected.to_parquet(out / "excluded_exposed_pairs.parquet", index=False)
    observations.to_parquet(out / "measurement_provenance.parquet", index=False)
    report["pair_table_sha256"] = sha256(destination)
    write_json(out / "cohort_manifest.json", report)
    return destination


def delta_support(pairs, *, minimum_edits=20, minimum_molecules=10, minimum_series=3):
    """Conservative measured support; reverse directions do not inflate n."""
    eligible = pairs[(pairs.partition == "train") & pairs.delta_eligible.astype(bool)]
    support = {}
    for (target, endpoint), block in eligible.groupby(["sequence_sha256", "endpoint"]):
        edits = block.drop_duplicates("edit_key")
        molecules = set(block.seed_identity) | set(block.product_identity)
        if len(edits) < minimum_edits or len(molecules) < minimum_molecules or block.series_component.nunique() < minimum_series:
            continue
        lower, upper = np.quantile(block.delta.to_numpy(float), [.05, .95])
        support[f"{target}|{endpoint}"] = {"n_undirected_edits": len(edits), "n_molecules": len(molecules),
            "n_series": int(block.series_component.nunique()), "minimum": max(-4., float(lower)), "maximum": min(4., float(upper))}
    return support


def supported_delta(support, sequence_digest, endpoint, delta):
    if delta is None:
        return True
    record = support.get(f"{sequence_digest}|{endpoint}")
    return bool(np.isfinite(delta) and record and record["minimum"] <= delta <= record["maximum"])


def select_queries(pairs, davis_sequences, *, maximum=50, max_atoms=64):
    """All strict Kd groups first, then deterministic target/endpoint balancing."""
    from bindra.generation.analog import aligned_graphs
    digests = {_digest(sequence) for sequence in davis_sequences}
    candidates = pairs[pairs.partition == "test"].sort_values("pair_id")
    eligible, exclusions = [], []
    for _,group in candidates.groupby(["sequence_sha256", "endpoint", "series_component"],sort=True):
        # An unsupported first row must not discard an otherwise usable group.
        # Choose the first chemically encodable edit in fixed hash order.
        for row in group.itertuples():
            try:
                aligned_graphs(row.seed_smiles, row.product_smiles, max_atoms=max_atoms)
            except (ValueError, RuntimeError) as exc:
                exclusions.append({"pair_id": row.pair_id, "reason": str(exc)})
                continue
            eligible.append(row.Index)
            break
    eligible = candidates.loc[eligible].copy()
    eligible["primary_strict_kd"] = eligible.endpoint.eq("Kd") & eligible.sequence_sha256.isin(digests)
    strict = eligible[eligible.primary_strict_kd].sort_values("pair_id")
    if len(strict) > maximum:
        raise ValueError("query budget cannot include all strict Kd groups; increase it explicitly")
    selected = strict.index.tolist()
    remaining = eligible[~eligible.primary_strict_kd].copy()
    queues = [block.index.tolist() for _, block in remaining.groupby(["endpoint", "sequence_sha256"], sort=True)]
    queues.sort(key=lambda queue: _digest(str(remaining.loc[queue[0], "endpoint"]) + str(remaining.loc[queue[0], "sequence_sha256"])))
    while len(selected) < maximum and queues:
        next_queues = []
        for queue in queues:
            if len(selected) == maximum:
                break
            selected.append(queue.pop(0))
            if queue:
                next_queues.append(queue)
        queues = next_queues
    return eligible.loc[selected].reset_index(drop=True), {
        "rule": "all strict Kd target/endpoint/chemical-component groups, then hash-ordered round robin by endpoint/target; no model outcomes",
        "primary_strict_kd_queries": len(strict), "selected": len(selected), "maximum": maximum,
        "shortfall": maximum - len(selected), "exclusions": exclusions}
