"""Resumable CPU nearest-training chemistry and construct-similarity audits.

The curated exhaustive protein relation table is reused through read-only mmap.
Its missing edges mean identity <0.2 only when the computed bitmap confirms
every relevant pair. Below-floor maxima and out-of-corpus constructs are aligned
directly; no absent edge is converted to a zero similarity.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from bindra.manuscript.artifacts import sha256, write_json
from bindra.manuscript.followup_data import PROTOCOLS, _locked_parquet, digest

SCHEMA = "bindra-followup-nearest-similarity-v1"


def _verified_relation(directory, processed):
    """Return validated mmap + sequence digest indices, without a 1-GB copy."""
    directory, processed = Path(directory), Path(processed)
    metadata_path = directory / "relation_table.json"
    if not metadata_path.exists(): return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    files = [directory / name for name in ("edges.npy", "computed.npy", "sequence_ids.json")]
    checksum = hashlib.sha256()
    for path in files:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""): checksum.update(block)
    if checksum.hexdigest() != metadata["sha256"]: raise ValueError("curated protein relation checksum changed")
    policy = metadata["policy"]
    if (policy.get("alignment_mode"), policy.get("substitution_matrix"), policy.get("open_gap_score"),
        policy.get("extend_gap_score"), policy.get("coverage_threshold")) != ("semi_global", "BLOSUM62", -11., -1., .8):
        raise ValueError("curated relation table uses an incompatible alignment policy")
    ids = json.loads((directory / "sequence_ids.json").read_text(encoding="utf-8"))
    constructs = pd.read_parquet(processed / "target_constructs.parquet", columns=["construct_id", "sequence_sha256"])
    sequences = pd.read_parquet(processed / "sequences_raw.parquet", columns=["sequence_sha256", "sequence"])
    constructs = constructs.merge(sequences, on="sequence_sha256", validate="many_to_one")
    if not constructs.sequence.map(digest).eq(constructs.sequence_sha256).all(): raise ValueError("curated sequence digest mismatch")
    lookup = constructs.drop_duplicates("construct_id").set_index("construct_id").sequence.to_dict()
    if set(ids) - set(lookup): raise ValueError("relation construct IDs lack sequence mappings")
    # Several source IDs can represent an identical sequence; either row has
    # the same numeric alignment. The first deterministic row suffices.
    index = {}
    for i, key in enumerate(ids): index.setdefault(lookup[key], i)
    edges = np.load(files[0], mmap_mode="r")
    computed = np.load(files[1], mmap_mode="r")
    n = len(ids)
    if metadata["n_pairs"] != n * (n - 1) // 2: raise ValueError("curated relation pair count mismatch")
    return {"edges": edges, "computed": computed, "index": index, "metadata": metadata,
            "n": n, "lengths": np.array([len(lookup[key]) for key in ids]),
            "provenance": {"directory": str(directory), "metadata_sha256": sha256(metadata_path),
                                    "combined_sha256": metadata["sha256"],
                                    "constructs_sha256": sha256(processed / "target_constructs.parquet"),
                                    "sequences_sha256": sha256(processed / "sequences_raw.parquet")}}


def _computed_cross(relation, query_index, training_indices):
    n = relation["n"]
    values = np.asarray(training_indices, dtype=np.int64)
    keep = values != query_index
    lo = np.minimum(query_index, values[keep])
    hi = np.maximum(query_index, values[keep])
    condensed = n * lo - lo * (lo + 1) // 2 + hi - lo - 1
    bits = relation["computed"][condensed >> 3] & (1 << (condensed & 7))
    return bool((bits > 0).all())


def _protein_cached_maxima(query_sequences, training_sequences, relation):
    """One streaming pass over cached edges for all requested query sequences."""
    if relation is None: return {}
    index = relation["index"]
    eligible = [s for s in query_sequences if s in index and s not in set(training_sequences)]
    training_indices = [index[s] for s in training_sequences if s in index]
    if not eligible or not training_indices: return {}
    query_position = np.full(relation["n"], -1, dtype=np.int32)
    for i, sequence in enumerate(eligible): query_position[index[sequence]] = i
    training = np.zeros(relation["n"], dtype=bool)
    training[training_indices] = True
    # Stable digest rank handles equal similarity values across chunks.
    train_rank = np.full(relation["n"], np.iinfo(np.int32).max, dtype=np.int32)
    training_by_rank = sorted([s for s in training_sequences if s in index], key=digest)
    for rank, sequence in enumerate(training_by_rank): train_rank[index[sequence]] = rank
    best = np.full(len(eligible), -np.inf)
    nearest = np.full(len(eligible), np.iinfo(np.int32).max, dtype=np.int32)
    edges = relation["edges"]
    for start in range(0, len(edges), 500_000):
        block = edges[start:start + 500_000]
        # Stored float32 identity was an integer match-count / alignment-length
        # ratio. Recover the unique integer count, avoiding rounded ties and a
        # rounded 0.8-coverage boundary. This is safe only below half-count error.
        columns = block["aligned_columns"].astype(np.float64)
        error = np.spacing(block["identity"]) * columns / 2
        if (error >= .49).any() or (columns <= 0).any():
            raise ValueError("protein relation precision cannot recover integer alignment counts")
        identity = np.rint(block["identity"].astype(np.float64) * columns) / columns
        lengths = relation.get("lengths")
        coverage = (columns / np.minimum(lengths[block["i"]], lengths[block["j"]])
                    if lengths is not None else block["coverage"])
        for q, t in ((block["i"], block["j"]), (block["j"], block["i"])):
            keep = (query_position[q] >= 0) & training[t] & (coverage >= .8)
            if not keep.any(): continue
            qid = query_position[q[keep]]
            values = identity[keep]
            ranks = train_rank[t[keep]]
            order = np.lexsort((ranks, -values, qid))
            sorted_q = qid[order]
            first = np.r_[True, sorted_q[1:] != sorted_q[:-1]]
            chosen = order[first]
            qid, values, ranks = qid[chosen], values[chosen], ranks[chosen]
            improve = (values > best[qid]) | ((values == best[qid]) & (ranks < nearest[qid]))
            best[qid[improve]], nearest[qid[improve]] = values[improve], ranks[improve]
    output = {}
    for i, sequence in enumerate(eligible):
        # Out-of-corpus training sequences are handled directly later; a table
        # maximum is safe only for all cached pairs confirmed computed.
        if np.isfinite(best[i]) and _computed_cross(relation, index[sequence], training_indices):
            output[sequence] = (float(best[i]), digest(training_by_rank[nearest[i]]))
    return output


def protein_nearest(query_sequences, training_sequences, *, relation=None, workers=4,
                    max_direct_comparisons=None, progress=None):
    """Exact nearest alignments, recovering integer counts from cached ratios."""
    from bindra.data.homology import align_pair
    queries, training = sorted(set(query_sequences)), sorted(set(training_sequences), key=digest)
    if not training: raise ValueError("protein nearest audit requires training constructs")
    training_set = set(training)
    cached = _protein_cached_maxima(queries, training, relation)
    cache_index = relation["index"] if relation is not None else {}
    jobs = []
    needed = 0
    result = {}
    for sequence in queries:
        if sequence in training_set:
            result[sequence] = {"maximum_training_protein_identity_coverage80": 1.,
                                "nearest_training_sequence_sha256": digest(sequence), "protein_method": "exact_sequence"}
        else:
            start = cached.get(sequence, (None, None))
            comparisons = [s for s in training if s not in cache_index] if sequence in cached else training
            needed += len(comparisons)
            jobs.append((sequence, start, comparisons))
    if max_direct_comparisons is not None and needed > max_direct_comparisons:
        raise ValueError(f"nearest protein audit needs {needed} direct alignments, above budget {max_direct_comparisons}; no partial maximum emitted")

    def compute(job):
        sequence, (best, neighbor), comparisons = job
        for target in comparisons:
            aligned = align_pair(sequence, target)
            if aligned.coverage < .8: continue
            key = digest(target)
            if best is None or aligned.identity > best or (aligned.identity == best and key < neighbor):
                best, neighbor = aligned.identity, key
        method = "curated_exhaustive_table_reconstructed_counts" if sequence in cached else "direct_exhaustive_alignment"
        if sequence in cached and comparisons: method += "+out_of_corpus_direct"
        return sequence, {"maximum_training_protein_identity_coverage80": best,
                          "nearest_training_sequence_sha256": neighbor, "protein_method": method}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (sequence, row) in enumerate(pool.map(compute, jobs)):
            result[sequence] = row
            if progress and (i % 32 == 0 or i + 1 == len(jobs)): progress(i + 1, len(jobs), result)
    return result, {"direct_alignment_comparisons": needed, "unique_queries": len(queries),
                    "table_maxima_used": len(cached), "direct_method": "parasail sg_stats_striped_sat; semi-global BLOSUM62 gapopen11/gapextend1; shorter coverage>=.8",
                    "null_maximum": "no alignment meets coverage requirement; not interpreted as zero",
                    "table_provenance": relation["provenance"] if relation else None}


def chemical_nearest(query_smiles, training_smiles, *, workers=4, progress=None):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    query, training = sorted(set(query_smiles)), sorted(set(training_smiles), key=digest)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    molecules = {s: Chem.MolFromSmiles(s) for s in set(query) | set(training)}
    fp = {s: generator.GetFingerprint(m) for s, m in molecules.items() if m is not None}
    valid_training = [s for s in training if s in fp]
    if not valid_training: raise ValueError("no usable training fingerprint")
    fingerprints = [fp[s] for s in valid_training]
    # Exact bit-vector matches have a proven maximum of one. This removes
    # most warm-start scans, while retaining the same hash-based tie rule as
    # the exhaustive search. It is a result-preserving speed optimization.
    exact_fingerprints = {}
    for smiles in valid_training: exact_fingerprints.setdefault(fp[smiles].ToBinary(), smiles)

    def compute(smiles):
        if smiles not in fp: return smiles, {"maximum_training_Morgan_Tanimoto": None, "nearest_training_chemical_sha256": None, "chemical_status": "unparseable_query"}
        identical = exact_fingerprints.get(fp[smiles].ToBinary())
        if identical is not None:
            return smiles, {"maximum_training_Morgan_Tanimoto": 1.,
                            "nearest_training_chemical_sha256": digest(identical), "chemical_status": "complete"}
        similarities = DataStructs.BulkTanimotoSimilarity(fp[smiles], fingerprints)
        i = int(np.argmax(similarities))
        return smiles, {"maximum_training_Morgan_Tanimoto": float(similarities[i]),
                        "nearest_training_chemical_sha256": digest(valid_training[i]), "chemical_status": "complete"}
    result = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (smiles, row) in enumerate(pool.map(compute, query)):
            result[smiles] = row
            if progress and (i % 64 == 0 or i + 1 == len(query)): progress(i + 1, len(query), result)
    return result, {"fingerprint": "RDKit Morgan radius2 2048bits; default includeChirality=False",
                    "training_unique_smiles": len(training), "training_unparseable": len(training) - len(valid_training),
                    "query_unique_smiles": len(query), "comparisons": len(query) * len(valid_training),
                    "comparison_count_scope": "potential exhaustive pairs; exact bit-vector matches short-circuit at proven maximum1",
                    "exact_fingerprint_shortcuts": sum(s in fp and fp[s].ToBinary() in exact_fingerprints for s in query),
                    "rdkit_version": Chem.rdBase.rdkitVersion}


def audit_dataset(dataset_directory, *, protocols=PROTOCOLS, workers=4,
                  relation_directory="data/processed/202610/protein_relation", processed="data/processed/202610",
                  max_direct_protein_comparisons=2_000_000):
    """Append checksum-bound similarity sidecars, leaving frozen splits intact.

    Canonical warm full-pool refits use ``full_train`` against official test;
    other protocols use supervised train against val/cal/test. An expensive
    missing-table case becomes an explicit pending gap, never approximate data.
    """
    directory = Path(dataset_directory)
    dataset = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    pairs = directory / "pairs.parquet"
    if sha256(pairs) != dataset["artifact_sha256"]["pairs.parquet"]: raise ValueError("canonical similarity dataset changed")
    frame = pd.read_parquet(pairs)
    relation = _verified_relation(relation_directory, processed)
    output = {}
    for protocol in protocols:
        if protocol not in PROTOCOLS: raise ValueError("unknown similarity protocol")
        folder = directory / protocol
        source = folder / "assignments.parquet"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if sha256(source) != manifest["assignments_sha256"]: raise ValueError("similarity assignments changed")
        identity = {"schema": SCHEMA, "pairs_sha256": sha256(pairs), "assignments_sha256": sha256(source),
                    "protocol": protocol, "reference": "full_train" if manifest.get("official") else "train",
                    "relation_sha256": relation["metadata"]["sha256"] if relation else None}
        complete = folder / "similarity_manifest.json"
        artifact = folder / "nearest_training_similarity.parquet"
        if complete.exists():
            previous = json.loads(complete.read_text(encoding="utf-8"))
            if previous["identity"] != identity: raise ValueError("similarity audit identity changed")
            if previous["state"] == "complete":
                if sha256(artifact) != previous["artifact_sha256"]: raise ValueError("similarity artifact changed")
                output[protocol] = previous
                continue
        assigned = pd.read_parquet(source).merge(frame, on="pair_id", validate="one_to_one", suffixes=("", "_source"))
        train_mask = assigned.full_train if manifest.get("official") else assigned.partition.eq("train")
        training, evaluation = assigned[train_mask], assigned[~train_mask]
        if training.empty or evaluation.empty:
            payload = {"identity": identity, "state": "not_runnable", "reason": "empty supervised training or held-out rows"}
            write_json(complete, payload); output[protocol] = payload; continue
        started = time.perf_counter()
        def progress(stage):
            return lambda done, total, _: write_json(folder / "similarity_progress.json", {"stage": stage, "done": done, "total": total, "workers": workers})
        try:
            protein, protein_metadata = protein_nearest(evaluation.sequence, training.sequence, relation=relation,
                workers=workers, max_direct_comparisons=max_direct_protein_comparisons, progress=progress("protein"))
        except ValueError as exc:
            if "above budget" not in str(exc): raise
            payload = {"identity": identity, "state": "pending", "reason": str(exc), "elapsed_seconds": time.perf_counter() - started}
            write_json(complete, payload); output[protocol] = payload; continue
        # Prefer canonical standardized chemistry; preserve failed official raw
        # molecules and their status rather than dropping published test pairs.
        chemical_column = "standardized_smiles" if "standardized_smiles" in assigned else "smiles"
        train_chem = training[chemical_column].fillna(training.smiles)
        eval_chem = evaluation[chemical_column].fillna(evaluation.smiles)
        chemical, chemical_metadata = chemical_nearest(eval_chem, train_chem, workers=workers, progress=progress("chemical"))
        rows = evaluation[["pair_id", "partition"]].copy()
        rows["protein"] = [protein[s] for s in evaluation.sequence]
        rows["chemical"] = [chemical[s] for s in eval_chem]
        rows = pd.concat([rows.drop(columns=["protein", "chemical"]).reset_index(drop=True),
                          pd.DataFrame(rows.protein.tolist()), pd.DataFrame(rows.chemical.tolist())], axis=1)
        _locked_parquet(artifact, rows)
        payload = {"identity": identity, "state": "complete", "heldout_rows": len(rows), "training_rows": len(training),
                   "chemical": chemical_metadata, "protein": protein_metadata, "artifact_sha256": sha256(artifact),
                   "elapsed_seconds": time.perf_counter() - started,
                   "scope": "supervised entity exposure; these values do not establish unseen encoder pretraining or independent protein families"}
        write_json(complete, payload)
        output[protocol] = payload
    return output


def audit_cross_dataset_proteins(data_directory, *, datasets=("davis", "kiba", "bindingdb"), workers=2,
                                relation_directory="data/processed/202610/protein_relation",
                                processed="data/processed/202610", max_direct_comparisons=2_000_000):
    """Cross-dataset construct/family exposure, without conflating fold training.

    ``homolog40_reference_exposed`` is an operational >=40% identity / >=80%
    shorter-construct coverage flag. It does not claim that taxonomy, domains,
    or all protein families are absent when false. Dataset-wide membership is
    distinguished from supervised-partition membership in every manifest.
    """
    directory = Path(data_directory)
    source = {name: directory / name / "pairs.parquet" for name in datasets}
    identity = {"schema": SCHEMA, "dataset_sha256": {name: sha256(p) for name, p in source.items()},
                "definition": "semi-global identity>=.4 and coverage>=.8 of shorter construct"}
    output, manifest = directory / "cross_dataset_protein_similarity.parquet", directory / "cross_dataset_protein_manifest.json"
    if manifest.exists():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        if prior["identity"] != identity: raise ValueError("cross-dataset protein audit sources changed")
        if prior["state"] == "complete":
            if sha256(output) != prior["artifact_sha256"]: raise ValueError("cross-dataset protein audit artifact changed")
            return prior
    relation = _verified_relation(relation_directory, processed)
    frames = {name: pd.read_parquet(path, columns=["sequence"]) for name, path in source.items()}
    sequence_sets = {name: set(table.sequence) for name, table in frames.items()}
    rows, methods, gaps = [], {}, []
    for name in datasets:
        for other in datasets:
            if name == other: continue
            key = name + "_against_" + other
            try:
                result, metadata = protein_nearest(sequence_sets[name], sequence_sets[other], relation=relation,
                    workers=workers, max_direct_comparisons=max_direct_comparisons)
            except ValueError as exc:
                if "above budget" not in str(exc): raise
                gaps.append({"comparison": key, "reason": str(exc)})
                continue
            methods[key] = metadata
            for sequence, values in sorted(result.items()):
                maximum = values["maximum_training_protein_identity_coverage80"]
                rows.append({"dataset": name, "reference_dataset": other, "sequence_sha256": digest(sequence),
                             "exact_reference_construct_exposed": sequence in sequence_sets[other],
                             "maximum_reference_identity_coverage80": maximum,
                             "nearest_reference_sequence_sha256": values["nearest_training_sequence_sha256"],
                             "homolog40_reference_exposed": maximum is not None and maximum >= .4,
                             "protein_method": values["protein_method"]})
    payload = {"identity": identity, "state": "pending" if gaps else "complete", "gaps": gaps,
               "methods": methods, "rows": len(rows),
               "scope": "reference-dataset membership, not proof of supervised-fold exposure; fixed ESM-C historical pretraining remains unknown"}
    if not gaps:
        _locked_parquet(output, pd.DataFrame(rows))
        payload["artifact_sha256"] = sha256(output)
    write_json(manifest, payload)
    return payload
