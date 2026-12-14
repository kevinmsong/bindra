import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bindra.manuscript import followup_data as data
from bindra.manuscript import followup_similarity as similarity


def relation_for(sequences):
    from bindra.data.homology import EDGE_DTYPE, align_pair
    edges = []
    for i, a in enumerate(sequences):
        for j in range(i + 1, len(sequences)):
            result = align_pair(a, sequences[j])
            if result.identity >= .2:
                edges.append((i, j, result.identity, result.coverage, result.score, result.aligned_columns))
    n = len(sequences)
    computed = np.packbits(np.ones(n * (n - 1) // 2, dtype=np.uint8), bitorder="little")
    return {"edges": np.array(edges, dtype=EDGE_DTYPE), "computed": computed,
            "index": {s: i for i, s in enumerate(sequences)}, "n": n,
            "metadata": {"store_identity_floor": .2}, "provenance": {"toy": "exhaustive"}}


def test_curated_maximum_matches_direct_and_uncomputed_falls_back():
    query, training = ["MAAATAAA"], ["MAAAAAAA", "MCAAAAAA"]
    relation = relation_for([*query, *training])
    direct, _ = similarity.protein_nearest(query, training, workers=1)
    cached, metadata = similarity.protein_nearest(query, training, relation=relation, workers=1)
    assert metadata["direct_alignment_comparisons"] == 0
    assert cached[query[0]]["maximum_training_protein_identity_coverage80"] == pytest.approx(direct[query[0]]["maximum_training_protein_identity_coverage80"], abs=1e-7)
    assert cached[query[0]]["nearest_training_sequence_sha256"] == direct[query[0]]["nearest_training_sequence_sha256"]
    relation["computed"][:] = 0
    fallback, metadata = similarity.protein_nearest(query, training, relation=relation, workers=1)
    assert metadata["direct_alignment_comparisons"] == 2
    assert fallback == direct


def test_absent_edge_never_fabricates_zero_maximum():
    query, training = ["AAAA"], ["CCCC"]
    relation = relation_for([*query, *training])
    cached, metadata = similarity.protein_nearest(query, training, relation=relation, workers=1)
    direct, _ = similarity.protein_nearest(query, training, workers=1)
    assert cached == direct
    assert metadata["direct_alignment_comparisons"] == 1
    assert metadata["table_maxima_used"] == 0


def test_out_of_corpus_training_can_beat_table_maximum():
    query = ["MAAATAAA"]
    relation = relation_for([query[0], "MAAAAAAA"])
    result, metadata = similarity.protein_nearest(query, ["MAAAAAAA", "MAAATAAT"], relation=relation, workers=1)
    oracle, _ = similarity.protein_nearest(query, ["MAAAAAAA", "MAAATAAT"], workers=1)
    assert result[query[0]]["maximum_training_protein_identity_coverage80"] == pytest.approx(oracle[query[0]]["maximum_training_protein_identity_coverage80"], abs=1e-7)
    assert metadata["direct_alignment_comparisons"] == 1


def test_protein_budget_failure_not_partial_maximum():
    with pytest.raises(ValueError, match="no partial maximum"):
        similarity.protein_nearest(["MAAA"], ["MAAT"], max_direct_comparisons=0)


def test_identical_protein_requires_no_alignment():
    result, metadata = similarity.protein_nearest(["MAAA"], ["MAAA"], max_direct_comparisons=0)
    assert result["MAAA"]["maximum_training_protein_identity_coverage80"] == 1.
    assert metadata["direct_alignment_comparisons"] == 0


def test_chemical_exhaustive_tanimoto_and_parse_failure():
    result, metadata = similarity.chemical_nearest(["CCO", "CCN", "not_a_SMILES"], ["CCO", "CCCC"], workers=2)
    assert result["CCO"]["maximum_training_Morgan_Tanimoto"] == 1.
    assert 0 <= result["CCN"]["maximum_training_Morgan_Tanimoto"] < 1.
    assert result["not_a_SMILES"]["maximum_training_Morgan_Tanimoto"] is None
    assert result["not_a_SMILES"]["chemical_status"] == "unparseable_query"
    assert metadata["comparisons"] == 6


def test_exact_fingerprint_shortcut_preserves_exhaustive_hash_ties():
    result, metadata = similarity.chemical_nearest(["CCO"], ["CCO", "OCC"], workers=1)
    assert result["CCO"]["maximum_training_Morgan_Tanimoto"] == 1.
    assert result["CCO"]["nearest_training_chemical_sha256"] == min(data.digest("CCO"), data.digest("OCC"))
    assert metadata["exact_fingerprint_shortcuts"] == 1


def _write_relation(tmp_path):
    directory, processed = tmp_path / "relation", tmp_path / "processed"
    directory.mkdir(); processed.mkdir()
    sequences = ["MAAAAAAA", "MAAATAAA", "MCAAAAAA"]
    relation = relation_for(sequences)
    np.save(directory / "edges.npy", relation["edges"])
    np.save(directory / "computed.npy", relation["computed"])
    ids = [f"construct{i}" for i in range(3)]
    (directory / "sequence_ids.json").write_text(json.dumps(ids))
    pd.DataFrame({"construct_id": ids, "sequence_sha256": [data.digest(s) for s in sequences]}).to_parquet(processed / "target_constructs.parquet", index=False)
    pd.DataFrame({"sequence_sha256": [data.digest(s) for s in sequences], "sequence": sequences}).to_parquet(processed / "sequences_raw.parquet", index=False)
    checksum = hashlib.sha256()
    for name in ("edges.npy", "computed.npy", "sequence_ids.json"): checksum.update((directory / name).read_bytes())
    metadata = {"sha256": checksum.hexdigest(), "n_pairs": 3, "store_identity_floor": .2,
                "policy": {"alignment_mode": "semi_global", "substitution_matrix": "BLOSUM62", "open_gap_score": -11.,
                           "extend_gap_score": -1., "coverage_threshold": .8}}
    (directory / "relation_table.json").write_text(json.dumps(metadata))
    return directory, processed


def test_relation_validates_mapping_and_combined_content_hash(tmp_path):
    directory, processed = _write_relation(tmp_path)
    relation = similarity._verified_relation(directory, processed)
    assert len(relation["index"]) == 3
    assert similarity._computed_cross(relation, 0, [1, 2])
    with (directory / "edges.npy").open("ab") as handle: handle.write(b"modified")
    with pytest.raises(ValueError, match="checksum changed"):
        similarity._verified_relation(directory, processed)


def test_audit_sidecar_pending_budget_is_explicit(tmp_path, monkeypatch):
    frame = pd.DataFrame([
        {"pair_id": f"bindingdb:{i}:{j}", "smiles": "CCO" if i % 2 else "CCN", "sequence": "M" + "A" * j,
         "label": float(i), "scale": "pKd", "dataset": "bindingdb", "endpoint": "Kd",
         "identity_key": f"id{i}", "leakage_key": f"parent{i}", "scaffold_key": f"scaffold{i}"}
        for i in range(20) for j in range(1, 21)])
    frame.attrs["source_manifest"] = {"source_files": {"toy": "sha"}}
    frame.attrs["exclusions"] = pd.DataFrame(columns=["pair_id", "followup_exclusion_reason"])
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: frame.copy())
    prepared = data.prepare_dataset("bindingdb", tmp_path / "data", exposure=False)
    result = similarity.audit_dataset(Path(prepared["pairs"]).parent, protocols=["cold_protein"],
        relation_directory=tmp_path / "missing", max_direct_protein_comparisons=0)
    assert result["cold_protein"]["state"] == "pending"
    assert not (Path(prepared["pairs"]).parent / "cold_protein/nearest_training_similarity.parquet").exists()
    result = similarity.audit_dataset(Path(prepared["pairs"]).parent, protocols=["cold_protein"],
        relation_directory=tmp_path / "missing", max_direct_protein_comparisons=1_000)
    assert result["cold_protein"]["state"] == "complete"
    assert result["cold_protein"]["heldout_rows"] > 0


def test_cross_dataset_protein_exposure_is_source_bound_and_scope_qualified(tmp_path, monkeypatch):
    sequences = {"davis": ["MAAAAAAA", "MAAATAAA"], "kiba": ["MAAAAAAA"], "bindingdb": ["MWWWWWWW"]}
    for name, values in sequences.items():
        (tmp_path / name).mkdir()
        pd.DataFrame({"sequence": values}).to_parquet(tmp_path / name / "pairs.parquet", index=False)
    monkeypatch.setattr(similarity, "_verified_relation", lambda *a, **k: None)
    manifest = similarity.audit_cross_dataset_proteins(tmp_path, workers=1)
    assert manifest["state"] == "complete"
    assert "not proof of supervised-fold exposure" in manifest["scope"]
    rows = pd.read_parquet(tmp_path / "cross_dataset_protein_similarity.parquet")
    same = rows[(rows.dataset == "davis") & (rows.reference_dataset == "kiba") & (rows.sequence_sha256 == data.digest("MAAAAAAA"))].iloc[0]
    assert same.exact_reference_construct_exposed and same.homolog40_reference_exposed
    assert same.maximum_reference_identity_coverage80 == 1.
    assert similarity.audit_cross_dataset_proteins(tmp_path, workers=1) == manifest
    pd.DataFrame({"sequence": ["changed"]}).to_parquet(tmp_path / "davis/pairs.parquet", index=False)
    with pytest.raises(ValueError, match="sources changed"):
        similarity.audit_cross_dataset_proteins(tmp_path, workers=1)
