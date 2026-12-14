"""Meaningful protocol, scale, provenance and resumability checks; CPU only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bindra.manuscript import followup_data as data


def toy(n_drugs=40, n_proteins=40, dataset="bindingdb"):
    return pd.DataFrame([
        {"pair_id": f"{dataset}:{i}:{j}", "smiles": f"C{'C' * (i % 7)}", "sequence": f"M{'A' * (j+2)}",
         "label": float(i % 5 + j % 3), "scale": "KIBA_score" if dataset == "kiba" else "pKd",
         "dataset": dataset, "endpoint": "KIBA" if dataset == "kiba" else "Kd",
         "identity_key": f"id{i}", "leakage_key": f"parent{i}", "scaffold_key": f"scaffold{i//2}"}
        for i in range(n_drugs) for j in range(n_proteins)])


@pytest.mark.parametrize("protocol", data.PROTOCOLS)
def test_deterministic_complete_and_order_independent(protocol):
    frame = toy()
    assigned, excluded, manifest = data.build_splits(frame, protocol)
    permuted, rejected, second = data.build_splits(frame.sample(frac=1, random_state=3), protocol)
    assert assigned.set_index("pair_id").partition.to_dict() == permuted.set_index("pair_id").partition.to_dict()
    assert set(excluded.pair_id) == set(rejected.pair_id)
    assert len(assigned) + len(excluded) == len(frame)
    assert manifest["audit"]["passed"]
    assert manifest["counts"] == second["counts"]
    assert manifest["calibration_eligible"]


def test_cold_drug_is_parent_only_and_scaffold_distinct():
    frame = toy(100, 4)
    assigned, _, _ = data.build_splits(frame, "cold_drug")
    rows = assigned.merge(frame, on="pair_id")
    assert rows.groupby("leakage_key").partition.nunique().max() == 1
    # A real difference in allowed relations: shared scaffold may straddle an
    # identity-cold protocol, but must never straddle the scaffold protocol.
    assert (rows.groupby("scaffold_key").partition.nunique() > 1).any()
    scaffold, _, _ = data.build_splits(frame, "scaffold")
    assert scaffold.merge(frame, on="pair_id").groupby("scaffold_key").partition.nunique().max() == 1


def test_normalized_parent_variants_and_duplicate_constructs_stay_together():
    frame = toy()
    frame.loc[frame.identity_key.eq("id1"), "leakage_key"] = "parent0"
    for protocol in ("warm", "cold_drug", "scaffold", "cold_both"):
        assigned, _, _ = data.build_splits(frame, protocol)
        rows = assigned.merge(frame, on="pair_id")
        if protocol == "warm":
            assert rows.groupby(["leakage_key", "sequence"]).partition.nunique().max() == 1
        else:
            assert rows.groupby("leakage_key").partition.nunique().max() == 1


def test_real_standardization_distinguishes_identity_parent_and_scaffold():
    smiles = ["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "CC(=O)[O-].[Na+]", "CC(=O)O", "Cc1ccccc1", "CCc1ccccc1"]
    keys = data.chemical_keys(smiles).set_index("smiles")
    assert keys.loc[smiles[0], "identity_key"] != keys.loc[smiles[1], "identity_key"]
    assert keys.loc[smiles[0], "leakage_key"] == keys.loc[smiles[1], "leakage_key"]
    assert keys.loc[smiles[2], "leakage_key"] == keys.loc[smiles[3], "leakage_key"]
    assert keys.loc[smiles[4], "leakage_key"] != keys.loc[smiles[5], "leakage_key"]
    assert keys.loc[smiles[4], "scaffold_key"] == keys.loc[smiles[5], "scaffold_key"]


def test_cold_both_quarantines_cross_edges_and_targets_retained_ratio():
    frame = toy(100, 100)
    assigned, excluded, manifest = data.build_splits(frame, "cold_both")
    assert len(excluded) > len(assigned)
    assert assigned.drug_partition.eq(assigned.protein_partition).all()
    assert excluded.drug_partition.ne(excluded.protein_partition).all()
    retained = assigned.partition.value_counts(normalize=True)
    for partition, target in zip(data.PARTITIONS, data.FRACTIONS):
        assert abs(retained[partition] - target) < .025
    assert np.isclose(sum(manifest["axis_fractions_nominal"].values()), 1)
    rows = assigned.merge(frame, on="pair_id")
    assert rows.groupby("sequence").partition.nunique().max() == 1
    assert rows.groupby("leakage_key").partition.nunique().max() == 1


@pytest.mark.parametrize("protocol,key", [("cold_drug", "leakage_key"), ("cold_protein", "sequence"), ("scaffold", "scaffold_key")])
def test_leakage_recomputed_independently(protocol, key):
    frame = toy()
    assigned, excluded, _ = data.build_splits(frame, protocol)
    rows = assigned.merge(frame, on="pair_id")
    group = rows.groupby(key).filter(lambda x: len(x) > 1).iloc[:2]
    bad = assigned.copy()
    bad.loc[bad.pair_id.eq(group.iloc[0].pair_id), "partition"] = "test"
    bad.loc[bad.pair_id.eq(group.iloc[1].pair_id), "partition"] = "val"
    with pytest.raises(ValueError, match="leakage"):
        data.audit_splits(frame, bad, excluded, protocol)


def test_cold_both_incorrect_quarantine_rejected():
    frame = toy()
    assigned, excluded, _ = data.build_splits(frame, "cold_both")
    excluded.loc[excluded.index[0], "protein_partition"] = excluded.iloc[0].drug_partition
    with pytest.raises(ValueError, match="noncross edge"):
        data.audit_splits(frame, assigned, excluded, "cold_both")


def test_unmapped_official_chemistry_preserved_warm_quarantined_cold():
    frame = toy(dataset="davis")
    frame["official_pair_index"] = np.arange(len(frame))
    frame["official_fold"] = np.arange(len(frame)) % 5
    frame["official_test"] = np.arange(len(frame)) % 6 == 0
    frame.loc[0, ["identity_key", "leakage_key", "scaffold_key"]] = None
    warm, rejected, _ = data.build_splits(frame, "warm")
    assert frame.iloc[0].pair_id in set(warm.pair_id)
    assert rejected.empty
    cold, rejected, _ = data.build_splits(frame, "cold_drug")
    assert frame.iloc[0].pair_id not in set(cold.pair_id)
    assert rejected.iloc[0].exclusion_reason == "unmapped_chemical_normalization"


@pytest.mark.parametrize("name,n_test", [("davis", 5010), ("kiba", 19709)])
def test_published_observed_cell_indexing_and_test_order(name, n_test, monkeypatch):
    if not Path(f"data/external/{name}/Y").exists(): pytest.skip("official local dataset unavailable")
    from bindra.manuscript.protocol import load_benchmark
    official = load_benchmark(name)
    # This test targets indexing independently of RDKit chemistry throughput.
    monkeypatch.setattr(data, "chemical_keys", lambda values: pd.DataFrame({
        "smiles": sorted(set(values)), "identity_key": sorted(set(values)),
        "leakage_key": sorted(set(values)), "scaffold_key": sorted(set(values))}))
    frame = data.load_dataset(name)
    assert len(official.test) == n_test
    np.testing.assert_array_equal(frame.official_pair_index, official.frame.pair_id)
    np.testing.assert_array_equal(frame.label, official.frame.label)
    assert frame.pair_id.iloc[official.test].tolist() == [f"{name}:{i}" for i in official.test]
    assigned, rejected, policy = data.build_splits(frame, "warm")
    assert policy["calibration_eligible"] is False
    assert assigned.full_train.sum() == len(official.train)
    assert assigned.loc[assigned.partition.eq("test"), "official_pair_index"].tolist() == sorted(official.test)
    assert policy["scale"] == ("pKd" if name == "davis" else "KIBA_score")
    corrupted = assigned.copy()
    corrupted.loc[corrupted.partition.eq("test").idxmax(), "partition"] = "train"
    with pytest.raises(ValueError, match="official warm test"):
        data.audit_splits(frame, corrupted, rejected, "warm")


def test_kiba_scale_cannot_be_interpreted_as_pkd():
    frame = toy(dataset="kiba")
    frame["scale"] = "pKd"
    with pytest.raises(ValueError, match="scale"):
        data.validate_frame(frame)


def test_bindingdb_exact_eligibility_replicates_and_provenance(tmp_path):
    processed = tmp_path / "curated"
    (processed / "observations").mkdir(parents=True)
    (processed / "ligands").mkdir()
    source = pd.DataFrame([
        {"observation_id": f"obs{i}", "endpoint": endpoint, "is_exact": exact, "is_censored": not exact,
         "primary_regression_eligible": eligible, "p_value": p, "identity_key": "id", "leakage_key": "parent",
         "scaffold_key": "scaffold", "sequence_sha256": "seq", "replicate_group_id": "group",
         "article_doi": "10.example/source", "raw_value_cell": str(p), "comparability_group_id": "assay-proxy"}
        for i, (endpoint, exact, eligible, p) in enumerate([
            ("Kd", True, True, 6.), ("Kd", True, True, 8.), ("Kd", False, True, 9.),
            ("Kd", True, False, 5.), ("Ki", True, True, 7.)])])
    source.to_parquet(processed / "observations/chunk.parquet", index=False)
    pd.DataFrame([{"identity_key": "id", "standardized_smiles": "CCO", "status": "OK"}]).to_parquet(processed / "ligands/chunk.parquet", index=False)
    pd.DataFrame([{"sequence_sha256": "seq", "sequence": "MAAA"}]).to_parquet(processed / "sequences_raw.parquet", index=False)
    frame = data.load_dataset("bindingdb", processed=processed)
    assert frame.label.tolist() == [7.]
    assert frame.n_exact_source_measurements.tolist() == [2]
    assert frame.article_doi.iloc[0] == "10.example/source"
    assert set(json.loads(frame.source_observation_ids.iloc[0])) == {"obs0", "obs1"}
    assert len(frame.attrs["measurements"]) == 4
    assert len(frame.attrs["exclusions"]) == 2
    assert set(frame.attrs["exclusions"].followup_exclusion_reason) == {"nonexact_or_censored", "not_primary_regression_eligible"}


def test_exposure_unknown_is_not_clean(tmp_path):
    frame = toy(3, 2)
    reference = frame.iloc[:1]
    audit, metadata = data.exposure_audit(frame, {"reference": reference}, pretraining_manifest=tmp_path / "missing.json")
    assert audit.ligand_pretraining_exact_smiles_exposed.isna().all()
    assert audit.reference_normalized_pair_exposed.iloc[0]
    assert "unknown" in metadata["protein_pretraining_exposure"]


def test_similarity_exhaustive_and_protein_budget_has_no_fake_results():
    frame = toy(2, 2)
    # Chemically different simple valid SMILES and short homologous sequences.
    frame.loc[frame.identity_key.eq("id0"), "smiles"] = "CCO"
    frame.loc[frame.identity_key.eq("id1"), "smiles"] = "CCN"
    assignments = frame[["pair_id"]].copy()
    assignments["partition"] = ["train", "test", "test", "test"]
    result = data.nearest_training_similarity(frame, assignments)
    assert len(result) == 3
    assert result.maximum_training_Morgan_Tanimoto.between(0, 1).all()
    assert result.maximum_training_protein_identity_coverage80.between(0, 1).all()
    with pytest.raises(ValueError, match="no approximate nearest"):
        data.nearest_training_similarity(frame, assignments, max_protein_comparisons=0)


def test_preparation_immutable_resume_and_source_change(tmp_path, monkeypatch):
    frame = toy()
    frame.attrs["source_manifest"] = {"source_files": {"source": "sha"}}
    frame.attrs["exclusions"] = pd.DataFrame(columns=["pair_id", "followup_exclusion_reason"])
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: frame.copy())
    first = data.prepare_dataset("bindingdb", tmp_path, exposure=False)
    assert Path(first["pairs"]).exists()
    assert len(first["protocols"]) == 5
    assert data.prepare_dataset("bindingdb", tmp_path, exposure=False) == first
    frame.loc[0, "label"] += 1
    with pytest.raises(ValueError, match="policy/sources differ"):
        data.prepare_dataset("bindingdb", tmp_path, exposure=False)


def test_interrupted_preparation_resumes_matching_identity(tmp_path, monkeypatch):
    frame = toy()
    frame.attrs["source_manifest"] = {"source_files": {"source": "sha"}}
    frame.attrs["exclusions"] = pd.DataFrame(columns=["pair_id", "followup_exclusion_reason"])
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: frame.copy())
    first = data.prepare_dataset("bindingdb", tmp_path, exposure=False)
    Path(first["manifest"]).unlink()  # Simulate only the final commit missing.
    second = data.prepare_dataset("bindingdb", tmp_path, exposure=False)
    assert first == second
    pairs = pd.read_parquet(first["pairs"])
    pairs.loc[0, "label"] += 1
    pairs.to_parquet(first["pairs"], index=False)
    with pytest.raises(ValueError, match="immutable prepared artifact"):
        data.prepare_dataset("bindingdb", tmp_path, exposure=False)
