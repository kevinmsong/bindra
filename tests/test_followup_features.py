"""Frozen cache identity/layout tests and an opt-in real CPU encoder smoke."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript.followup_features import FrozenFeatureStore, SCHEMA, digest


def fixture_store(out):
    out.mkdir()
    manifest = {"schema": SCHEMA, "protein_contract": {"weights": "original-esmc-fixture"},
                "ligand_checkpoint_sha256": "original-five-epoch-light-fixture"}
    (out / "manifest.json").write_text(json.dumps(manifest))
    for name in ("protein", "ligand"):
        (out / name).mkdir()
    for seq, length, value in (("ABC", 3, 2.), ("ABCDE", 5, 7.)):
        torch.save({"schema": SCHEMA, "input_sha256": digest(seq),
                    "encoder_identity": manifest["protein_contract"],
                    "features": torch.full((length, 1152), value)},
                   out / "protein" / (digest(seq) + ".pt"))
    for smiles, count, value in (("CCO", 4, 3.), ("Cc1ccccc1", 9, 11.)):
        torch.save({"schema": SCHEMA, "input_sha256": digest(smiles),
                    "encoder_identity": manifest["ligand_checkpoint_sha256"],
                    "tokens": torch.full((count, 96), value),
                    "physical_mask": torch.arange(count) < count - 2,
                    "graph_states": torch.arange(288).float() + value,
                    "token_types": ["bond"] * (count - 2) + ["knowledge"] * 2},
                   out / "ligand" / (digest(smiles) + ".pt"))
    return FrozenFeatureStore(out, protein_limit=1, ligand_limit=1)


def test_batch_preserves_pair_order_full_tokens_and_distinct_physical_mask(tmp_path):
    store = fixture_store(tmp_path / "features")
    frame = pd.DataFrame({"pair_id": ["second", "first"],
                          "sequence": ["ABCDE", "ABC"], "smiles": ["Cc1ccccc1", "CCO"]})
    batch = store.batch(frame, "cpu")
    assert batch.protein_features.shape == (2, 5, 1152)
    assert batch.ligand_tokens.shape == (2, 9, 96)
    assert batch.graph_states.shape == (2, 288)
    torch.testing.assert_close(batch.protein_features[:, 0, 0], torch.tensor([7., 2.]))
    torch.testing.assert_close(batch.ligand_tokens[:, 0, 0], torch.tensor([11., 3.]))
    assert batch.protein_mask.sum(1).tolist() == [5, 3]
    assert batch.ligand_mask.sum(1).tolist() == [9, 4]
    assert batch.physical_mask.sum(1).tolist() == [7, 2]
    assert not (batch.physical_mask & ~batch.ligand_mask).any()
    assert (batch.ligand_mask & ~batch.physical_mask).sum(1).tolist() == [2, 2]
    assert torch.count_nonzero(batch.protein_features[1, 3:]) == 0
    assert torch.count_nonzero(batch.ligand_tokens[1, 4:]) == 0
    # LRU eviction cannot change ordering or values on a repeated read.
    again = store.batch(frame.iloc[::-1], "cpu")
    torch.testing.assert_close(again.graph_states, batch.graph_states.flip(0))


@pytest.mark.parametrize("field,value,match", [
    ("schema", "another-feature-schema", "schema"),
    ("input_sha256", "wrong-molecule", "input"),
    ("encoder_identity", "Davis-supervised-member", "encoder identity"),
])
def test_cache_entry_rejects_stale_identity_or_schema(tmp_path, field, value, match):
    store = fixture_store(tmp_path / "features")
    path = store.directory / "ligand" / (digest("CCO") + ".pt")
    payload = torch.load(path, weights_only=False)
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises(ValueError, match=match):
        store.ligand("CCO")


def test_store_refuses_unknown_manifest_schema(tmp_path):
    store = fixture_store(tmp_path / "features")
    path = store.directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema"] = "unsupported"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema"):
        FrozenFeatureStore(store.directory)


def run_real_encoder_smoke(output):
    """Run explicitly; synthetic/unit checks never load or train real encoders.

    Reuse a known original Davis protein cache and load only LiGhT on CPU.
    ESM-C instantiation and CUDA lazy initialization are made fatal deliberately.
    Exports are verification artifacts, not affinity/generator experimental fits.
    """
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig, _token_types, _token_to_bond
    from bindra.features.cache import ProteinFeatureCache
    from bindra.manuscript import followup_features as module
    from bindra.manuscript.artifacts import sha256, write_json
    from rdkit import Chem

    output = Path(output)
    assert not torch.cuda.is_initialized(), "smoke process must start without CUDA"
    proteins = json.loads(Path("data/external/davis/proteins.txt").read_text())
    sequence = next(iter(proteins.values()))
    caches = [ProteinFeatureCache(p) for p in (
        "data/cache/proteins", "data/cache/proteins_external", "data/cache/proteins_manuscript")
        if (Path(p) / "index.json").exists()]
    assert any(cache.metadata.cache_key(sequence) in cache for cache in caches), (
        "known original Davis protein feature must exist; do not instantiate ESM-C")
    payload = torch.load(module.PRETRAIN, map_location="cpu", weights_only=False, mmap=True)
    assert payload["epoch"] == 5
    checkpoint_epoch = int(payload["epoch"])
    prototype = KPGTLigandArmModule(KPGTConfig.mini())
    expected_shapes = prototype.module.state_dict()
    state = payload["model_state_dict"]
    assert set(state) == set(expected_shapes), "original pretraining stores the inner module, not its wrapper"
    assert all(state[name].shape == expected_shapes[name].shape for name in state)
    prototype.module.load_state_dict(state, strict=True)
    prototype.eval().requires_grad_(False)
    state_keys = len(state)
    ligand_parameters = sum(p.numel() for p in prototype.module.parameters())
    del payload, state, expected_shapes
    smiles = ["CCO", "Cc1ccccc1"]
    frame = pd.DataFrame({"pair_id": ["encoder-smoke-ethanol", "encoder-smoke-toluene"],
                          "sequence": [sequence] * 2, "smiles": smiles})
    def forbid_cuda():
        raise AssertionError("encoder smoke attempted CUDA initialization")
    with patch("bindra.encoders.protein_esmc.ESMCProteinEncoder", side_effect=AssertionError(
            "known cached protein must not instantiate ESM-C600M")), \
         patch.object(torch.cuda, "_lazy_init", forbid_cuda), \
         patch.object(torch.cuda, "is_available", return_value=False):
        store = module.prepare(frame, output / "features", device="cpu")
        batch = store.batch(frame, "cpu")
    assert batch.protein_features.shape == (2, len(sequence), 1152)
    assert batch.ligand_tokens.shape[-1] == 96
    assert batch.graph_states.shape == (2, 288)
    assert not torch.cuda.is_initialized()
    builder = LigandBatchBuilder.for_config(KPGTConfig.mini())
    rows = []
    for row, text in enumerate(smiles):
        entry = store.ligand(text)
        graph = builder.featurize(text).graph
        kinds = _token_types(graph)
        assert tuple(entry["token_types"]) == tuple(kinds)
        assert tuple(entry["token_to_bond"]) == _token_to_bond(graph)
        assert tuple(tuple(atoms) for atoms in entry["token_to_atom"]) == graph.triplet_to_atoms
        assert len(kinds) == int(batch.ligand_mask[row].sum())
        assert entry["tokens"].shape == (len(kinds), 96)
        assert entry["graph_states"].shape == (288,)
        expected = torch.tensor([kind.is_physical for kind in kinds])
        torch.testing.assert_close(entry["physical_mask"], expected, rtol=0, atol=0)
        with torch.inference_mode():
            fresh = prototype.encode_for_fusion(prototype.collate_smiles([text]))
        torch.testing.assert_close(fresh.tokens[0, fresh.token_mask[0]].to(torch.bfloat16),
                                   entry["tokens"], rtol=0, atol=0)
        torch.testing.assert_close(fresh.graph_states[0].to(torch.bfloat16),
                                   entry["graph_states"], rtol=0, atol=0)
        mol = Chem.MolFromSmiles(text)
        assert int(expected.sum()) == mol.GetNumBonds()
        assert graph.num_atoms == mol.GetNumAtoms()
        rows.append({"smiles": text, "tokens": len(kinds), "physical_tokens": int(expected.sum()),
                     "knowledge_tokens": int((~expected).sum()), "atoms": graph.num_atoms,
                     "token_width": 96, "global_readout_width": 288,
                     "token_types": [str(kind) for kind in kinds],
                     "token_to_bond": list(entry["token_to_bond"]),
                     "token_to_atom": [list(atoms) for atoms in entry["token_to_atom"]],
                     "independent_reencode_bitwise_bf16": True,
                     "exact_token_atom_and_bond_mapping": True})
    report = {"state": "passed", "kind": "CPU encoder verification; no experimental training",
              "ligand_pretraining_epochs": checkpoint_epoch,
              "ligand_checkpoint_sha256": sha256(module.PRETRAIN),
              "checkpoint_inner_module_shapes_match": True,
              "checkpoint_state_keys": state_keys, "ligand_encoder_parameters": ligand_parameters,
              "producer_source_sha256": sha256(Path(module.__file__)),
              "validation_source_sha256": sha256(Path(__file__)),
              "protein_sequence_sha256": digest(sequence), "protein_residues": len(sequence),
              "protein_encoder_loaded": False, "cuda_initialized": False, "ligands": rows,
              "feature_manifest_sha256": sha256(output / "features/manifest.json"),
              "cache_file_sha256": {str(path.relative_to(output)): sha256(path)
                                     for path in (output / "features").rglob("*.pt")}}
    write_json(output / "complete.json", report)
    return report


@pytest.mark.skipif(os.environ.get("BINDRA_ENCODER_ASSET_SMOKE") != "1",
                    reason="real CPU pretrained-asset verification is explicitly invoked")
def test_real_five_epoch_checkpoint_cache_producer(tmp_path):
    report = run_real_encoder_smoke(tmp_path / "real-smoke")
    assert report["state"] == "passed"
