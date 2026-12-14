"""CPU toy member exercises the real bridge/export/resume study path."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from bindra.encoders.kpgt_graph import featurize_kpgt
from bindra.encoders.ligand_arm import FusionTokens
from bindra.manuscript.followup_explanation_study import (
    ExplanationPolicy, _donors, _member_features, downstream_from_member, execute_case, run,
)
from bindra.manuscript.followup_models import FollowupModel, FollowupModelConfig


class ToyBackbone(nn.Module):
    """Original six-readout forward, independently composed of trained modules."""
    def __init__(self, research):
        super().__init__()
        cfg = research.config
        self.config = SimpleNamespace(
            protein_dim=cfg.protein_dim, ligand=SimpleNamespace(token_dim=cfg.ligand_dim, graph_components=cfg.graph_components),
            model_dim=cfg.model_dim, cross_attention_layers=cfg.cross_attention_layers,
            cross_attention_heads=cfg.cross_attention_heads, feedforward_multiplier=cfg.feedforward_multiplier,
            pool_heads=cfg.pool_heads, film_bottleneck=cfg.film_bottleneck, dropout=cfg.dropout,
            film_conditioning=True, attention_pooling=True, split_graph_readout=True, assay_conditioning=False,
            adapter_bottleneck=None, protein_layers=1)
        self.adapters, self.film, self.fusion = research.adapters, research.film, research.fusion
        self.protein_pool, self.ligand_pool = research.protein_pool, research.ligand_pool

    def forward(self, protein, mask, graph, *, need_attention=False):
        encoded = FusionTokens(graph.tokens, graph.mask, graph.graph_states, graph.physical)
        adapted = self.adapters(protein, encoded.tokens, encoded.graph_states)
        conditioned = self.film(adapted["protein"], adapted["ligand"], adapted["ligand_graph"])
        fused = self.fusion(*conditioned, mask, encoded.token_mask, need_attention=need_attention)
        representation = torch.cat((self.protein_pool(fused.protein, mask),
            self.ligand_pool(fused.ligand, encoded.token_mask), adapted["ligand_graph"],
            self.protein_pool(adapted["protein"], mask)), dim=-1)
        return SimpleNamespace(pair_representation=representation, fusion=fused, ligand_tokens=encoded)


class ToySession:
    def __init__(self):
        torch.manual_seed(9)
        research = FollowupModel(FollowupModelConfig(protein_dim=4, ligand_dim=4, graph_components=(4, 4, 4),
            model_dim=8, cross_attention_layers=1, cross_attention_heads=2, pool_heads=2,
            film_bottleneck=8, score_hidden=8, dropout=0)).eval()
        self.model = nn.Module()
        self.model.backbone, self.model.score = ToyBackbone(research), research.score
        self.model.eval().requires_grad_(False)
        self._parts, self.graphs = {}, {}
        self.forbid_compute = False

    def _model(self, index):
        assert not self.forbid_compute, "resume performed model computation"
        assert index == 0
        return self.model

    def _protein(self, index, sequence):
        seed = int(hashlib.sha256(sequence.encode()).hexdigest()[:8], 16)
        return (torch.randn(1, len(sequence), 4, generator=torch.Generator().manual_seed(seed)),
                torch.ones(1, len(sequence), dtype=torch.bool))

    def _graphs(self, smiles):
        text = smiles[0]
        if text not in self._parts:
            graph = featurize_kpgt(text)
            self._parts[text] = SimpleNamespace(graph=graph)
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            generator = torch.Generator().manual_seed(seed)
            self.graphs[text] = SimpleNamespace(tokens=torch.randn(1, len(graph.vavn), 4, generator=generator),
                mask=torch.ones(1, len(graph.vavn), dtype=torch.bool), physical=torch.from_numpy((graph.vavn <= 0)[None]),
                graph_states=torch.randn(1, 12, generator=generator))
        return self.graphs[text]


def metadata(smiles="CCO", sequence="AGQ", pdb="TOY1"):
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles)
    return {"sequence": sequence, "smiles": smiles, "pdb_id": pdb, "component": "LIG",
        "protein_author_chain": "A", "atom_names_in_smiles_order": [f"A{i}" for i in range(molecule.GetNumAtoms())],
        "residue_mapping": [{"sequence_index": i, "auth_seq_id": str(10 + i), "pdb_seq_num": str(10 + i),
            "insertion_code": "A" if i == 1 else ".", "deposited_residue": "ALA",
            "observed_residue_names": ["ALA"]} for i in range(len(sequence))]}


def test_one_member_toy_pipeline_exports_all_paths_swaps_and_verifiable_resume(tmp_path):
    session = ToySession()
    bridge, audit = downstream_from_member(session.model)
    assert audit["all_destination_keys_copied"]
    assert not audit["unused_legacy_heads_loaded"]
    assert audit["parameter_mapping"]["score.0.weight"] == "score.0.weight"
    assert audit["parameter_mapping"]["adapters.protein.projection.weight"].startswith("backbone.adapters.")
    case = metadata()
    donor = metadata("c1ccccc1", "MNSR", "TOY2")
    _, score, _, _ = _member_features(session, 0, case)
    policy = ExplanationPolicy(step_counts=(4, 8), completeness_absolute_pKd=10,
                               fractions=(.2,), random_controls=2)
    kwargs = dict(identity={"seed": 20261001, "test": "explicitly_synthetic_CPU"},
                  frozen_prediction=float(score[0]), policy=policy)
    result = execute_case(session, 0, bridge, case, donor, np.full((3, 3), 3.), tmp_path, **kwargs)
    assert result["forward_audit"]["FP32_forward_difference_pKd"] == 0
    assert result["n_perturbation_rows"] == 40  # 5 branches * 4 controls * 2 attribution methods
    assert result["mapping"]["n_atoms"] == 3
    assert set(result["mapping"]["global_branch_IG_signed_sum_pKd"]) == {"fingerprint", "descriptors", "physical_mean"}
    swaps = result["swap_controls"]
    assert swaps["ligand"]["comparison"]["axis"] == "protein_residue"
    assert swaps["target"]["comparison"]["axis"] == "ligand_atom"
    assert swaps["target"]["comparison"]["target_independent_ligand_tokens_identical"]
    complete = json.loads((tmp_path/"complete.json").read_text())
    attempt = tmp_path/complete["report"]
    tokens = pd.read_csv(attempt.parent/"token_attributions.csv")
    globals_ = pd.read_csv(attempt.parent/"global_attributions.csv")
    assert tokens.query("token_kind == 'knowledge'").assigned_to_atoms.eq(False).all()
    assert globals_.assigned_to_atoms.eq(False).all()
    assert len(tokens.query("token_kind == 'knowledge'")) == 2
    residues = pd.read_csv(attempt.parent/"residue_attributions.csv")
    assert residues.insertion_code.iloc[1] == "A"
    assert len(complete["artifacts"]) >= 15
    session.forbid_compute = True
    assert execute_case(session, 0, bridge, case, donor, np.full((3, 3), 3.), tmp_path, **kwargs) == result
    (attempt.parent/"native_attention.npz").write_bytes(b"corrupted artifact")
    with pytest.raises(ValueError, match="changed or missing"):
        execute_case(session, 0, bridge, case, donor, np.full((3, 3), 3.), tmp_path, **kwargs)


def test_historical_score_audit_failure_is_exported_without_completion(tmp_path):
    session = ToySession()
    bridge, _ = downstream_from_member(session.model)
    case = metadata()
    _, score, _, _ = _member_features(session, 0, case)
    with pytest.raises(ValueError, match="prediction audit failed"):
        execute_case(session, 0, bridge, case, metadata("c1ccccc1", "MNSR"), np.full((3, 3), 3.), tmp_path,
                     identity={"test": True}, frozen_prediction=float(score[0]) + 1)
    assert not (tmp_path/"complete.json").exists()
    audit = list(tmp_path.glob("attempt-*/forward_audit.json"))
    assert len(audit) == 1
    assert not json.loads(audit[0].read_text())["historical_BF16_engineering_bound_passed"]


def test_gpu_dependency_gate_runs_before_session_construction(tmp_path):
    predecessor = tmp_path/"old"
    predecessor.mkdir()
    (predecessor/"status.json").write_text(json.dumps({"steps": {"generator": {"state": "running"}}}))
    with pytest.raises(RuntimeError, match="queued until predecessor"):
        run(tmp_path/"new", device="cuda:0", predecessor_root=predecessor)
    assert not (tmp_path/"new/explanations").exists()


def test_donor_selection_is_outcome_independent_and_requires_different_entities():
    cases = [{"folder": "a", "target": "one"}, {"folder": "b", "target": "two"}, {"folder": "c", "target": "three"}]
    data = {"a": metadata(), "b": metadata("CCO", "MN"), "c": metadata("c1ccccc1", "MNST")}
    donors = _donors(cases, data)
    assert donors["a"] == "c"  # b has a different target but identical chemistry
    assert donors == _donors(cases, data)


def test_downstream_bridge_refuses_changed_historical_configuration():
    session = ToySession()
    session.model.backbone.config.assay_conditioning = True
    with pytest.raises(ValueError, match="unsupported historical"):
        downstream_from_member(session.model)
