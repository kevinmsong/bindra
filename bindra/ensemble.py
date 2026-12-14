"""Frozen Davis benchmark ensemble; never routes through unused endpoint heads.

The three latent spaces remain separate. Only predictions and physically aligned
attention matrices are averaged. Legacy multi-endpoint inference lives in platform.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import OrderedDict
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math

import numpy as np
import torch

from bindra.manuscript.artifacts import sha256, timestamp, write_json

SEEDS = (20261001, 20261002, 20261003)
SCHEMA = "bindra-davis-ensemble-v1"
FEATURE_SCHEMA = "bindra-ensemble-clean-seed-v1"
DEFAULT_BENCHMARK = Path("runs/manuscript/20261012/broad-esmc-last")


def identity_digest(manifest):
    """Portable identity: paths and timestamps do not alter model semantics."""
    identity = {k: manifest[k] for k in ("kind", "scale", "aggregation", "feature_schema")}
    identity["members"] = [{k: m[k] for k in ("seed", "sha256")} for m in manifest["members"]]
    identity["upstream_contract"] = manifest["upstream_contract"]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def freeze_ensemble(out, benchmark_root=DEFAULT_BENCHMARK):
    """Pin existing final weights without copying or modifying any checkpoint."""
    benchmark_root = Path(benchmark_root).resolve()
    members = []
    for seed in SEEDS:
        directory = benchmark_root / "davis/optimization/final" / f"seed-{seed}"
        checkpoint = directory / "last.pt"
        metrics = json.loads((directory / "metrics.json").read_text())
        digest = sha256(checkpoint)
        if digest != metrics["checkpoint_sha256"] or not (directory / "complete.json").exists():
            raise ValueError("incomplete or changed frozen Davis member")
        members.append({"seed": seed, "path": str(checkpoint), "sha256": digest,
                        "predictions": str(directory / "test_predictions.parquet"),
                        "predictions_sha256": sha256(directory / "test_predictions.parquet")})
    cache = benchmark_root / "protein_upstream"
    index = json.loads((cache / "index.json").read_text())
    manifest = {"kind": SCHEMA, "scale": "pKd", "endpoint": "Kd",
                "aggregation": "arithmetic_mean_pKd", "feature_schema": FEATURE_SCHEMA,
                "members": members, "architecture": "wider192", "upstream_cache": str(cache),
                "protein_last_initial": str(cache / "last_block_initial.pt"),
                "protein_last_initial_sha256": sha256(cache / "last_block_initial.pt"),
                "upstream_contract": index["contract"], "created_at": timestamp(),
                "benchmark_root": str(benchmark_root), "primary_outcome": "DTA prediction performance",
                "historically_untouched_test": False,
                "selection": "user-selected candidate after truncated search; final ensemble declared after test release",
                "member_disagreement": "descriptive sample SD; not calibrated prediction uncertainty"}
    manifest["sha256"] = identity_digest(manifest)
    destination = Path(out)
    if destination.exists():
        old = json.loads(destination.read_text())
        if old["sha256"] != manifest["sha256"]:
            raise ValueError("refusing to replace an immutable ensemble identity")
        return old
    write_json(destination, manifest)
    return manifest


def validate_manifest(manifest, *, verify_files=True):
    if manifest.get("kind") != SCHEMA or manifest.get("scale") != "pKd":
        raise ValueError("expected a Davis pKd ensemble manifest")
    if manifest.get("aggregation") != "arithmetic_mean_pKd" or manifest.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("unsupported ensemble aggregation or feature schema")
    if tuple(m["seed"] for m in manifest.get("members", [])) != SEEDS:
        raise ValueError("ensemble requires exactly the three declared seeds in immutable order")
    if len({m["sha256"] for m in manifest["members"]}) != 3:
        raise ValueError("ensemble requires three distinct checkpoints")
    if identity_digest(manifest) != manifest.get("sha256"):
        raise ValueError("ensemble identity mismatch")
    if verify_files:
        for member in manifest["members"]:
            if sha256(member["path"]) != member["sha256"]:
                raise ValueError("ensemble checkpoint checksum mismatch")
        if sha256(manifest["protein_last_initial"]) != manifest["protein_last_initial_sha256"]:
            raise ValueError("protein initialization checksum mismatch")
    return manifest


def summarize_predictions(member_predictions):
    values = np.asarray(member_predictions, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite member predictions with shape [3, candidates]")
    return {"mean": values.mean(axis=0), "member_predictions": values,
            "member_sd": values.std(axis=0, ddof=1), "scale": "pKd",
            "uncertainty_status": "descriptive disagreement; not calibrated"}


def mean_exports(exports, checksum):
    if len(exports) != 3:
        raise ValueError("three aligned member maps are required")
    first = exports[0]
    for item in exports[1:]:
        for key in ("token_types", "token_to_atom", "token_to_bond", "molecule_id"):
            if getattr(item, key) != getattr(first, key):
                raise ValueError(f"ensemble attention mapping mismatch: {key}")
        for key in ("residue_positions", "atom_indices"):
            if not np.array_equal(getattr(item, key), getattr(first, key)):
                raise ValueError(f"ensemble attention coordinate mismatch: {key}")
        if item.policy.policy_hash != first.policy.policy_hash:
            raise ValueError("ensemble aggregation policy mismatch")
    names = ("residue_token", "residue_atom", "per_residue", "per_atom", "nonphysical_mass",
             "attention_by_layer_head", "token_residue", "residue_salience")
    changes = {}
    for name in names:
        values = [getattr(item, name) for item in exports]
        if all(value is None for value in values):
            changes[name] = None
        elif any(value is None for value in values):
            raise ValueError("inconsistent attention directions across members")
        else:
            changes[name] = np.stack(values).mean(axis=0)
    return replace(first, **changes, model_checkpoint=checksum)


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().float().cpu() if value.is_floating_point() else value.detach().cpu()
    if is_dataclass(value):
        return replace(value, **{field.name: cpu_tree(getattr(value, field.name)) for field in fields(value)})
    if isinstance(value, tuple):
        return tuple(cpu_tree(x) for x in value)
    if isinstance(value, list):
        return [cpu_tree(x) for x in value]
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    return value


class BenchmarkEnsembleSession:
    """Sequential GPU inference from three frozen, benchmark-specific models."""

    def __init__(self, manifest, *, device=None, cache_root=None):
        from bindra.encoders.protein_last import UpstreamWindowCache
        from bindra.runtime.device import DeviceRequirement, select_device
        self.manifest_path = str(manifest) if isinstance(manifest, (str, Path)) else None
        self.manifest = validate_manifest(json.loads(Path(manifest).read_text()) if self.manifest_path else manifest)
        self.members = self.manifest["members"]
        self.checksum = self.manifest["sha256"]
        self.device = torch.device(device) if device else select_device(DeviceRequirement(min_memory_gib=12))
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        torch.set_float32_matmul_precision("highest")
        from bindra.manuscript.speed import configure_acceleration
        configure_acceleration(self.manifest["benchmark_root"], self.device)
        self.cache_root = Path(cache_root or Path(self.manifest["benchmark_root"]).parent.parent / "20261017/ensemble-case-studies/cache")
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.upstream_directory = Path(self.manifest["upstream_cache"])
        self.upstream = UpstreamWindowCache(self.upstream_directory)
        if self.upstream.index["contract"] != self.manifest["upstream_contract"]:
            raise ValueError("ensemble upstream cache contract mismatch")
        self.external_directory = self.cache_root / "upstream"
        self._models = {}
        self._proteins = OrderedDict()
        self._parts = OrderedDict()
        self._active = None
        self.config = None

    @staticmethod
    def _endpoint(endpoint):
        if endpoint != "Kd":
            raise ValueError("the frozen Davis ensemble predicts pKd only; Ki/IC50 heads were not trained")

    def _model(self, index):
        if index not in self._models:
            from bindra.manuscript.benchmark_training import build_model
            member = self.members[index]
            payload = torch.load(member["path"], map_location="cpu", weights_only=False, mmap=True)
            if payload.get("kind") != "bindra-benchmark-regressor-v1" or not payload.get("final"):
                raise ValueError("not a fixed-duration benchmark checkpoint")
            if payload["dataset_manifest"]["dataset"] != "davis" or payload["dataset_manifest"]["scale"] != "pKd":
                raise ValueError("ensemble member has a different dataset or label scale")
            if payload.get("seed") != member["seed"] or payload.get("architecture_profile") != self.manifest["architecture"]:
                raise ValueError("ensemble member seed/architecture mismatch")
            if payload.get("protein_last_initial_sha256") != self.manifest["protein_last_initial_sha256"]:
                raise ValueError("member upstream initialization mismatch")
            with torch.random.fork_rng(devices=[]):
                model = build_model("bindra", payload["config"]["dropout"],
                                    protein_last_initial=self.manifest["protein_last_initial"],
                                    architecture=self.manifest["architecture"])
            model.load_state_dict(payload["model"], strict=True)
            model.eval().requires_grad_(False)
            self._models[index] = model
            self.config = model.backbone.config
        if self._active is not None and self._active != index:
            self._models[self._active].cpu()
        model = self._models[index].to(self.device)
        self._active = index
        return model

    def prepare_sequences(self, sequences):
        from bindra.encoders.protein_last import prepare_upstream_cache, UpstreamWindowCache
        from bindra.features.types import sequence_digest
        missing = [s for s in set(sequences) if sequence_digest(s) not in self.upstream.index["sequences"]]
        external = None
        if (self.external_directory / "index.json").exists():
            external = UpstreamWindowCache(self.external_directory)
            if external.index["contract"] != self.manifest["upstream_contract"]:
                raise ValueError("external upstream cache contract mismatch")
        uncached = [s for s in missing if external is None or sequence_digest(s) not in external.index["sequences"]]
        if uncached:
            for model in self._models.values():
                model.cpu()
            self._active = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            prepare_upstream_cache(uncached, self.external_directory, self.device)

    def _windows(self, sequence):
        from bindra.features.types import sequence_digest
        from bindra.encoders.protein_last import UpstreamWindowCache
        if sequence_digest(sequence) in self.upstream.index["sequences"]:
            return self.upstream.collate([sequence]).to(self.device)
        self.prepare_sequences([sequence])
        return UpstreamWindowCache(self.external_directory).collate([sequence]).to(self.device)

    def _protein(self, index, sequence):
        key = (index, sequence)
        if key not in self._proteins:
            contract = {"member": self.members[index]["sha256"], "sequence": sequence,
                        "upstream": self.manifest["upstream_contract"], "dtype": "bf16" if self.device.type=='cuda' else "float32"}
            digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
            path = self.cache_root / "member_proteins" / f"{digest}.pt"
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                if saved["contract"] != contract:
                    raise ValueError("member protein cache mismatch")
                protein, mask = saved["protein"], saved["mask"]
            else:
                windows = self._windows(sequence)
                model = self._model(index)
                with torch.no_grad(), self._autocast():
                    protein, mask = model.protein_last(windows)
                protein, mask = protein.detach().float().cpu(), mask.cpu()
                from bindra.encoders.protein_last import atomic_torch_save
                atomic_torch_save({"contract": contract, "protein": protein, "mask": mask}, path)
            self._proteins[key] = protein, mask
            while len(self._proteins)>1 and (len(self._proteins)>64 or sum(a.numel()*a.element_size() for pair in self._proteins.values() for a in pair)>512*1024**2):
                self._proteins.popitem(last=False)
        self._proteins.move_to_end(key)
        return tuple(x.to(self.device) for x in self._proteins[key])

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def _graphs(self, smiles):
        from bindra.encoders.ligand_featurizers import LigandBatchBuilder
        from bindra.encoders.ligand_kpgt import KPGTConfig
        if not hasattr(self, "builder"):
            self.builder = LigandBatchBuilder.for_config(KPGTConfig.mini())
        for text in set(smiles):
            if text not in self._parts:
                self._parts[text] = self.builder.featurize(text)
        batch = self.builder.collate([self._parts[text] for text in smiles]).to(self.device)
        while len(self._parts) > 4096:
            self._parts.popitem(last=False)
        return batch

    def predict_many_details(self, sequence, smiles, endpoint="Kd", *, batch_size=32, metadata=None):
        self._endpoint(endpoint)
        texts = list(smiles)
        result = []
        self.prepare_sequences([sequence])
        for index in range(3):
            model = self._model(index)
            protein, mask = self._protein(index, sequence)
            size = min(batch_size, max(1, 32768 // len(sequence)))
            predictions = []
            for start in range(0, len(texts), size):
                chunk = texts[start:start + size]
                with torch.inference_mode(), self._autocast():
                    out = model.backbone(protein.expand(len(chunk), -1, -1), mask.expand(len(chunk), -1), self._graphs(chunk))
                    predictions.extend(model.score(out.pair_representation).float().flatten().cpu().tolist())
            result.append(predictions)
        return summarize_predictions(result)

    def predict_many(self, sequence, smiles, endpoint="Kd", **kwargs):
        return self.predict_many_details(sequence, smiles, endpoint, **kwargs)["mean"]

    def predict(self, sequence, smiles, endpoint="Kd", metadata=None):
        return {"Kd": float(self.predict_many(sequence, [smiles], endpoint, metadata=metadata)[0])}

    def _explain_member(self, index, sequence, smiles, *, gradients=False):
        from bindra.encoders.ligand_kpgt import _token_types, _token_to_bond
        from bindra.ibam.export import AggregationPolicy, export_ibam
        model = self._model(index)
        protein, mask = self._protein(index, sequence)
        if gradients:
            protein = protein.detach().requires_grad_(True)
        graph = self._graphs([smiles])
        with torch.set_grad_enabled(gradients), self._autocast():
            out = model.backbone(protein, mask, graph, need_attention=True, return_ligand_attention=True)
            score = model.score(out.pair_representation).float().flatten()[0]
        # Reuse deterministic graph mappings, rather than running the entire
        # ligand transformer a second time just to obtain atom/token indices.
        mapped = self._parts[smiles].graph
        ligand = SimpleNamespace(token_types=_token_types(mapped), token_to_atom=mapped.triplet_to_atoms,
                                 token_to_bond=_token_to_bond(mapped), num_atoms=mapped.num_atoms,
                                 atom_index_maps={}, molecule_id=mapped.smiles,
                                 encoder_metadata=SimpleNamespace(name="LiGhT-mini"))
        # Export in fp32; NumPy cannot represent bfloat16 arrays.
        fusion = cpu_tree(out.fusion)
        exported = export_ibam(fusion, ligand, residue_positions=torch.arange(len(sequence)),
                               policy=AggregationPolicy(), model_checkpoint=self.members[index]["sha256"],
                               protein_encoder="ESM-C600M-member-specific-final-block")
        return exported, out, protein, score, graph, ligand

    def explain(self, sequence, smiles, endpoint="Kd", metadata=None):
        self._endpoint(endpoint)
        self.prepare_sequences([sequence])
        members = []
        for index in range(3):
            export, out, _, score, graph, ligand = self._explain_member(index, sequence, smiles)
            from bindra.ibam.bond_map import build_bond_map
            # The encoder exposes its graph-aware distance logits for topology controls.
            module = self._model(index).backbone.ligand_encoder.module
            with torch.no_grad():
                distance = module.model.dist_attn_layer(module.model._featurize_path(graph.graphs, graph.graphs.path))
            physical_atoms = tuple(a for a, kind in zip(export.token_to_atom, export.token_types) if kind in ("atom", "bond"))
            bond = build_bond_map(tuple(a.detach().float().cpu() for a in out.ligand_attention),
                                 distance.detach().float().cpu(), graph.graphs.to("cpu"), bond_to_atoms=physical_atoms)
            last=bond.by_layer_head[-1].mean(0)
            bond=replace(bond,matrix=last,hub=last.sum(0),knowledge_mass=np.clip(1-last.sum(1),0,None))
            l2p = np.stack([a[0].detach().float().cpu().numpy() for a in out.fusion.l2p_attention])
            members.append(SimpleNamespace(export=export, output=cpu_tree(replace(out,prediction=None)), l2p_by_layer_head=l2p,
                           bond_map=bond, prediction_pKd=float(score), seed=self.members[index]["seed"],
                           checkpoint_sha256=self.members[index]["sha256"]))
        averaged = mean_exports([m.export for m in members], self.checksum)
        fusion = members[0].output.fusion
        fusion = replace(fusion, p2l_attention=tuple(torch.stack([m.output.fusion.p2l_attention[i] for m in members]).mean(0)
                                                    for i in range(len(fusion.p2l_attention))),
                         l2p_attention=tuple(torch.stack([m.output.fusion.l2p_attention[i] for m in members]).mean(0)
                                             for i in range(len(fusion.l2p_attention))))
        predictions = np.array([m.prediction_pKd for m in members])
        return averaged, SimpleNamespace(members=members, member_predictions=predictions,
                                         prediction_pKd=float(predictions.mean()), fusion=fusion,
                                         pair_representation=None)

    def bond_maps(self, sequence, smiles):
        return [member.bond_map for member in self.explain(sequence, smiles)[1].members]

    def conditioning(self, sequence, smiles, endpoint="Kd"):
        if endpoint not in ("Kd", "Ki", "IC50"):
            raise ValueError("unsupported generator endpoint label")
        # Endpoint labels are generator inputs, never affinity-head routing.
        context = []
        aggregation = None
        for index in range(3):
            member, aggregation = self._member_conditioning(index, sequence, smiles)
            context.append(member)
        return {"members": context, "affinity_checkpoint_sha256": self.checksum,
                "aggregation_hash": aggregation, "feature_schema": FEATURE_SCHEMA,
                "conditioning_affinity_scale": "pKd", "generator_endpoint": endpoint}

    def _member_conditioning(self, index, sequence, smiles):
        export, out, protein, _, _, _ = self._explain_member(index, sequence, smiles)
        model = self._model(index)
        with torch.no_grad(), self._autocast():
            residues = model.backbone.adapters.protein(protein)[0].detach().float().cpu()
            tokens = model.backbone.adapters.ligand(out.ligand_tokens.tokens)[0].detach().float().cpu()
        physical = np.array([kind in ("atom", "bond") for kind in export.token_types])
        weights = torch.from_numpy(export.token_residue[physical]).float()
        mapped = torch.zeros(export.num_atoms, residues.shape[-1]);counts = torch.zeros(export.num_atoms, 1)
        for values, atoms in zip(weights @ residues, [a for a, keep in zip(export.token_to_atom, physical) if keep]):
            for atom in atoms:
                mapped[atom] += values / len(atoms);counts[atom] += 1 / len(atoms)
        return {"target_mean": residues.mean(0), "target_residues": residues,
                "seed_tokens": tokens[torch.from_numpy(physical)], "seed_atom_context": mapped / counts.clamp_min(1),
                "global_fusion": out.pair_representation[0].detach().float().cpu(),
                "checkpoint_sha256": self.members[index]["sha256"]}, export.policy.policy_hash

    def precache_conditioning(self, requests, directory):
        """Member-major ordering avoids transferring three models per query.

        Target residue features are stored once per member/sequence. Seed files
        retain separate member coordinates and atom-bound context, never products.
        """
        from bindra.generation.ensemble_analog import CONDITION_SCHEMA
        from bindra.encoders.protein_last import atomic_torch_save
        directory = Path(directory);directory.mkdir(parents=True, exist_ok=True)
        unique = sorted(set((str(s), str(m)) for s, m in requests))
        self.prepare_sequences([s for s, _ in unique])
        def key(sequence, smiles):
            return hashlib.sha256(f"{CONDITION_SCHEMA}|{self.checksum}|{sequence}|{smiles}".encode()).hexdigest()
        for index in range(3):
            self._model(index)
            for number, (sequence, smiles) in enumerate(unique, 1):
                digest = key(sequence, smiles)
                part = directory / "members" / f"{digest}-{index}.pt"
                completed = directory / f"{digest}.pt"
                if part.exists() or completed.exists():
                    continue
                member, aggregation = self._member_conditioning(index, sequence, smiles)
                target_key = hashlib.sha256(f"{self.members[index]['sha256']}|{sequence}".encode()).hexdigest()
                target = directory / "targets" / f"{target_key}.pt"
                if not target.exists():
                    atomic_torch_save({k: member[k] for k in ("target_mean", "target_residues")}, target)
                compact = {k: v for k, v in member.items() if k not in ("target_mean", "target_residues")}
                compact["target_reference"] = str(target.resolve())
                atomic_torch_save({"member": compact, "aggregation_hash": aggregation,
                                   "affinity_checkpoint_sha256": self.checksum}, part)
                if number % 10 == 0 or number == len(unique):
                    write_json(directory / "progress.json", {"state": "caching", "member": index + 1,
                        "members": 3, "completed": number, "total": len(unique), "updated_at": timestamp()})
            for sequence, smiles in unique:
                digest = key(sequence, smiles)
                parts = [directory / "members" / f"{digest}-{i}.pt" for i in range(3)]
                complete = directory / f"{digest}.pt"
                if complete.exists() or not all(p.exists() for p in parts):
                    continue
                records = [torch.load(p, map_location="cpu", weights_only=False) for p in parts]
                if any(r["affinity_checkpoint_sha256"] != self.checksum for r in records):
                    raise ValueError("partial condition cache identity mismatch")
                atomic_torch_save({"members": [r["member"] for r in records],
                    "affinity_checkpoint_sha256": self.checksum, "aggregation_hash": records[0]["aggregation_hash"],
                    "feature_schema": FEATURE_SCHEMA, "conditioning_affinity_scale": "pKd"}, complete)
        write_json(directory / "complete.json", {"affinity_checkpoint_sha256": self.checksum,
                   "contexts": len(unique), "completed_at": timestamp()})

    def gradient_attribution(self, sequence, smiles, endpoint="Kd"):
        self._endpoint(endpoint)
        values = []
        for index in range(3):
            _, _, protein, score, _, _ = self._explain_member(index, sequence, smiles, gradients=True)
            gradient = torch.autograd.grad(score, protein)[0]
            values.append((gradient * protein).sum(-1).abs()[0].detach().float().cpu().numpy())
        return np.stack(values).mean(0)

    def sensitivity_controls(self, sequence, smiles, swap_sequence=None):
        """Model interventions; never write modified parameters to a checkpoint."""
        from rdkit import Chem
        from scipy.stats import spearmanr
        def correlation(a, b):
            if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
                return None
            value = float(spearmanr(a, b).statistic)
            return value if np.isfinite(value) else None
        results = []
        mol = Chem.MolFromSmiles(smiles)
        # Explicit atom renumbering retains chemical identity and supplies the
        # mapping required for comparing physical atom salience.
        order = list(reversed(range(mol.GetNumAtoms())))
        renamed = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False, isomericSmiles=True)
        for index in range(3):
            base, _, _, base_score, _, _ = self._explain_member(index, sequence, smiles)
            base_score = float(base_score)
            physical = np.array([t in ("atom", "bond") for t in base.token_types])
            salience = base.token_residue[physical].mean(0)
            altered, _, _, altered_score, _, _ = self._explain_member(index, sequence, renamed)
            score_stability = float(altered_score) - base_score
            model = self._model(index)
            protein, mask = self._protein(index, sequence)
            graph = self._graphs([smiles])
            def forward():
                with torch.no_grad(), self._autocast():
                    out = model.backbone(protein, mask, graph, need_attention=True)
                    score = float(model.score(out.pair_representation).float()[0, 0])
                    weights = out.fusion.l2p_attention[-1][0].mean(0)[torch.from_numpy(physical).to(self.device)]
                return score, weights.mean(0).float().cpu().numpy()
            def ablated(residues=None, tokens=None):
                # Feature intervention at fusion input; global bypasses remain.
                def hook(module, args):
                    args = list(args)
                    if residues is not None:
                        args[0] = args[0].clone();args[0][:, residues] = 0
                    if tokens is not None:
                        args[1] = args[1].clone();args[1][:, tokens] = 0
                    return tuple(args)
                handle = model.backbone.fusion.register_forward_pre_hook(hook)
                try:
                    return forward()[0]
                finally:
                    handle.remove()
            rng = np.random.default_rng(20261001)
            n_res = max(1, math.ceil(.1 * len(sequence)))
            selected = np.argsort(-salience, kind="stable")[:n_res]
            token_salience = base.residue_token.sum(0)
            token_ids = np.flatnonzero(physical)
            n_tokens = max(1, math.ceil(.1 * len(token_ids)))
            selected_tokens = token_ids[np.argsort(-token_salience[token_ids], kind="stable")[:n_tokens]]
            perturbation = {"fraction": .1, "scope": "zero fusion-input features; global bypasses retained; not a chemical mutation",
                            "top_residue_delta_pKd": ablated(residues=selected) - base_score,
                            "random_residue_delta_pKd": [ablated(residues=rng.choice(len(sequence), n_res, replace=False)) - base_score for _ in range(10)],
                            "top_token_delta_pKd": ablated(tokens=selected_tokens) - base_score,
                            "random_token_delta_pKd": [ablated(tokens=rng.choice(token_ids, n_tokens, replace=False)) - base_score for _ in range(10)]}
            saved = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            randomization = []
            try:
                with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
                    torch.manual_seed(20261001)
                    for label, module in (("score_head", model.score), ("cross_attention", model.backbone.fusion),
                                          ("ligand_encoder", model.backbone.ligand_encoder.module)):
                        for layer in module.modules():
                            reset = getattr(layer, "reset_parameters", None)
                            if callable(reset):
                                reset()
                        score, new_salience = forward()
                        randomization.append({"progressive_through": label, "prediction_pKd": score,
                                              "residue_attention_spearman": correlation(salience, new_salience)})
            finally:
                model.load_state_dict(saved, strict=True)
                model.eval().requires_grad_(False)
            results.append({"seed": self.members[index]["seed"], "baseline_pKd": base_score,
                            "atom_order_delta_pKd": score_stability,
                            "atom_order_residue_attention_spearman": correlation(salience, altered.token_residue[np.array([t in ("atom", "bond") for t in altered.token_types])].mean(0)),
                            "feature_perturbations": perturbation, "progressive_parameter_randomization": randomization})
        swaps = {}
        if swap_sequence:
            swaps["target_swapped_pKd"] = self.predict(swap_sequence, smiles)["Kd"]
        swaps["ligand_swapped_ethanol_pKd"] = self.predict(sequence, "CCO")["Kd"]
        return {"members": results, "swaps": swaps, "weights_restored": True,
                "interpretation": "representation stability and model sensitivity; not experimental residue importance"}

    def bundle(self, generator_checkpoint, out):
        payload = torch.load(generator_checkpoint, map_location="cpu", weights_only=False)
        if payload["identity"]["affinity_sha256"] != self.checksum:
            raise ValueError("generator/ensemble bundle mismatch")
        bundle = {"kind": "bindra-platform-bundle-v2", "affinity": self.manifest,
                  "generator": {"path": str(Path(generator_checkpoint).resolve()), "sha256": sha256(generator_checkpoint)},
                  "feature_schema": FEATURE_SCHEMA, "training": "independent generator; frozen three-member pKd ensemble"}
        write_json(out, bundle)
        return bundle

    def generate(self, generator_checkpoint, sequence, seed_smiles, endpoint="Kd", **kwargs):
        from bindra.generation.ensemble_analog import generate
        return generate(self, generator_checkpoint, sequence, seed_smiles, endpoint, **kwargs)
