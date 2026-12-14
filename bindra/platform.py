"""Unified Binding INference Design Retrieval and Attention inference sessions.

BenchmarkEnsembleSession supplies the fixed three-member Davis pKd model.
BindraSession retains the legacy single-checkpoint multi-endpoint interface.
Generator weights are independently trained and versioned.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bindra.manuscript.artifacts import sha256
from bindra.ensemble import BenchmarkEnsembleSession

class BindraSession:
    def __init__(self, checkpoint, *, device=None, protein_caches=None):
        from bindra.cli.evaluate import _load_model
        from bindra.runtime.device import DeviceRequirement, select_device
        from bindra.features.cache import ProteinFeatureCache
        self.device = torch.device(device) if device else select_device(DeviceRequirement(min_memory_gib=12))
        self.checkpoint = str(Path(checkpoint).resolve())
        self.checksum = sha256(checkpoint)
        self.model, self.payload, self.config, self.used_ema = _load_model(Path(checkpoint), self.device)
        self.model.requires_grad_(False)
        roots = protein_caches or ["data/cache/proteins", "data/cache/proteins_external", "data/cache/proteins_manuscript"]
        self.caches = [ProteinFeatureCache(p) for p in roots if (Path(p)/"index.json").exists()]
        expected=self.payload.get("provenance",{}).get("protein_encoder",{})
        for cache in self.caches:
            metadata=cache.metadata.to_dict()
            for field in ("weights_checksum","revision","feature_schema_version","output_dim","preprocessing_policy"):
                if expected.get(field) is not None and metadata.get(field)!=expected[field]:
                    raise ValueError(f"protein cache incompatible with affinity checkpoint: {cache.directory}, {field}")
        self._protein = {}
        self._ligand_parts = {}

    def protein(self, sequence):
        if sequence in self._protein:
            return self._protein[sequence]
        for cache in self.caches:
            key = cache.metadata.cache_key(sequence)
            if key in cache:
                features = cache.get(key)
                self._protein[sequence] = features
                return features
        from bindra.encoders.protein_esmc import ESMCProteinEncoder
        from bindra.features.cache import ProteinFeatureCache
        encoder = ESMCProteinEncoder(device=self.device)
        features = encoder.encode(sequence)
        cache = ProteinFeatureCache("data/cache/proteins_manuscript", metadata=features.encoder_metadata, mode="w")
        cache.put(features.encoder_metadata.cache_key(sequence), features)
        cache.flush()
        self.caches.append(cache)
        self._protein[sequence] = features
        del encoder
        return features

    def assay(self, endpoint, metadata=None):
        if endpoint not in ("Kd", "Ki", "IC50"):
            raise ValueError("endpoint must be Kd, Ki or IC50; KIBA is a separate benchmark score")
        if not self.config.assay_conditioning:
            return None
        from bindra.data.assay import ASSAY_COLUMNS, encode_assay
        row = {name: None for name in ASSAY_COLUMNS}
        row.update(endpoint=endpoint, assay_condition_bucket="pH?|T?",ic50_tier="na" if endpoint!="IC50" else None,
            has_ph=False, has_temperature=False)
        row.update(metadata or {})
        return torch.from_numpy(encode_assay(pd.DataFrame([row]))).to(self.device)

    def forward(self, sequence, smiles, endpoint="Ki", *, attention=False, metadata=None, gradients=False):
        features = self.protein(sequence)
        protein = features.residue_features.to(self.device, dtype=torch.float32).unsqueeze(0)
        if gradients:
            protein = protein.detach().requires_grad_(True)
        mask = torch.ones(protein.shape[:2], dtype=torch.bool, device=self.device)
        graph = self.model.ligand_encoder.collate_smiles([smiles]).to(self.device)
        with torch.set_grad_enabled(gradients):
            out = self.model(protein, mask, graph, assay=self.assay(endpoint, metadata), need_attention=attention)
        return out, features, protein

    def predict(self, sequence, smiles, endpoint="Ki", metadata=None):
        from bindra.heads.affinity import ENDPOINT_INDEX
        out, _, _ = self.forward(sequence, smiles, endpoint, metadata=metadata)
        return {endpoint: float(out.prediction.values[0,ENDPOINT_INDEX[endpoint]])}

    def predict_all(self,sequence,smiles,metadata=None):
        """Each endpoint uses its own assay conditioning; no off-context heads."""
        return {endpoint:self.predict(sequence,smiles,endpoint,metadata)[endpoint] for endpoint in ("Kd","Ki","IC50")}

    def predict_many(self, sequence, smiles, endpoint="Ki", *, batch_size=32, metadata=None):
        """Cache deterministic ligand inputs; do not cache trainable embeddings."""
        from bindra.encoders.ligand_featurizers import LigandBatchBuilder
        from bindra.heads.affinity import ENDPOINT_INDEX
        builder=LigandBatchBuilder.for_config(self.config.ligand)
        from dataclasses import replace
        if Path("data/cache/knowledge/compact-keys.npy").exists():builder=replace(builder,knowledge_cache="data/cache/knowledge")
        for text in set(smiles):
            if text not in self._ligand_parts:self._ligand_parts[text]=builder.featurize(text)
        features=self.protein(sequence).residue_features.to(self.device,dtype=torch.float32)
        predictions=[]
        batch_size=min(batch_size,max(1,65536//len(features)))
        for start in range(0,len(smiles),batch_size):
            chunk=smiles[start:start+batch_size]
            protein=features[None].expand(len(chunk),-1,-1)
            mask=torch.ones(protein.shape[:2],dtype=torch.bool,device=self.device)
            graphs=builder.collate([self._ligand_parts[s] for s in chunk]).to(self.device)
            assay=self.assay(endpoint,metadata)
            if assay is not None:assay=assay.expand(len(chunk),-1)
            with torch.inference_mode(),torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=="cuda"):
                out=self.model(protein,mask,graphs,assay=assay)
            predictions.extend(out.prediction.values[:,ENDPOINT_INDEX[endpoint]].float().cpu().tolist())
        return np.array(predictions)

    def generate(self,generator_checkpoint,sequence,seed_smiles,endpoint="Ki",**kwargs):
        from bindra.generation.analog import generate
        return generate(self,generator_checkpoint,sequence,seed_smiles,endpoint,**kwargs)

    def bundle(self,generator_checkpoint,out):
        from bindra.manuscript.artifacts import write_json
        payload=torch.load(generator_checkpoint,map_location="cpu",weights_only=False)
        if payload["identity"]["affinity_sha256"]!=self.checksum:raise ValueError("generator/affinity bundle mismatch")
        manifest={"kind":"bindra-platform-bundle-v1","platform":"Binding INference Design Retrieval and Attention",
            "affinity":{"path":self.checkpoint,"sha256":self.checksum},
            "generator":{"path":str(Path(generator_checkpoint).resolve()),"sha256":sha256(generator_checkpoint)},
            "training":"independently trained generator; frozen shared affinity/iBAM conditioning",
            "primary_outcome":"DTA prediction performance"}
        write_json(out,manifest);return manifest

    def explain(self, sequence, smiles, endpoint="Ki", metadata=None):
        from bindra.encoders.ligand_kpgt import KPGTLigandEncoder
        from bindra.ibam.export import export_ibam, AggregationPolicy
        out, features, _ = self.forward(sequence, smiles, endpoint, attention=True, metadata=metadata)
        wrapper = KPGTLigandEncoder(self.config.ligand, module=self.model.ligand_encoder.module,
            device=self.device, checkpoint=self.checksum)
        ligand = wrapper.encode(smiles)
        self.model.requires_grad_(False)
        exported = export_ibam(out.fusion, ligand, index=0, residue_positions=features.residue_indices,
            policy=AggregationPolicy(), model_checkpoint=self.checksum, protein_encoder=features.encoder_metadata.name)
        return exported, out

    def conditioning(self, sequence, smiles, endpoint="Ki"):
        """Clean SEED features only. No product argument is accepted."""
        export, out = self.explain(sequence, smiles, endpoint)
        features=self.protein(sequence).residue_features.to(self.device,dtype=torch.float32)
        with torch.no_grad():
            residue=self.model.adapters.protein(features).detach().float().cpu()
            tokens=self.model.adapters.ligand(out.ligand_tokens.tokens)[0].detach().float().cpu()
        physical = np.array([kind in ("atom", "bond") for kind in export.token_types])
        # Per-physical-token residue context, normalized over residues.
        weight = torch.from_numpy(export.token_residue[physical]).float()
        structured = weight @ residue
        mapped = torch.zeros(export.num_atoms, structured.shape[-1])
        counts = torch.zeros(export.num_atoms, 1)
        for value, atoms in zip(structured, [a for a,m in zip(export.token_to_atom,physical) if m]):
            for atom in atoms:
                mapped[atom] += value / len(atoms)
                counts[atom] += 1 / len(atoms)
        mapped /= counts.clamp_min(1)
        return {"target_mean": residue.mean(0), "seed_tokens": tokens[torch.from_numpy(physical)],
            "seed_atom_context": mapped, "global_fusion": out.pair_representation[0].detach().float().cpu(),
            "affinity_checkpoint_sha256": self.checksum, "aggregation_hash": export.policy.policy_hash}

    def gradient_attribution(self, sequence, smiles, endpoint="Ki"):
        from bindra.heads.affinity import ENDPOINT_INDEX
        out, _, protein = self.forward(sequence, smiles, endpoint, gradients=True)
        gradient = torch.autograd.grad(out.prediction.values[0, ENDPOINT_INDEX[endpoint]], protein)[0]
        return (gradient * protein).sum(-1).abs()[0].detach().cpu().numpy()
