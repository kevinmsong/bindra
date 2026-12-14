"""Independent graph diffusion conditioned on the fixed three-model BINDRA.

Only generator-owned parameters receive gradients. Ensemble features are cached
as detached per-member tensors; feature bases are never averaged. This module
does not change the legacy single-checkpoint generator or its checkpoint schema.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict

import numpy as np
import pandas as pd
import torch
from torch import nn

from bindra.generation.analog import ATOM_STATES, GRAPH_SCHEMA, aligned_graphs, decode
from bindra.generation.digress.denoiser import DenoiserConfig, GraphDenoiser
from bindra.generation.digress.noise import CategoricalMarginals, DiscreteGraphNoise
from bindra.manuscript.artifacts import sha256, timestamp, write_json
from bindra.generation.ensemble_cohorts import audit_components, delta_support, supported_delta, select_queries

ARMS = ("structured", "global", "uniform", "shuffled", "seed_only", "target_shuffled")
SEEDS = (20261001, 20261002, 20261003)
CHECKPOINT_KIND = "bindra-ensemble-analog-v1"
CONDITION_SCHEMA = "three-member-pKd-seed-graph-bound-iBAM-v1"


def shuffled_target(sequence_digest, seed_smiles, training_targets):
    """One product-free control assignment shared across all three fit seeds."""
    alternatives=sorted(key for key in training_targets if key!=sequence_digest)
    if not alternatives:
        raise ValueError('target-shuffled control needs a distinct training target')
    digest=hashlib.sha256(f'20261001|target|{sequence_digest}|{seed_smiles}'.encode()).digest()
    return alternatives[int.from_bytes(digest[:8],'big')%len(alternatives)]


@dataclass
class EnsembleAnalogConfig:
    model_dim: int = 256
    n_layers: int = 4
    n_heads: int = 8
    max_atoms: int = 64
    timesteps: int = 500
    learning_rate: float = 1e-4
    weight_decay: float = .01
    epochs: int = 20
    patience: int = 3
    batch_size: int = 32
    seed: int = SEEDS[0]
    arm: str = "structured"
    member_count: int = 3
    member_width: int = 192
    target_residue_tokens: int = 128
    bond_weight: float = .5
    size_weight: float = .1
    ema_decay: float = .999
    delta_drop_probability: float = .2
    compiled_segments: bool = True
    sampling_steps: int | None = None
    sampling_policy: str = 'unconstrained'
    exact_posterior: bool = False
    trim_graphs: bool = False
    length_bucketing: bool = False
    condition_cache_mib: int = 512
    prepool_residues: bool = False
    score_samples: bool = True
    vectorized_conditions: bool = False
    assign_core_stereo: bool = False
    implementation_revision: str = 'historical'

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError("unknown ensemble conditioning arm")
        if self.member_count != 3:
            raise ValueError("BINDRA ensemble generator requires exactly three fixed members")
        if min(self.max_atoms, self.timesteps, self.epochs, self.batch_size, self.target_residue_tokens) < 1:
            raise ValueError("generator dimensions and budgets must be positive")
        if not 0 <= self.delta_drop_probability <= 1:
            raise ValueError("invalid delta dropout probability")
        if self.sampling_policy not in ('unconstrained','valence-connected-v1'):
            raise ValueError('unknown sampling policy')
        if self.sampling_steps is not None and not 1<=self.sampling_steps<=self.timesteps:
            raise ValueError('invalid reduced sampling step count')
        if self.condition_cache_mib<1:raise ValueError('positive cache budget required')


def config_identity(config):
    """Old default configs keep their original resume identity byte-for-byte."""
    values=asdict(config)
    defaults=EnsembleAnalogConfig()
    for key in ('sampling_steps','sampling_policy','exact_posterior','trim_graphs','length_bucketing',
                'condition_cache_mib','prepool_residues','score_samples','vectorized_conditions','assign_core_stereo','implementation_revision'):
        if values[key]==getattr(defaults,key):values.pop(key)
    return values


def compact_config(**overrides):
    values=dict(model_dim=128,n_layers=3,n_heads=4,target_residue_tokens=32,batch_size=64,
        sampling_steps=100,sampling_policy='valence-connected-v1',exact_posterior=True,
        trim_graphs=True,length_bucketing=True,condition_cache_mib=2048,prepool_residues=True,
        score_samples=False,vectorized_conditions=True,assign_core_stereo=True,implementation_revision='compact-v1')
    return EnsembleAnalogConfig(**{**values,**overrides})


def training_identity(pairs_path,session,config):
    identity={'pair_sha256':sha256(pairs_path),'affinity_sha256':session.checksum,
        'config':config_identity(config),'condition_schema':CONDITION_SCHEMA}
    if config.implementation_revision!='historical':
        directory=Path(__file__).parent
        identity['implementation_sha256']={name:sha256(directory/name) for name in
            ['ensemble_analog.py','analog.py','digress/noise.py','digress/sampler.py','digress/denoiser.py','digress/chemistry.py']}
    return identity


class SeedGraphEncoder(nn.Module):
    """Atom-bound chemistry and iBAM: joint renumbering is equivariant.

    Shuffling only the iBAM assignments changes node chemistry/context pairs.
    Merely shuffling the rows of unordered cross-attention tokens would not.
    """
    def __init__(self, dimension):
        super().__init__()
        self.atom = nn.Embedding(len(ATOM_STATES), dimension)
        self.bond = nn.Embedding(5, dimension, padding_idx=0)
        self.combine = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.messages = nn.ModuleList(nn.Linear(dimension, dimension) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(dimension) for _ in range(2))

    def forward(self, atom_categories, bond_categories, node_context):
        n = len(atom_categories)
        if node_context.shape[0] != n:
            raise ValueError("iBAM context must be bound to every actual seed atom")
        hidden = self.combine(torch.cat((self.atom(atom_categories), node_context), -1))
        adjacent = bond_categories.ne(0).to(hidden.dtype)
        bond = self.bond(bond_categories).sum(1)
        degree = adjacent.sum(1, keepdim=True).clamp_min(1)
        for message, norm in zip(self.messages, self.norms):
            hidden = norm(hidden + torch.nn.functional.gelu((adjacent @ message(hidden) + bond) / degree))
        return hidden

    def batched(self,atoms,bonds,node_context):
        hidden=self.combine(torch.cat((self.atom(atoms),node_context),-1))
        adjacent=bonds.ne(0).to(hidden.dtype)
        # Count five bond categories instead of materializing B*N*N*D features.
        counts=torch.nn.functional.one_hot(bonds,5).to(hidden.dtype).sum(2)
        counts[...,0]=0
        bond=counts @ self.bond.weight.to(hidden.dtype)
        degree=adjacent.sum(2,keepdim=True).clamp_min(1)
        for message,norm in zip(self.messages,self.norms):
            hidden=norm(hidden+torch.nn.functional.gelu((adjacent @ message(hidden)+bond)/degree))
        return hidden


class EnsembleAnalogModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d, width = config.model_dim, config.member_width
        self.member_projection = nn.ModuleList(nn.Linear(width, d) for _ in range(config.member_count))
        self.ibam_projection = nn.ModuleList(nn.Linear(width, d, bias=False) for _ in range(config.member_count))
        self.member_type = nn.Embedding(config.member_count, d)
        self.token_type = nn.Embedding(5, d)
        self.fusion_block_type = nn.Embedding(6, d)
        self.endpoint = nn.Embedding(3, d)
        self.delta = nn.Linear(2, d, bias=False)
        self.seed_graph = SeedGraphEncoder(d)
        self.denoiser = GraphDenoiser(DenoiserConfig(n_atom_types=len(ATOM_STATES), n_bond_types=5,
            condition_dim=d, model_dim=d, n_layers=config.n_layers, n_heads=config.n_heads, dropout=.1))
        self.size = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, config.max_atoms + 1))

    def condition(self, context, seed_graph, seed_order, endpoint, *, delta=None, permutation=None):
        from bindra.heads.affinity import ENDPOINT_INDEX
        if endpoint not in ENDPOINT_INDEX:
            raise ValueError("generator endpoint must be Kd, Ki or IC50")
        members = context.get("members", [])
        if len(members) != self.config.member_count:
            raise ValueError("conditioning requires all three frozen ensemble members")
        device = self.member_type.weight.device
        n = seed_graph["count"]
        atoms = torch.as_tensor(seed_graph["atoms"][:n], device=device, dtype=torch.long)
        bonds = torch.as_tensor(seed_graph["bonds"][:n, :n], device=device, dtype=torch.long)
        endpoint_token = self.endpoint.weight[ENDPOINT_INDEX[endpoint]]
        delta_code = torch.tensor([0., 0.] if delta is None else [float(delta) / 4, 1.], device=device)
        if delta is not None and (not math.isfinite(delta) or abs(delta) > 4):
            raise ValueError("measured-delta encoding requires finite +/-4 p-unit support")
        common = endpoint_token + self.delta(delta_code)
        pieces = []
        for number, member in enumerate(members):
            def tensor(key):
                value = member[key]
                if isinstance(value, torch.Tensor) and value.requires_grad:
                    raise ValueError("conditioning affinity features must be frozen/detached")
                return torch.as_tensor(value, device=device, dtype=torch.float32)
            width = self.config.member_width
            residues = tensor("target_residues").reshape(-1, width)
            target = tensor("target_mean").reshape(1, width)
            seed = tensor("seed_tokens").reshape(-1, width)
            fusion = tensor("global_fusion").reshape(-1, width)
            ibam = tensor("seed_atom_context")[torch.as_tensor(seed_order, device=device)]
            if len(ibam) != n:
                raise ValueError("seed atom context/order mismatch")
            # Fixed token count also removes target-length leakage in seed-only.
            residues = torch.nn.functional.adaptive_avg_pool1d(residues.T[None], self.config.target_residue_tokens)[0].T
            if self.config.arm in ("global", "seed_only"):
                ibam = torch.zeros_like(ibam)
            elif self.config.arm == "uniform":
                ibam = target.expand(n, -1)
            elif self.config.arm == "shuffled":
                if permutation is None:
                    permutation = np.random.default_rng(self.config.seed).permutation(n)
                ibam = ibam[torch.as_tensor(permutation, device=device)]
            if self.config.arm == "seed_only":
                residues, target, fusion = torch.zeros_like(residues), torch.zeros_like(target), torch.zeros_like(fusion)
            elif self.config.arm == "global":
                residues = torch.zeros_like(residues)
            projection = self.member_projection[number]
            if len(fusion)!=6:raise ValueError('expected six ordered affinity fusion blocks per member')
            groups = (projection(target), projection(residues), projection(seed), projection(fusion)+self.fusion_block_type.weight,
                      self.seed_graph(atoms, bonds, self.ibam_projection[number](ibam)))
            typed = [group + self.token_type.weight[kind] + self.member_type.weight[number] + common
                     for kind, group in enumerate(groups)]
            pieces.extend(typed)
        return torch.cat(pieces, 0)

    def batch_conditions(self, examples):
        if self.config.vectorized_conditions:return self._vectorized_conditions(examples)
        conditions = [self.condition(**example) for example in examples]
        maximum = max(len(condition) for condition in conditions)
        padded = conditions[0].new_zeros(len(conditions), maximum, self.config.model_dim)
        mask = torch.zeros(len(conditions), maximum, dtype=torch.bool, device=padded.device)
        for i, condition in enumerate(conditions):
            padded[i, :len(condition)] = condition
            mask[i, :len(condition)] = True
        return padded, mask

    def _vectorized_conditions(self,examples):
        from bindra.heads.affinity import ENDPOINT_INDEX
        from torch.nn.utils.rnn import pad_sequence
        device=self.member_type.weight.device
        counts=[e['seed_graph']['count'] for e in examples];n=max(counts)
        atoms=torch.as_tensor(np.stack([e['seed_graph']['atoms'][:n] for e in examples]),device=device).long()
        bonds=torch.as_tensor(np.stack([e['seed_graph']['bonds'][:n,:n] for e in examples]),device=device).long()
        endpoint=torch.tensor([ENDPOINT_INDEX[e['endpoint']] for e in examples],device=device)
        delta=torch.tensor([[0.,0.] if e.get('delta') is None else [float(e['delta'])/4,1.] for e in examples],device=device)
        if not torch.isfinite(delta).all() or (delta[:,0].abs()>1).any():raise ValueError('unsupported delta encoding')
        common=self.endpoint(endpoint)+self.delta(delta)
        output=[];masks=[];batch=len(examples)
        for member_index in range(self.config.member_count):
            members=[e['context']['members'][member_index] for e in examples]
            def pad(key):
                values=[torch.as_tensor(m[key],dtype=torch.float32).reshape(-1,self.config.member_width) for m in members]
                if any(v.requires_grad for v in values):raise ValueError('conditioning affinity features must be frozen/detached')
                return pad_sequence(values,batch_first=True).to(device),[len(v) for v in values]
            target,_=pad('target_mean');seed,seed_lengths=pad('seed_tokens');fusion,_=pad('global_fusion')
            if fusion.shape[1]!=6:raise ValueError('expected six ordered affinity fusion blocks')
            residues=torch.stack([torch.nn.functional.adaptive_avg_pool1d(
                torch.as_tensor(m['target_residues'],dtype=torch.float32).T[None],self.config.target_residue_tokens)[0].T for m in members]).to(device)
            contexts=[]
            for e,m,count in zip(examples,members,counts):
                values=torch.as_tensor(m['seed_atom_context'],dtype=torch.float32)[torch.as_tensor(e['seed_order'])]
                if len(values)!=count:raise ValueError('seed atom context/order mismatch')
                if self.config.arm=='shuffled':
                    permutation=e.get('permutation')
                    if permutation is None:permutation=np.random.default_rng(self.config.seed).permutation(count)
                    values=values[torch.as_tensor(permutation)]
                contexts.append(values)
            ibam=pad_sequence(contexts,batch_first=True).to(device)
            if self.config.arm in ('global','seed_only'):ibam=torch.zeros_like(ibam)
            elif self.config.arm=='uniform':ibam=target.expand(-1,n,-1)
            if self.config.arm=='seed_only':residues=torch.zeros_like(residues);target=torch.zeros_like(target);fusion=torch.zeros_like(fusion)
            elif self.config.arm=='global':residues=torch.zeros_like(residues)
            projection=self.member_projection[member_index]
            groups=(projection(target),projection(residues),projection(seed),
                projection(fusion)+self.fusion_block_type.weight,
                self.seed_graph.batched(atoms,bonds,self.ibam_projection[member_index](ibam)))
            group_masks=[torch.ones(batch,g.shape[1],device=device,dtype=torch.bool) for g in groups]
            group_masks[2]=torch.arange(seed.shape[1],device=device)[None]<torch.tensor(seed_lengths,device=device)[:,None]
            group_masks[4]=torch.arange(n,device=device)[None]<torch.tensor(counts,device=device)[:,None]
            for kind,group in enumerate(groups):
                output.append(group+self.token_type.weight[kind]+self.member_type.weight[member_index]+common[:,None])
                masks.append(group_masks[kind])
        return torch.cat(output,1),torch.cat(masks,1)


class EnsembleAnalogDataset:
    def __init__(self, pairs, session, cache, *, max_atoms=64, sequence_lookup=None,
                 prepool_residues=None, cache_mib=512):
        from bindra.generation.analog import sequences
        self.session, self.root = session, Path(cache)
        self.prepool_residues=prepool_residues
        self.root.mkdir(parents=True, exist_ok=True)
        self.sequences = sequences() if sequence_lookup is None else sequence_lookup
        self.graphs, rows, exclusions = {}, [], []
        from rdkit import rdBase
        graph_identity={'pair_ids':pairs.pair_id.tolist(),'max_atoms':max_atoms,'graph_schema':GRAPH_SCHEMA,
                        'rdkit':rdBase.rdkitVersion,'atom_dtype':'uint16'}
        graph_digest=hashlib.sha256(json.dumps(graph_identity,sort_keys=True).encode()).hexdigest()
        graph_path=self.root.parent/'graph_cache'/f'{graph_digest}.pt'
        if graph_path.exists():
            cached=torch.load(graph_path,map_location='cpu',weights_only=False)
            if cached['identity']!=graph_identity:raise ValueError('generator graph cache identity mismatch')
            self.graphs=cached['graphs'];exclusions=cached['exclusions']
            rows=pairs.index[pairs.pair_id.isin(self.graphs)].tolist()
        else:
            for row in pairs.itertuples():
                try:
                    self.graphs[row.pair_id] = aligned_graphs(row.seed_smiles, row.product_smiles, max_atoms=max_atoms)
                    rows.append(row.Index)
                except (ValueError, RuntimeError) as exc:
                    exclusions.append({"pair_id": row.pair_id, "partition": row.partition, "reason": str(exc)})
            from bindra.encoders.protein_last import atomic_torch_save
            atomic_torch_save({'identity':graph_identity,'graphs':self.graphs,'exclusions':exclusions},graph_path)
        self.pairs = pairs.loc[rows].reset_index(drop=True)
        self.exclusions = exclusions
        if self.pairs.empty:
            raise ValueError("no encodable ensemble analog pairs")
        self.training_targets = sorted(set(self.pairs[self.pairs.partition == "train"].sequence_sha256))
        self.support = delta_support(self.pairs)
        self.memory, self.memory_bytes, self.memory_limit = OrderedDict(), 0, cache_mib * 1024**2
        self.target_memory=OrderedDict()

    def context(self, row, target_sequence=None):
        sequence = target_sequence or self.sequences[row.sequence_sha256]
        key = hashlib.sha256(f"{CONDITION_SCHEMA}|{self.session.checksum}|{sequence}|{row.seed_smiles}".encode()).hexdigest()
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key][0]
        path = self.root / f"{key}.pt"
        if path.exists():
            result = torch.load(path, map_location="cpu", weights_only=False)
        else:
            result = self.session.conditioning(sequence, row.seed_smiles, row.endpoint)
            if result.get("affinity_checkpoint_sha256") != self.session.checksum:
                raise ValueError("conditioning cache ensemble identity mismatch")
            temporary = path.with_suffix(".pt.tmp")
            torch.save(result, temporary)
            temporary.replace(path)
        if result.get("affinity_checkpoint_sha256") != self.session.checksum:
            raise ValueError("conditioning cache ensemble identity mismatch")
        from bindra.ensemble import FEATURE_SCHEMA
        if result.get('feature_schema')!=FEATURE_SCHEMA or result.get('conditioning_affinity_scale')!='pKd':
            raise ValueError('conditioning cache feature schema or affinity scale mismatch')
        if len(result.get('members',[]))!=3 or any(member.get('checkpoint_sha256')!=expected['sha256']
                for member,expected in zip(result['members'],self.session.members)):
            raise ValueError('conditioning cache member identity/order mismatch')
        for member in result["members"]:
            if "target_reference" in member:
                reference=member['target_reference']
                if reference not in self.target_memory:
                    self.target_memory[reference]=torch.load(reference,map_location='cpu',weights_only=False)
                    if self.prepool_residues:
                        target=self.target_memory[reference]
                        target['target_residues']=torch.nn.functional.adaptive_avg_pool1d(
                            target['target_residues'].float().T[None],self.prepool_residues)[0].T.contiguous()
                    while len(self.target_memory)>64:self.target_memory.popitem(last=False)
                self.target_memory.move_to_end(reference)
                target=self.target_memory[reference]
                member.update(target)
        size = sum(value.numel() * value.element_size() for member in result["members"] for value in member.values() if isinstance(value, torch.Tensor))
        while self.memory and size + self.memory_bytes > self.memory_limit:
            _, (_, removed) = self.memory.popitem(last=False)
            self.memory_bytes -= removed
        if size < self.memory_limit:
            self.memory[key] = result, size
            self.memory_bytes += size
        return result

    def batch(self, indices, config, device, *, training, epoch=0):
        examples, atoms, bonds, counts, keep = [], [], [], [], []
        for i in indices:
            row = self.pairs.iloc[int(i)]
            # Stable per-example/per-epoch controls, independent of batch order.
            digest = hashlib.sha256(f"{config.seed}|{epoch if training else 'validation'}|{row.pair_id}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            seed, product, order = self.graphs[row.pair_id]
            target = None
            if config.arm == "target_shuffled":
                target = self.sequences[shuffled_target(row.sequence_sha256, row.seed_smiles, self.training_targets)]
            requested = float(row.delta) if bool(row.delta_eligible) else None
            if not supported_delta(self.support, row.sequence_sha256, row.endpoint, requested):
                requested = None
            if training and rng.random() < config.delta_drop_probability:
                requested = None
            examples.append({"context": self.context(row, target), "seed_graph": seed,
                "seed_order": order, "endpoint": row.endpoint, "delta": requested,
                "permutation": rng.permutation(seed["count"])})
            atoms.append(product["atoms"])
            bonds.append(product["bonds"])
            counts.append(product["count"])
            keep.append(np.arange(config.max_atoms) < seed["core_count"])
        categories = torch.as_tensor(np.stack(atoms), device=device).long()
        edges = torch.as_tensor(np.stack(bonds), device=device).long()
        sizes = torch.tensor(counts, device=device)
        if config.trim_graphs:
            maximum=max(counts)
            categories=categories[:,:maximum];edges=edges[:,:maximum,:maximum]
            keep=np.stack(keep)[:,:maximum]
        else:keep=np.stack(keep)
        mask = torch.arange(categories.shape[1], device=device)[None] < sizes[:, None]
        return (torch.nn.functional.one_hot(categories, len(ATOM_STATES)).float(),
                torch.nn.functional.one_hot(edges, 5).float(), torch.as_tensor(keep, device=device),
                sizes, mask, examples)


def balanced_weights(pairs):
    """Equal endpoint mass, then equal connected-series mass within endpoint."""
    counts = pairs.groupby(["endpoint", "series_component"]).size()
    series = pairs.groupby("endpoint").series_component.nunique()
    weights = np.array([1 / (series[row.endpoint] * counts.loc[(row.endpoint, row.series_component)])
                        for row in pairs.itertuples()], dtype=float)
    return weights / weights.mean()


def _atomic_save(payload, path):
    from bindra.encoders.protein_last import atomic_torch_save
    atomic_torch_save(payload, path)


def configure_generator_acceleration(model, dataset, indices, config, device, noise):
    """Numerical gate on training-only examples before Triton MLP training."""
    if device.type!='cuda' or not config.compiled_segments:
        return {'requested':False,'passed':True,'backend':'eager'}
    from bindra.manuscript.speed import guarded_compile,compilation_status
    with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()]):
        torch.manual_seed(config.seed)
        atoms,bonds,keep,sizes,mask,examples=dataset.batch(indices[:2],config,device,training=False)
        t=torch.full((len(indices[:2]),),max(1,config.timesteps//2),device=device,dtype=torch.long)
        noisy_atoms,noisy_bonds=noise.q_sample(atoms,bonds,t,keep=keep)
        model.eval()
        def evaluate():
            model.zero_grad(set_to_none=True)
            condition,cmask=model.batch_conditions(examples)
            a,b=model.denoiser(noisy_atoms,noisy_bonds,t,condition,mask,cmask)
            size=model.size(condition.mean(1))
            loss=a.square().mean()+b.square().mean()+size.square().mean()
            loss.backward()
            return (a.detach(),b.detach(),size.detach()),{k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
        expected,gradients=evaluate()
        for name,layer in (('atom_input',model.denoiser.atom_in),('time_mlp',model.denoiser.time_in),
                           ('bond_mlp',model.denoiser.bond_out),('size_mlp',model.size)):
            layer.forward=guarded_compile(layer.forward,'generator_'+name)
        actual,new_gradients=evaluate()
        output_diff=max(float((a-b).abs().max()) for a,b in zip(expected,actual))
        norm=torch.sqrt(sum(value.square().sum() for value in gradients.values()))
        matching=gradients.keys()==new_gradients.keys()
        relative=float(torch.sqrt(sum((value-new_gradients[key]).square().sum() for key,value in gradients.items()))/norm.clamp_min(1e-8)) if matching else float('inf')
        model.zero_grad(set_to_none=True);model.train()
    return {'requested':True,'passed':matching and output_diff<=1e-4 and relative<=1e-3,
        'backend':'Inductor/Triton deterministic MLP segments; attention/dropout remain eager',
        'prediction_max_absolute_difference_fp32':output_diff,'gradient_relative_l2':relative,
        'criteria':{'prediction_atol':1e-4,'gradient_relative_l2':1e-3},'training_pair_ids':dataset.pairs.iloc[indices[:2]].pair_id.tolist(),
        'compiler_status':compilation_status(),'RNG_preserved':True}


def train(pairs_path, session, *, out, config=None, condition_cache=None, sequence_lookup=None):
    """Train or resume one independent arm/seed; session is always frozen."""
    from bindra.training.generation import _masked_cross_entropy
    config = config or EnsembleAnalogConfig()
    if config.vectorized_conditions:torch.set_num_threads(min(4,torch.get_num_threads()))
    device = torch.device(session.device)
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 12 * 1024**3:
        raise ValueError("generator training requires at least 12 GiB VRAM")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    out, pairs_path = Path(out), Path(pairs_path)
    out.mkdir(parents=True, exist_ok=True)
    identity = training_identity(pairs_path,session,config)
    if (out/'training_complete.json').exists():
        complete=json.loads((out/'training_complete.json').read_text())
        saved=torch.load(out/'best.pt',map_location='cpu',weights_only=False,mmap=True)
        if saved['identity']!=identity or complete['checkpoint_sha256']!=sha256(out/'best.pt'):
            raise ValueError('completed generator identity mismatch')
        return out/'best.pt'
    manifest = json.loads(pairs_path.with_name("cohort_manifest.json").read_text())
    if manifest["pair_table_sha256"] != sha256(pairs_path):
        raise ValueError("generator cohort checksum mismatch")
    pairs = pd.read_parquet(pairs_path)
    audit_components(pairs)
    heldout = pairs[pairs.partition.isin(["val", "test"])]
    if heldout.ligand_pretraining_exposed.any() or heldout.davis_supervised_chemistry_exposed.any():
        raise ValueError("conditioning ensemble exposed to generator evaluation chemistry")
    dataset = EnsembleAnalogDataset(pairs[pairs.partition.isin(["train", "val"])], session,
        condition_cache or out.parent / "condition_cache", max_atoms=config.max_atoms, sequence_lookup=sequence_lookup,
        prepool_residues=config.target_residue_tokens if config.prepool_residues else None,cache_mib=config.condition_cache_mib)
    train_ids = np.flatnonzero(dataset.pairs.partition.to_numpy() == "train")
    validation_ids = np.flatnonzero(dataset.pairs.partition.to_numpy() == "val")
    if not len(train_ids) or not len(validation_ids):
        raise ValueError("encodable train and validation edits required")
    weights = balanced_weights(dataset.pairs.iloc[train_ids])
    atom_counts, bond_counts = np.zeros(len(ATOM_STATES)), np.zeros(5)
    for i in train_ids:
        _, product, _ = dataset.graphs[dataset.pairs.iloc[i].pair_id]
        n = product["count"]
        atom_counts += np.bincount(product["atoms"][:n], minlength=len(ATOM_STATES))
        bond_counts += np.bincount(product["bonds"][:n, :n][np.triu_indices(n, 1)], minlength=5)
    noise = DiscreteGraphNoise(CategoricalMarginals.from_counts(torch.tensor(atom_counts), torch.tensor(bond_counts), smoothing=1e-6), timesteps=config.timesteps)
    model = EnsembleAnalogModel(config).to(device)
    acceleration=configure_generator_acceleration(model,dataset,train_ids,config,device,noise)
    write_json(out/'acceleration_verification.json',acceleration)
    if not acceleration['passed']:raise ValueError('generator acceleration prediction/gradient numerical gate failed')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
                                 fused=device.type == "cuda")
    ema = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history, best, bad, start = [], float("inf"), 0, 0
    identity = training_identity(pairs_path,session,config)
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("ensemble generator resume provenance mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema, history, best, bad, start = saved["ema"], saved["history"], saved["best"], saved["bad"], saved["epoch"] + 1
        torch.set_rng_state(saved["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
    def loss_for(indices, training, epoch):
        atoms, bonds, keep, sizes, mask, examples = dataset.batch(indices, config, device, training=training, epoch=epoch)
        t = torch.randint(1, config.timesteps + 1, (len(indices),), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            conditions, condition_mask = model.batch_conditions(examples)
            noisy_atoms, noisy_bonds = noise.q_sample(atoms, bonds, t, keep=keep)
            alogits, blogits = model.denoiser(noisy_atoms, noisy_bonds, t, conditions, mask, condition_mask)
            atom_mask=mask & ~keep
            atom_ce=torch.nn.functional.cross_entropy(alogits.float().transpose(1,2),atoms.argmax(-1),reduction='none')
            atom_loss=(atom_ce*atom_mask).sum(1)/atom_mask.sum(1).clamp_min(1)
            pair=mask[:,:,None]&mask[:,None,:]&~(keep[:,:,None]&keep[:,None,:])
            pair=pair&torch.triu(torch.ones_like(pair),diagonal=1)
            bond_ce=torch.nn.functional.cross_entropy(blogits.float().permute(0,3,1,2),bonds.argmax(-1),reduction='none')
            bond_loss=(bond_ce*pair).sum((1,2))/pair.sum((1,2)).clamp_min(1)
            pooled=(conditions*condition_mask[:,:,None]).sum(1)/condition_mask.sum(1,keepdim=True).clamp_min(1)
            size_loss=torch.nn.functional.cross_entropy(model.size(pooled).float(),sizes,reduction='none')
            losses=(atom_loss+config.bond_weight*bond_loss+config.size_weight*size_loss).float()
        if device.type=='cuda':torch._assert_async(torch.isfinite(losses).all(),'nonfinite generator loss')
        elif not torch.isfinite(losses).all():raise RuntimeError('nonfinite generator loss')
        return losses
    def checkpoint(epoch, destination):
        _atomic_save({"kind": CHECKPOINT_KIND, "identity": identity, "config": asdict(config), "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "ema": ema, "history": history, "best": best, "bad": bad, "epoch": epoch,
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "marginals": {"atom": noise.marginals.atom, "bond": noise.marginals.bond}, "graph_schema": GRAPH_SCHEMA,
            "atom_states": ATOM_STATES, "condition_schema": CONDITION_SCHEMA,
            "training_atom_support": (atom_counts>0).tolist(),
            "delta_support": dataset.support, "training_targets": dataset.training_targets,
            "training_pair_ids": dataset.pairs.iloc[train_ids].pair_id.tolist(),
            "validation_pair_ids": dataset.pairs.iloc[validation_ids].pair_id.tolist(),
            "affinity_members": getattr(session, "members", None), "independent_training": True,
            "conditioning_model_frozen": True, "affinity_scale": "pKd"}, destination)
    if not (out / "memory_profile.json").exists():
        largest = sorted(train_ids, key=lambda i: dataset.graphs[dataset.pairs.iloc[i].pair_id][0]["count"], reverse=True)[:config.batch_size]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            model.train()
            loss_for(largest, True, 0).mean().backward()
            optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        from bindra.manuscript.generator_schedule import required_runs
        planned_fits=len(required_runs(out.parent.parent))
        write_json(out / "memory_profile.json", {"n_pairs": len(largest), "seconds": seconds,'planned_generator_fits':planned_fits,
            "training_steps_estimate_all_arms_seeds": planned_fits * config.epochs * math.ceil(len(train_ids) / config.batch_size),
            "training_hours_rough_excluding_validation_cache_and_sampling": planned_fits * config.epochs * math.ceil(len(train_ids) / config.batch_size) * seconds / 3600,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
            "optimizer_steps": 0, "rng_preserved": True, "ETA_qualification": "first batch includes conditioning-cache construction; profile steady-state sampling separately"})
    for epoch in range(start, config.epochs):
        model.train()
        order = train_ids.copy()
        np.random.default_rng(config.seed + epoch).shuffle(order)
        if config.length_bucketing:
            rng=np.random.default_rng(config.seed+epoch)
            pools=[sorted(order[i:i+config.batch_size*16],key=lambda j:dataset.graphs[dataset.pairs.iloc[j].pair_id][1]['count'])
                   for i in range(0,len(order),config.batch_size*16)]
            chunks=[pool[i:i+config.batch_size] for pool in pools for i in range(0,len(pool),config.batch_size)]
            rng.shuffle(chunks);order=np.array([index for chunk in chunks for index in chunk])
        started, total, denominator = time.perf_counter(), torch.zeros((),device=device), 0.
        last_progress=0.
        weight_lookup = dict(zip(train_ids, weights))
        for offset in range(0, len(order), config.batch_size):
            chunk = order[offset:offset + config.batch_size]
            losses = loss_for(chunk, True, epoch)
            weight = losses.new_tensor([weight_lookup[int(i)] for i in chunk])
            # Population-normalized importance weighting preserves equal
            # endpoint/series mass without changing the number of updates.
            loss = (losses * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            with torch.no_grad():
                for key, value in model.state_dict().items():
                    ema[key].lerp_(value, 1 - config.ema_decay)
            total += (losses.detach() * weight).sum()
            denominator += sum(weight_lookup[int(i)] for i in chunk)
            if time.perf_counter()-last_progress>=2 or offset+config.batch_size>=len(order):
                write_json(out / "progress.json", {"state": "training", "arm": config.arm, "seed": config.seed,
                    "epoch": epoch + 1, "epochs": config.epochs, "batch": offset // config.batch_size + 1,
                    "batches": math.ceil(len(order) / config.batch_size), "pairs": len(train_ids), "updated_at": timestamp()})
                last_progress=time.perf_counter()
        training_seconds = time.perf_counter() - started
        total=float(total)
        raw = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(ema)
        model.eval()
        validation_losses = []
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.no_grad():
            torch.manual_seed(config.seed)
            for offset in range(0, len(validation_ids), config.batch_size):
                validation_losses.extend(loss_for(validation_ids[offset:offset + config.batch_size], False, epoch).cpu().tolist())
        validation_weights = balanced_weights(dataset.pairs.iloc[validation_ids])
        validation = float(np.average(validation_losses, weights=validation_weights))
        model.load_state_dict(raw)
        history.append({"epoch": epoch + 1, "training_loss": total / denominator, "validation_loss": validation,
                        "training_seconds": training_seconds, "pairs_per_second": len(train_ids) / training_seconds})
        if validation < best:
            best, bad = validation, 0
            checkpoint(epoch, out / "best.pt")
        else:
            bad += 1
        checkpoint(epoch, out / "last.pt")
        write_json(out / "history.json", {"config": asdict(config), "identity": identity, "history": history,
            "graph_exclusions": dataset.exclusions, "balanced_selection": "equal endpoint, then equal chemical component",
            "independent_training": True, "conditioning_model_frozen": True, "primary_model_outcome": "DTA prediction performance"})
        print(f"Ensemble generator {config.arm} seed {config.seed} epoch {epoch+1}: train={total/denominator:.5f} validation={validation:.5f}", flush=True)
        if bad >= config.patience:
            break
    write_json(out / "training_complete.json", {"finished_at": timestamp(), "best_validation_loss": best,
                                               "epochs": len(history), "checkpoint_sha256": sha256(out / "best.pt")})
    return out / "best.pt"


def generate(session, checkpoint, sequence, seed_smiles, endpoint="Kd", *, n=100, delta=None,
             random_seed=SEEDS[0], out=None, sequence_lookup=None,
             sampling_policy=None,sampling_steps=None,score_affinity=None,assign_core_stereo=None,exact_posterior=None):
    """Export all raw draws, including failures; pKd is a selection hypothesis."""
    from bindra.generation.digress.sampler import ScaffoldConstraint, sample
    if n < 1:
        raise ValueError("positive sampling budget required")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("kind") != CHECKPOINT_KIND or payload.get("condition_schema") != CONDITION_SCHEMA:
        raise ValueError("unsupported ensemble generator checkpoint")
    if payload["identity"]["affinity_sha256"] != session.checksum:
        raise ValueError("generator/ensemble checksum mismatch")
    if payload.get("graph_schema") != GRAPH_SCHEMA or tuple(payload.get("atom_states", ())) != ATOM_STATES:
        raise ValueError("generator graph schema mismatch")
    digest = hashlib.sha256(sequence.encode()).hexdigest()
    if not supported_delta(payload["delta_support"], digest, endpoint, delta):
        raise ValueError("requested delta lacks verified measured training support")
    config, device = EnsembleAnalogConfig(**payload["config"]), torch.device(session.device)
    from dataclasses import replace
    config=replace(config,**({} if sampling_policy is None else {'sampling_policy':sampling_policy}),
        **({} if sampling_steps is None else {'sampling_steps':sampling_steps}),
        **({} if score_affinity is None else {'score_samples':score_affinity}),
        **({} if assign_core_stereo is None else {'assign_core_stereo':assign_core_stereo}),
        **({} if exact_posterior is None else {'exact_posterior':exact_posterior}))
    model = EnsembleAnalogModel(config).to(device).eval()
    model.load_state_dict(payload["ema"])
    seed, _, order = aligned_graphs(seed_smiles, max_atoms=config.max_atoms)
    conditioning_sequence = sequence
    if config.arm == "target_shuffled":
        from bindra.generation.analog import sequences
        lookup = sequences() if sequence_lookup is None else sequence_lookup
        conditioning_sequence = lookup[shuffled_target(digest,seed_smiles,payload['training_targets'])]
    context = session.conditioning(conditioning_sequence, seed_smiles, endpoint)
    noise = DiscreteGraphNoise(CategoricalMarginals(**payload["marginals"]), timesteps=config.timesteps)
    rng = torch.Generator(device=device).manual_seed(random_seed)
    final_draw=None
    if config.sampling_policy=='valence-connected-v1':
        from bindra.generation.digress.chemistry import ValenceConnectedDraw
        support=payload.get('training_atom_support',(payload['marginals']['atom']>1e-9).tolist())
        final_draw=ValenceConnectedDraw(ATOM_STATES,support,seed_graph=seed)
    permutation = np.random.default_rng(random_seed).permutation(seed["count"])
    started = time.perf_counter()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        conditions = model.condition(context, seed, order, endpoint, delta=delta, permutation=permutation)
        logits = model.size(conditions.mean(0)).float()
        logits[:max(1, seed["core_count"])]=float("-inf")
        sizes = torch.multinomial(logits.softmax(0), n, replacement=True, generator=rng)
        rows = []
        for offset in range(0, n, config.batch_size):
            chosen = sizes[offset:offset + config.batch_size]
            count = len(chosen)
            mask = torch.arange(config.max_atoms, device=device)[None] < chosen[:, None]
            keep = (torch.arange(config.max_atoms, device=device) < seed["core_count"])[None].expand(count, -1)
            atom = torch.nn.functional.one_hot(torch.as_tensor(seed["atoms"], device=device).long(), len(ATOM_STATES)).float()[None].expand(count, -1, -1)
            bond = torch.nn.functional.one_hot(torch.as_tensor(seed["bonds"], device=device).long(), 5).float()[None].expand(count, -1, -1, -1)
            atoms, bonds = sample(model.denoiser, noise, conditions=conditions[None].expand(count, -1, -1), atom_mask=mask,
                                  constraint=ScaffoldConstraint(keep, atom, bond), generator=rng,
                                  sampling_steps=config.sampling_steps,exact_posterior=config.exact_posterior,final_draw=final_draw)
            for i, size in enumerate(chosen.tolist()):
                result = decode(atoms[i, :size].argmax(-1).cpu().numpy(), bonds[i, :size, :size].argmax(-1).cpu().numpy(), seed,
                    assign_core_stereo=config.assign_core_stereo)
                result.update(sample_id=offset + i, sampled_atom_count=size, requested_delta=delta, random_seed=random_seed)
                if final_draw is not None:result['constraint_failure']=final_draw.failures[i]
                # Raw categories make each rejected graph inspectable and reproducible.
                result["atom_categories"] = atoms[i, :size].argmax(-1).cpu().tolist()
                result["bond_categories"] = bonds[i, :size, :size].argmax(-1).cpu().tolist()
                rows.append(result)
    elapsed = time.perf_counter() - started
    from rdkit import Chem
    seed_identity = Chem.MolToSmiles(Chem.MolFromSmiles(seed_smiles), isomericSmiles=True)
    frame = pd.DataFrame(rows)
    frame["seed_copy"] = frame.smiles.eq(seed_identity)
    frame["duplicate"] = frame.smiles.notna() & frame.smiles.duplicated()
    frame["predicted_pKd"] = np.nan
    valid = frame[frame.raw_valid & ~frame.seed_copy & ~frame.duplicate]
    if len(valid) and config.score_samples:
        values = session.predict_many(sequence, valid.smiles.tolist())
        frame.loc[valid.index, "predicted_pKd"] = np.asarray(values).reshape(-1)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out / "samples.parquet", index=False)
        frame.to_csv(out / "samples.csv", index=False)
        write_json(out / "manifest.json", {"affinity_ensemble_sha256": session.checksum,
            "generator_sha256": sha256(checkpoint), "sequence_sha256": digest, "conditioning_sequence": conditioning_sequence,
            "seed_smiles": seed_smiles, "endpoint_label": endpoint, "affinity_score_scale": "pKd",
            "n_requested": n, "random_seed": random_seed, "requested_delta": delta, "sampling_seconds": elapsed,
            "sampling_policy":config.sampling_policy,"sampling_steps":config.sampling_steps or config.timesteps,
            "exact_categorical_posterior":config.exact_posterior,"affinity_scoring_enabled":config.score_samples,
            "assign_core_absolute_stereochemistry":config.assign_core_stereo,
            "sampling_policy_limitations":'editable aromatic bonds excluded; scaffold aromatic bonds preserved; failed constrained draws retained' if final_draw is not None else None,
            "samples_per_second": n / elapsed, "repair_policy": "none; all rejected draws exported",
            "prediction_is_selection_hypothesis": True, "graph_and_core_stereo_policy": "mapped core stereo preserved; specified editable stereo excluded; new unspecified stereocenters flagged"})
        with Chem.SDWriter(str(out / "candidates.sdf")) as writer:
            for row in valid.itertuples():
                mol = Chem.MolFromSmiles(row.smiles)
                mol.SetProp("sample_id", str(row.sample_id))
                mol.SetProp("predicted_pKd", str(frame.loc[row.Index, "predicted_pKd"]))
                writer.write(mol)
        write_json(out/'complete.json',{'generator_sha256':sha256(checkpoint),'n_samples':len(frame),
            'affinity_ensemble_sha256':session.checksum,
            'artifacts':{name:sha256(out/name) for name in ('samples.parquet','samples.csv','candidates.sdf','manifest.json')}})
    return frame


def evaluate_samples(samples, query, measured, training_smiles, pretraining_smiles, davis_smiles):
    """Retrospective measured recovery and chemistry metrics, never potency proof."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    valid = sorted(set(samples.loc[samples.raw_valid, "smiles"].dropna()))
    nonseed = sorted(set(samples.loc[samples.raw_valid & ~samples.seed_copy, "smiles"].dropna()))
    measured_products = set(measured.product_smiles)
    recovered = set(valid) & measured_products
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(smiles)) for smiles in nonseed]
    seed_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(query.seed_smiles))
    diversity = [1 - DataStructs.TanimotoSimilarity(a, b) for i, a in enumerate(fps) for b in fps[:i]]
    def novelty(corpus):
        return float(np.mean([smiles not in corpus for smiles in nonseed])) if nonseed else None
    return {"query": query.pair_id, "sequence_sha256": query.sequence_sha256, "endpoint": query.endpoint,
        "series_component": query.series_component, "primary_strict_kd": bool(query.primary_strict_kd),
        "n_samples": len(samples), "raw_validity": float(samples.raw_valid.mean()),
        "repaired_validity": float(samples.repaired_valid.mean()),
        "uniqueness": len(valid) / int(samples.raw_valid.sum()) if samples.raw_valid.any() else None,
        "seed_copy_fraction": float(samples.seed_copy.mean()), "training_novelty": novelty(set(training_smiles)),
        "pretraining_novelty": novelty(set(pretraining_smiles)), "davis_supervision_novelty": novelty(set(davis_smiles)),
        "internal_diversity": float(np.mean(diversity)) if diversity else None,
        "mean_seed_similarity": float(np.mean([DataStructs.TanimotoSimilarity(seed_fp, fp) for fp in fps])) if fps else None,
        "scaffold_retention_over_all_samples": float(samples.scaffold_preserved.mean()),
        "measured_analog_recovered": len(recovered), "measured_analogs_available": len(measured_products),
        "measured_analog_recovery": len(recovered) / len(measured_products) if measured_products else None,
        "recovered_smiles": sorted(recovered), "rejection_reasons": dict(Counter(samples.reason.dropna())),
        "novelty_scope": "canonical exact molecular identity; not a claim that compounds are unknown to public chemistry",
        "predicted_improvement_is_not_measured_improvement": True}


def run_study(pairs_path, session, *, out, maximum_queries=50, sequence_lookup=None, config=None, shared_root=None):
    """Sequential declared generator schedule; preserves all historical fits."""
    from bindra.generation.analog import sequences
    from bindra.manuscript.protocol import load_benchmark
    import gzip
    out, pairs_path = Path(out), Path(pairs_path)
    shared_root=out if shared_root is None else Path(shared_root)
    if config is None and (out/'config.json').exists():
        config=EnsembleAnalogConfig(**json.loads((out/'config.json').read_text()))
    out.mkdir(parents=True, exist_ok=True)
    from bindra.manuscript.generator_schedule import load_schedule
    schedule=load_schedule(out)
    pending=next((request for request in schedule['runs']
                  if not (out/request['arm']/f"seed-{request['seed']}"/'complete.json').exists()),None)
    if pending:
        write_json(out/'active_run.json',{**pending,'phase':'initializing','at':timestamp()})
    # Reuse the sole affinity worker for the small, separately labeled focal
    # case after shared caching, before independent generator fitting.
    from bindra.manuscript.focal_case import score as score_focal_case
    score_focal_case(session,shared_root.parent)
    pairs = pd.read_parquet(pairs_path)
    lookup = sequences() if sequence_lookup is None else sequence_lookup
    benchmark = load_benchmark("davis")
    from rdkit import Chem
    # Compare canonical molecular graphs, including individual salt fragments.
    davis_smiles=set()
    for text in benchmark.frame.smiles.unique():
        molecule=Chem.MolFromSmiles(text)
        if molecule is None:raise ValueError('unparseable Davis novelty reference')
        davis_smiles.add(Chem.MolToSmiles(molecule,isomericSmiles=True))
        davis_smiles.update(Chem.MolToSmiles(fragment,isomericSmiles=True) for fragment in Chem.GetMolFrags(molecule,asMols=True))
    queries, selection = select_queries(pairs, set(benchmark.frame.sequence), maximum=maximum_queries)
    path = out / "queries.parquet"
    if path.exists() and not pd.read_parquet(path).equals(queries):
        raise ValueError("refusing to change frozen generator evaluation queries")
    queries.to_parquet(path, index=False)
    write_json(out / "query_selection.json", {**selection, "query_sha256": sha256(path), "affinity_ensemble_sha256": session.checksum})
    cohort = json.loads(pairs_path.with_name("cohort_manifest.json").read_text())
    pretraining = json.loads(Path(cohort["ligand_pretraining_manifest"]["path"]).read_text())
    with gzip.open(pretraining["molecules_file"], "rt", encoding="utf-8") as handle:
        pretrained_smiles = {line.strip() for line in handle if line.strip()}
    train = pairs[pairs.partition == "train"]
    training_smiles = set(train.seed_smiles) | set(train.product_smiles)
    for request in schedule['runs']:
        arm,seed=request['arm'],request['seed']
        destination = out / arm / f"seed-{seed}"
        if (destination / "complete.json").exists():
            continue
        write_json(out/'active_run.json',{'arm':arm,'seed':seed,'phase':'training','stage':request['stage'],'at':timestamp()})
        specification = {**asdict(config or EnsembleAnalogConfig()), "seed": seed, "arm": arm}
        checkpoint = train_generator = globals()["train"](pairs_path, session, out=destination,
            config=EnsembleAnalogConfig(**specification), condition_cache=shared_root / "condition_cache", sequence_lookup=lookup)
        write_json(out/'active_run.json',{'arm':arm,'seed':seed,'phase':'sampling','stage':request['stage'],'at':timestamp()})
        reports = []
        for query in queries.itertuples():
            sample_out = destination / "evaluation" / query.pair_id
            if (sample_out / "complete.json").exists():
                complete=json.loads((sample_out/'complete.json').read_text())
                if any(sha256(sample_out/name)!=digest for name,digest in complete['artifacts'].items()):
                    raise ValueError('completed generator sample artifact checksum mismatch')
                samples = pd.read_parquet(sample_out / "samples.parquet")
                manifest = json.loads((sample_out / "manifest.json").read_text())
                if manifest["generator_sha256"] != sha256(checkpoint) or len(samples) != 100:
                    raise ValueError("frozen generator sample provenance mismatch")
            else:
                if sample_out.exists():
                    # Preserve interrupted exports before deterministic replay.
                    stamp=str(time.time_ns())
                    for partial in list(sample_out.iterdir()):
                        if partial.is_file() and '.interrupted-' not in partial.name:
                            partial.rename(partial.with_name(partial.name+'.interrupted-'+stamp))
                # Primary evaluation is unconditional on requested delta;
                # measured-delta requests require a separately supported arm.
                samples = generate(session, checkpoint, lookup[query.sequence_sha256], query.seed_smiles,
                    query.endpoint, n=100, random_seed=seed, out=sample_out, sequence_lookup=lookup)
            measured = pairs[(pairs.partition == "test") & (pairs.sequence_sha256 == query.sequence_sha256) &
                (pairs.endpoint == query.endpoint) & (pairs.seed_identity == query.seed_identity) &
                (pairs.comparability_group_id == query.comparability_group_id)]
            reports.append(evaluate_samples(samples, query, measured, training_smiles, pretrained_smiles, davis_smiles))
        write_json(destination / "evaluation.json", {"queries": reports, "arm": arm, "seed": seed,
            "sample_budget": 100, "affinity_ensemble_sha256": session.checksum, "generator_sha256": sha256(checkpoint)})
        write_json(destination / "complete.json", {"finished_at": timestamp(), "n_queries": len(reports), "arm": arm, "seed": seed})
    return out
