"""Independent, target/seed/iBAM-conditioned graph diffusion for BINDRA.

v2 fixes missing target conditioning, incompatible seed/product atom order,
fixed-size sampling and discarded formal charge. Existing v1 artifacts remain
loadable through the legacy CLI; v2 checkpoints require the unified workflow.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib
import json
import math
import time
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
from torch import nn
from bindra.manuscript.artifacts import write_json,sha256
from bindra.generation.digress.graphs import ATOM_VOCABULARY,BOND_VOCABULARY

CHARGES=(0,1,-1,2,-2)
# Explicit H distinguishes aromatic [nH] from n; dropping it makes even a
# perfectly reconstructed indole graph fail sanitization or change identity.
ATOM_STATES=(("<pad>",0,0),)+tuple((element,charge,h) for element in ATOM_VOCABULARY[1:] for charge in CHARGES for h in range(5))
ATOM_INDEX={state:i for i,state in enumerate(ATOM_STATES)}
GRAPH_SCHEMA="bindra-analog-v2-element-charge-explicitH"
CONDITION_SCHEMA="bindra-clean-seed-context-v2"

def delta_support(pairs,sequence_lookup):
    """Only encodable training edits establish requested-delta support."""
    result={}
    for (digest,endpoint),group in pairs[pairs.partition=="train"].groupby(["sequence_sha256","endpoint"]):
        values=group.delta.to_numpy(float)
        if not np.isfinite(values).all():raise ValueError("nonfinite measured training delta")
        sequence=sequence_lookup[digest]
        key=hashlib.sha256(sequence.encode()).hexdigest()+"|"+endpoint
        result[key]={"n_pairs":len(values),"minimum":float(values.min()),"maximum":float(values.max())}
    return result

def supported_delta(payload,sequence,endpoint,delta):
    if delta is None:return True
    key=hashlib.sha256(sequence.encode()).hexdigest()+"|"+endpoint
    support=payload.get("delta_support",{}).get(key)
    return bool(support and support["minimum"]<=delta<=support["maximum"])

@dataclass
class AnalogConfig:
    model_dim:int=256
    n_layers:int=4
    n_heads:int=8
    max_atoms:int=64
    timesteps:int=500
    learning_rate:float=1e-4
    weight_decay:float=.01
    epochs:int=20
    patience:int=3
    batch_size:int=32
    seed:int=20261001
    arm:str="structured"
    bond_weight:float=.5
    size_weight:float=.1
    ema_decay:float=.999
    delta_drop_probability:float=.2

def aligned_graphs(seed_smiles,product_smiles=None,max_atoms=64):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    seed=Chem.MolFromSmiles(seed_smiles)
    if seed is None:raise ValueError("invalid seed")
    core=MurckoScaffold.GetScaffoldForMol(seed)
    if not core.GetNumAtoms():raise ValueError("acyclic seed needs an explicit user core; Murcko core is empty")
    seed_match=min(seed.GetSubstructMatches(core,uniquify=False,useChirality=True))
    seed_order=list(seed_match)+[i for i in range(seed.GetNumAtoms()) if i not in seed_match]
    seed=Chem.RenumberAtoms(seed,seed_order)
    core_count=len(seed_match)
    product=None
    if product_smiles is not None:
        product=Chem.MolFromSmiles(product_smiles)
        if product is None:raise ValueError("invalid product")
        matches=product.GetSubstructMatches(core,uniquify=False,useChirality=True)
        if not matches:raise ValueError("seed core not preserved in measured product")
        match=min(matches)
        product=Chem.RenumberAtoms(product,list(match)+[i for i in range(product.GetNumAtoms()) if i not in match])
    def encode(mol):
        if mol.GetNumAtoms()>max_atoms:raise ValueError("molecule exceeds atom cap")
        if len(Chem.GetMolFrags(mol))!=1:raise ValueError("disconnected input")
        # Element × charge × explicit-H categories can exceed255.
        atoms=np.zeros(max_atoms,np.uint16);bonds=np.zeros((max_atoms,max_atoms),np.uint8)
        stereo={};stereo_bonds=[]
        Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
        for atom in mol.GetAtoms():
            if atom.GetIsotope():raise ValueError("specified isotopes unsupported in v2")
            state=(atom.GetSymbol(),atom.GetFormalCharge(),atom.GetNumExplicitHs())
            if state not in ATOM_INDEX:raise ValueError("unsupported element, charge or explicit hydrogen count")
            atoms[atom.GetIdx()]=ATOM_INDEX[state]
            if atom.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED:
                if atom.GetIdx()>=core_count:raise ValueError("specified stereochemistry in editable region unsupported in v2")
                stereo[str(atom.GetIdx())]={"tag":int(atom.GetChiralTag()),"cip":atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None}
        for bond in mol.GetBonds():
            a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
            bonds[a,b]=bonds[b,a]=BOND_VOCABULARY.index(str(bond.GetBondType()))
            if bond.GetStereo()!=Chem.BondStereo.STEREONONE:
                if max(a,b,*bond.GetStereoAtoms())>=core_count:raise ValueError("editable double-bond stereochemistry unsupported in v2")
                stereo_bonds.append({"a":a,"b":b,"atoms":list(bond.GetStereoAtoms()),"stereo":int(bond.GetStereo())})
        return {"atoms":atoms,"bonds":bonds,"count":mol.GetNumAtoms(),"core_count":core_count,"stereo":stereo,"stereo_bonds":stereo_bonds}
    seed_graph=encode(seed);product_graph=encode(product) if product is not None else None
    if product_graph is not None:
        k=core_count
        if not np.array_equal(seed_graph["atoms"][:k],product_graph["atoms"][:k]) or not np.array_equal(seed_graph["bonds"][:k,:k],product_graph["bonds"][:k,:k]):
            raise ValueError("mapped core atom/bond attributes differ")
        if seed_graph["stereo"]!=product_graph["stereo"] or seed_graph["stereo_bonds"]!=product_graph["stereo_bonds"]:
            raise ValueError("mapped core stereochemistry differs")
    return seed_graph,product_graph,seed_order

def decode(atoms,bonds,seed_graph,*,assign_core_stereo=False):
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog("rdApp.*")
    atoms=np.asarray(atoms);bonds=np.asarray(bonds);n=len(atoms)
    result={"smiles":None,"raw_valid":False,"repaired_valid":False,"scaffold_preserved":False,"reason":None,
        "repair_applied":False,"unspecified_stereocenters":None}
    try:
        if (atoms==0).any():raise ValueError("absent atom inside sampled atom count")
        rw=Chem.RWMol()
        for state in atoms:
            symbol,charge,h=ATOM_STATES[int(state)];atom=Chem.Atom(symbol);atom.SetFormalCharge(charge);atom.SetNumExplicitHs(h);rw.AddAtom(atom)
        types=(None,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC)
        for a in range(n):
            for b in range(a+1,n):
                if bonds[a,b]:rw.AddBond(a,b,types[int(bonds[a,b])])
        molecule=rw.GetMol()
        for i,stereo in seed_graph["stereo"].items():molecule.GetAtomWithIdx(int(i)).SetChiralTag(Chem.ChiralType(stereo["tag"]))
        for stereo in seed_graph["stereo_bonds"]:
            bond=molecule.GetBondBetweenAtoms(stereo["a"],stereo["b"])
            bond.SetStereoAtoms(*stereo["atoms"]);bond.SetStereo(Chem.BondStereo(stereo["stereo"]))
        Chem.SanitizeMol(molecule)
        if len(Chem.GetMolFrags(molecule))!=1:raise ValueError("disconnected sample")
        Chem.AssignStereochemistry(molecule,cleanIt=True,force=True)
        if assign_core_stereo:
            # Rebuilding bonds changes neighbour insertion order. Assign the
            # supplied absolute core configuration instead of copying a tag
            # whose clockwise meaning depends on that insertion order.
            for i,stereo in seed_graph['stereo'].items():
                atom=molecule.GetAtomWithIdx(int(i))
                if stereo['cip'] and atom.HasProp('_CIPCode') and atom.GetProp('_CIPCode')!=stereo['cip']:
                    atom.InvertChirality()
            Chem.AssignStereochemistry(molecule,cleanIt=True,force=True)
        for i,stereo in seed_graph["stereo"].items():
            atom=molecule.GetAtomWithIdx(int(i))
            if stereo["cip"] and (not atom.HasProp("_CIPCode") or atom.GetProp("_CIPCode")!=stereo["cip"]):
                raise ValueError("scaffold stereocenter not retained")
        k=seed_graph["core_count"]
        preserved=np.array_equal(atoms[:k],seed_graph["atoms"][:k]) and np.array_equal(bonds[:k,:k],seed_graph["bonds"][:k,:k])
        if not preserved:raise ValueError("mapped scaffold altered")
        result.update(smiles=Chem.MolToSmiles(molecule,isomericSmiles=True),raw_valid=True,repaired_valid=True,scaffold_preserved=True,
            core_stereo_assignment_policy='saved absolute CIP during construction' if assign_core_stereo else 'legacy relative tags',
            unspecified_stereocenters=sum(flag=="?" for _,flag in Chem.FindMolChiralCenters(molecule,includeUnassigned=True)))
    except (ValueError,RuntimeError,IndexError) as exc:result["reason"]=str(exc)
    return result

def condition_tokens(context,seed_order,endpoint,delta=None,arm="structured",rng=None):
    """Uniform/shuffled controls preserve shape and all trainable capacity."""
    if arm not in ("structured","global","uniform","shuffled","seed_only","target_shuffled"):raise ValueError("unknown conditioning arm")
    width=context["target_mean"].numel();rng=rng or np.random.default_rng(20261001)
    seed=context["seed_tokens"].clone()
    target=context["target_mean"].view(1,width).clone()
    global_tokens=context["global_fusion"].reshape(-1,width).clone()
    structured=context["seed_atom_context"][seed_order].clone()
    if arm in ("global","seed_only"):structured.zero_()
    if arm=="uniform":structured[:]=context["target_mean"].view(1,width)
    if arm=="shuffled":structured=structured[torch.as_tensor(rng.permutation(len(structured)))]
    if arm=="seed_only":target.zero_();global_tokens.zero_()
    pieces=[target,seed,global_tokens,structured];tokens=torch.cat(pieces)
    from bindra.heads.affinity import ENDPOINT_INDEX
    endpoint_code=torch.zeros(len(tokens),3);endpoint_code[:,ENDPOINT_INDEX[endpoint]]=1
    delta_code=torch.zeros(len(tokens),2)
    if delta is not None:delta_code[:,0]=float(np.clip(delta,-4,4))/4;delta_code[:,1]=1
    types=torch.cat([torch.full((len(piece),),i,dtype=torch.long) for i,piece in enumerate(pieces)])
    return torch.cat((tokens,endpoint_code,delta_code,torch.nn.functional.one_hot(types,4)),1)

class AnalogModel(nn.Module):
    def __init__(self,config,condition_dim):
        super().__init__()
        from bindra.generation.digress.denoiser import GraphDenoiser,DenoiserConfig
        self.denoiser=GraphDenoiser(DenoiserConfig(n_atom_types=len(ATOM_STATES),n_bond_types=5,
            condition_dim=condition_dim,model_dim=config.model_dim,n_layers=config.n_layers,n_heads=config.n_heads,dropout=.1))
        self.size=nn.Sequential(nn.Linear(condition_dim,config.model_dim),nn.GELU(),nn.Linear(config.model_dim,config.max_atoms+1))

def sequences(processed="data/processed/202610"):
    frame=pd.read_parquet(Path(processed)/"sequences_raw.parquet",columns=["sequence_sha256","sequence"])
    return dict(zip(frame.sequence_sha256,frame.sequence))

def audit_pair_partitions(pairs):
    required={"seed_identity","product_identity","scaffold_key","partition","pair_id","seed_smiles","product_smiles","sequence_sha256","endpoint","delta"}
    if not required.issubset(pairs):raise ValueError(f"pair table missing {sorted(required-set(pairs))}")
    if pairs.pair_id.duplicated().any():raise ValueError("duplicate pair IDs")
    if (pairs.seed_identity==pairs.product_identity).any():raise ValueError("self analog pairs are not measured chemical edits")
    for a,b in (("train","val"),("train","test"),("val","test")):
        left=pairs[pairs.partition==a];right=pairs[pairs.partition==b]
        ligands_a=set(left.seed_identity)|set(left.product_identity)
        ligands_b=set(right.seed_identity)|set(right.product_identity)
        if ligands_a&ligands_b or set(left.scaffold_key)&set(right.scaffold_key):
            raise ValueError(f"analog chemical identity or series leakage between {a} and {b}")

class AnalogDataset:
    def __init__(self,pairs,session,cache_directory,max_atoms=64):
        self.pairs=pairs.reset_index(drop=True);self.session=session;self.root=Path(cache_directory);self.max_atoms=max_atoms
        self.root.mkdir(parents=True,exist_ok=True);self.sequences=sequences();self.graph_cache={};self.attrition={}
        self.context_memory=OrderedDict();self.context_bytes=0;self.context_memory_cap=512*1024**2
        self.valid=[]
        for i,row in enumerate(self.pairs.itertuples()):
            try:
                self.graph_cache[row.pair_id]=aligned_graphs(row.seed_smiles,row.product_smiles,max_atoms)
                self.valid.append(i)
            except (ValueError,RuntimeError) as exc:self.attrition[str(exc)]=self.attrition.get(str(exc),0)+1
        self.pairs=self.pairs.iloc[self.valid].reset_index(drop=True)
        if not len(self.pairs):raise ValueError("no encodable analog pairs")
        self.training_targets=sorted(set(self.pairs[self.pairs.partition=="train"].sequence_sha256))
        self.delta_support=delta_support(self.pairs,self.sequences)

    def context(self,row,*,target_sequence=None):
        sequence=target_sequence or self.sequences[row.sequence_sha256]
        key=hashlib.sha256(f"{CONDITION_SCHEMA}|{self.session.checksum}|{sequence}|{row.seed_smiles}|{row.endpoint}".encode()).hexdigest()
        path=self.root/f"{key}.pt"
        if key in self.context_memory:
            self.context_memory.move_to_end(key);return self.context_memory[key][0]
        if path.exists():context=torch.load(path,map_location="cpu",weights_only=False)
        else:
            context=self.session.conditioning(sequence,row.seed_smiles,row.endpoint)
            temporary=path.with_suffix('.pt.tmp');torch.save(context,temporary);temporary.replace(path)
        size=sum(value.numel()*value.element_size() for value in context.values() if isinstance(value,torch.Tensor))
        while self.context_memory and self.context_bytes+size>self.context_memory_cap:
            _,(_,removed)=self.context_memory.popitem(last=False);self.context_bytes-=removed
        if size<=self.context_memory_cap:self.context_memory[key]=(context,size);self.context_bytes+=size
        return context

    def collate(self,indices,config,device,*,training):
        from bindra.generation.digress.sampler import ScaffoldConstraint
        rng=np.random.default_rng(config.seed+sum(int(x) for x in indices))
        chunks=[self.pairs.iloc[int(i)] for i in indices]
        atom=[];bond=[];keep=[];counts=[];conditions=[]
        for row in chunks:
            seed,product,order=self.graph_cache[row.pair_id]
            target_sequence=None
            if config.arm=="target_shuffled":
                available=sorted(set(self.training_targets)-{row.sequence_sha256})
                if not available:raise ValueError("target-shuffled control requires at least two distinct targets")
                target_sequence=self.sequences[available[int(rng.integers(len(available)))]]
            context=self.context(row,target_sequence=target_sequence)
            requested=None if training and rng.random()<config.delta_drop_probability else row.delta
            if not supported_delta({"delta_support":self.delta_support},self.sequences[row.sequence_sha256],row.endpoint,requested):requested=None
            condition=condition_tokens(context,order,row.endpoint,requested,config.arm,rng)
            # Separate clean seed/core constraints from the noised product.
            atom.append(product["atoms"]);bond.append(product["bonds"]);counts.append(product["count"])
            k=seed["core_count"];keep.append(np.arange(config.max_atoms)<k);conditions.append(condition)
        atoms=torch.from_numpy(np.stack(atom)).long().to(device);bonds=torch.from_numpy(np.stack(bond)).long().to(device)
        atoms=torch.nn.functional.one_hot(atoms,len(ATOM_STATES)).float();bonds=torch.nn.functional.one_hot(bonds,5).float()
        keep=torch.from_numpy(np.stack(keep)).to(device)
        count=torch.tensor(counts,device=device)
        mask=torch.arange(config.max_atoms,device=device)[None,:]<count[:,None]
        length=max(len(x) for x in conditions);dimension=conditions[0].shape[1]
        cond=torch.zeros(len(indices),length,dimension,device=device);cmask=torch.zeros(len(indices),length,dtype=torch.bool,device=device)
        for i,c in enumerate(conditions):cond[i,:len(c)]=c.to(device);cmask[i,:len(c)]=True
        return atoms,bonds,keep,count,mask,cond,cmask

def train(pairs_path,affinity_checkpoint,*,out,config=None,device=None,condition_cache=None):
    from bindra.platform import BindraSession
    from bindra.generation.digress.noise import DiscreteGraphNoise,CategoricalMarginals
    from bindra.training.generation import _masked_cross_entropy
    from bindra.runtime.device import select_device,DeviceRequirement
    config=config or AnalogConfig();device=torch.device(device) if device else select_device(DeviceRequirement(min_memory_gib=12))
    if device.type=="cuda" and torch.cuda.get_device_properties(device).total_memory<12*1024**3:
        raise ValueError("generator training requires the >=12 GiB GPU")
    torch.manual_seed(config.seed);np.random.seed(config.seed);torch.set_num_threads(4)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_parquet(pairs_path)
    audit_pair_partitions(pairs)
    session=BindraSession(affinity_checkpoint,device=device)
    if session.payload.get("provenance",{}).get("split_regime")!="cold_drug":
        raise ValueError("primary generator requires a clean cold_drug companion, not the exposed reference checkpoint")
    manifest_path=Path(pairs_path).parent/"cohort_manifest.json"
    if not manifest_path.exists():raise ValueError("missing cohort manifest; prepare identity-aggregated manuscript cohorts first")
    manifest=json.loads(manifest_path.read_text())
    if manifest.get("pair_table_sha256")!=sha256(pairs_path):raise ValueError("pair table checksum does not match its cohort manifest")
    for key in ("split_id","split_manifest_sha256","observations_combined_sha256"):
        if manifest[key]!=session.payload["provenance"].get(key):raise ValueError(f"conditioning-model cohort mismatch: {key}")
    dataset=AnalogDataset(pairs[pairs.partition.isin(["train","val"])],session,condition_cache or out.parent/"condition_cache",config.max_atoms)
    train_ids=np.flatnonzero(dataset.pairs.partition.to_numpy()=="train");val_ids=np.flatnonzero(dataset.pairs.partition.to_numpy()=="val")
    if not len(train_ids) or not len(val_ids):raise ValueError("generator requires series-disjoint train and validation pairs")
    atom_counts=np.ones(len(ATOM_STATES))*1e-6;bond_counts=np.ones(5)*1e-6
    for i in train_ids:
        row=dataset.pairs.iloc[i];_,product,_=dataset.graph_cache[row.pair_id];n=product["count"]
        atom_counts+=np.bincount(product["atoms"][:n],minlength=len(ATOM_STATES))
        bond_counts+=np.bincount(product["bonds"][:n,:n][np.triu_indices(n,1)],minlength=5)
    noise=DiscreteGraphNoise(CategoricalMarginals(torch.tensor(atom_counts/atom_counts.sum(),dtype=torch.float32),
        torch.tensor(bond_counts/bond_counts.sum(),dtype=torch.float32)),timesteps=config.timesteps)
    first=dataset.collate([int(train_ids[0])],config,device,training=True)
    model=AnalogModel(config,first[5].shape[-1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()};history=[];best=float("inf");bad=0;start=0
    identity={"pairs_sha256":sha256(pairs_path),"affinity_sha256":session.checksum,"config":asdict(config)}
    support=delta_support(dataset.pairs,dataset.sequences)
    if (out/"last.pt").exists():
        saved=torch.load(out/"last.pt",map_location=device,weights_only=False)
        if saved["identity"]!=identity:raise ValueError("generator resume provenance mismatch")
        model.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"]);ema=saved["ema"]
        history=saved["history"];best=saved["best_val_loss"];bad=saved["bad_epochs"];start=saved["epoch"]+1
        torch.set_rng_state(saved["rng"].cpu())
        if device.type=="cuda":torch.cuda.set_rng_state(saved["cuda_rng"].cpu(),device)
    def checkpoint(epoch,path):
        payload={"kind":"bindra-analog-generator-v2","model":model.state_dict(),"optimizer":optimizer.state_dict(),"ema":ema,
            "config":asdict(config),"condition_dim":first[5].shape[-1],"identity":identity,"history":history,"epoch":epoch,
            "best_val_loss":best,"bad_epochs":bad,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
            "marginals":{"atom":noise.marginals.atom,"bond":noise.marginals.bond},"affinity_checkpoint":session.checkpoint,
            "train_pair_ids":dataset.pairs.iloc[train_ids].pair_id.tolist(),"validation_pair_ids":dataset.pairs.iloc[val_ids].pair_id.tolist(),
            "graph_schema":GRAPH_SCHEMA,"atom_states":ATOM_STATES,"condition_schema":CONDITION_SCHEMA,"delta_support":support,
            "training_target_sequences":[dataset.sequences[digest] for digest in dataset.training_targets],
            "stereochemistry_policy":"known mapped core stereo retained; specified editable-region stereo excluded and logged; new unspecified stereo flagged"}
        temp=Path(str(path)+".tmp");torch.save(payload,temp);temp.replace(path)
    def batch_loss(chunk,training):
        atoms,bonds,keep,sizes,mask,cond,cmask=dataset.collate(chunk,config,device,training=training)
        t=torch.randint(1,config.timesteps+1,(len(chunk),),device=device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            noisy_atoms,noisy_bonds=noise.q_sample(atoms,bonds,t,keep=keep)
            alogits,blogits=model.denoiser(noisy_atoms,noisy_bonds,t,cond,mask,cmask)
            atom_loss,_=_masked_cross_entropy(alogits,atoms,mask&~keep)
            pair=(mask[:,:,None]&mask[:,None,:])&~(keep[:,:,None]&keep[:,None,:])
            pair=pair&torch.triu(torch.ones_like(pair,dtype=torch.bool),diagonal=1)
            bond_loss,_=_masked_cross_entropy(blogits,bonds,pair)
            pooled=(cond*cmask[:,:,None]).sum(1)/cmask.sum(1,keepdim=True)
            size_loss=torch.nn.functional.cross_entropy(model.size(pooled).float(),sizes)
            loss=atom_loss+config.bond_weight*bond_loss+config.size_weight*size_loss
        if not torch.isfinite(loss):raise RuntimeError('nonfinite generator loss')
        return loss
    if not (out/'memory_profile.json').exists():
        largest=sorted(train_ids,key=lambda i:dataset.graph_cache[dataset.pairs.iloc[i].pair_id][0]['count'],reverse=True)[:config.batch_size]
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        # Profile a full large-seed batch without changing weights, optimizer or RNG.
        with torch.random.fork_rng(devices=[device] if device.type=='cuda' else []):
            model.train();batch_loss(largest,True).backward();optimizer.zero_grad(set_to_none=True)
        if device.type=='cuda':torch.cuda.synchronize(device)
        write_json(out/'memory_profile.json',{'n_pairs':len(largest),'max_atoms':config.max_atoms,
            'selection':'largest encodable training seeds','seconds':time.perf_counter()-started,
            'peak_allocated_GiB':torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0,
            'optimizer_steps':0,'training_rng_preserved':True})
    def epoch_pass(ids,training,epoch):
        model.train(training);order=ids.copy()
        if training:np.random.default_rng(config.seed+epoch).shuffle(order)
        total=count=0;started=time.perf_counter()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        for offset in range(0,len(order),config.batch_size):
            chunk=order[offset:offset+config.batch_size]
            with torch.set_grad_enabled(training):loss=batch_loss(chunk,training)
            if training:
                optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                with torch.no_grad():
                    for k,v in model.state_dict().items():ema[k].lerp_(v,1-config.ema_decay)
            total+=float(loss.detach())*len(chunk);count+=len(chunk)
        seconds=time.perf_counter()-started
        return {"loss":total/count,"pairs":count,"seconds":seconds,"pairs_per_second":count/seconds,
            "peak_allocated_GiB":torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0}
    for epoch in range(start,config.epochs):
        training=epoch_pass(train_ids,True,epoch)
        current={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema)
        with torch.random.fork_rng(devices=[device] if device.type=="cuda" else []):
            torch.manual_seed(config.seed)
            validation=epoch_pass(val_ids,False,epoch)
        model.load_state_dict(current)
        history.append({"epoch":epoch,"train":training,"validation":validation})
        if validation["loss"]<best:best=validation["loss"];bad=0;checkpoint(epoch,out/"best.pt")
        else:bad+=1
        checkpoint(epoch,out/"last.pt")
        write_json(out/"history.json",{"config":asdict(config),"history":history,"attrition":dataset.attrition,"identity":identity,
            "independent_training":True,"conditioning_model_frozen":True,"primary_outcome":"supporting generation study; DTA remains primary"})
        print(f"Generator {config.arm} seed {config.seed} epoch {epoch}: train {training['loss']:.4f} val {validation['loss']:.4f}",flush=True)
        if bad>=config.patience:break
    return out/"best.pt"

def generate(session,generator_checkpoint,sequence,seed_smiles,endpoint="Ki",*,n=100,delta=None,random_seed=20261001,out=None):
    from bindra.generation.digress.noise import DiscreteGraphNoise,CategoricalMarginals
    from bindra.generation.digress.sampler import ScaffoldConstraint,sample,verify_scaffold
    if n<1:raise ValueError("sample count must be positive")
    if delta is not None and (not np.isfinite(delta) or abs(delta)>4):raise ValueError("requested delta must be finite and within the [-4,4] p-unit encoding range")
    payload=torch.load(generator_checkpoint,map_location="cpu",weights_only=False)
    if payload.get("kind")!="bindra-analog-generator-v2":raise ValueError("unified workflow requires v2 generator")
    if payload.get("graph_schema")!=GRAPH_SCHEMA or tuple(payload.get("atom_states",()))!=ATOM_STATES:
        raise ValueError("generator atom category schema mismatch")
    if payload["identity"]["affinity_sha256"]!=session.checksum:raise ValueError("generator/affinity bundle mismatch")
    if not supported_delta(payload,sequence,endpoint,delta):raise ValueError("requested delta lacks measured training support for this construct/endpoint")
    config=AnalogConfig(**payload["config"]);device=session.device
    model=AnalogModel(config,payload["condition_dim"]).to(device).eval();model.load_state_dict(payload["ema"])
    noise=DiscreteGraphNoise(CategoricalMarginals(**payload["marginals"]),timesteps=config.timesteps)
    seed,_,order=aligned_graphs(seed_smiles,max_atoms=config.max_atoms)
    conditioning_sequence=sequence
    if config.arm=="target_shuffled":
        alternatives=sorted(set(payload["training_target_sequences"])-{sequence})
        if not alternatives:raise ValueError("target-shuffled sampling requires a distinct training target")
        conditioning_sequence=alternatives[int(np.random.default_rng(random_seed).integers(len(alternatives)))]
    context=session.conditioning(conditioning_sequence,seed_smiles,endpoint)
    cond=condition_tokens(context,order,endpoint,delta,config.arm).to(device)
    rng=torch.Generator(device=device).manual_seed(random_seed)
    size_logits=model.size(cond.mean(0)).float()
    size_logits[:seed["core_count"]]=float("-inf");size_logits[0]=float("-inf")
    sizes=torch.multinomial(size_logits.softmax(0),n,replacement=True,generator=rng)
    rows=[]
    for offset in range(0,n,config.batch_size):
        count=min(config.batch_size,n-offset);chosen=sizes[offset:offset+count]
        mask=torch.arange(config.max_atoms,device=device)[None,:]<chosen[:,None]
        keep=(torch.arange(config.max_atoms,device=device)<seed["core_count"])[None,:].expand(count,-1)
        seed_atoms=torch.nn.functional.one_hot(torch.from_numpy(seed["atoms"]).long(),len(ATOM_STATES)).float().to(device)[None].expand(count,-1,-1)
        seed_bonds=torch.nn.functional.one_hot(torch.from_numpy(seed["bonds"]).long(),5).float().to(device)[None].expand(count,-1,-1,-1)
        constraint=ScaffoldConstraint(keep,seed_atoms,seed_bonds)
        atoms,bonds=sample(model.denoiser,noise,conditions=cond[None].expand(count,-1,-1),atom_mask=mask,constraint=constraint,generator=rng)
        for i in range(count):
            size=int(chosen[i]);result=decode(atoms[i,:size].argmax(-1).cpu().numpy(),bonds[i,:size,:size].argmax(-1).cpu().numpy(),seed)
            result.update(sample_id=offset+i,sampled_atom_count=size,random_seed=random_seed,requested_delta=delta)
            rows.append(result)
    frame=pd.DataFrame(rows)
    from rdkit import Chem
    seed_identity=Chem.MolToSmiles(Chem.MolFromSmiles(seed_smiles),isomericSmiles=True)
    frame["seed_copy"]=frame.smiles==seed_identity
    frame["duplicate"]=frame.smiles.notna()&frame.smiles.duplicated()
    frame["predicted_pX"]=np.nan;frame["predicted_delta"]=np.nan
    seed_score=session.predict(sequence,seed_smiles,endpoint)[endpoint]
    for i,row in frame[frame.raw_valid&~frame.seed_copy&~frame.duplicate].iterrows():
        score=session.predict(sequence,row.smiles,endpoint)[endpoint]
        frame.loc[i,"predicted_pX"]=score;frame.loc[i,"predicted_delta"]=score-seed_score
    if out:
        out=Path(out);out.mkdir(parents=True,exist_ok=True);frame.to_parquet(out/"samples.parquet",index=False)
        frame.to_csv(out/"samples.csv",index=False)
        write_json(out/"manifest.json",{"affinity_checkpoint_sha256":session.checksum,"generator_sha256":sha256(generator_checkpoint),
            "sequence":sequence,"seed_smiles":seed_smiles,"endpoint":endpoint,"n_requested":n,"random_seed":random_seed,
            "conditioning_sequence":conditioning_sequence,"requested_delta":delta,"measured_delta_support_required":True,
            "raw_validity":float(frame.raw_valid.mean()),"repaired_validity":float(frame.repaired_valid.mean()),
            "prediction_is_selection_hypothesis":True,"repair_policy":"none; invalid samples retained with rejection reasons"})
        with Chem.SDWriter(str(out/"candidates.sdf")) as writer:
            for row in frame[frame.raw_valid&~frame.seed_copy&~frame.duplicate].itertuples():
                mol=Chem.MolFromSmiles(row.smiles);mol.SetProp("sample_id",str(row.sample_id));writer.write(mol)
    return frame
