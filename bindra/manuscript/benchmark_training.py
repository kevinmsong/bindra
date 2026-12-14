"""Validation-only, resumable benchmark training with cached entity inputs.

Official PyTorch GraphDTA/MGraphDTA modules are loaded from pinned, hashed
source downloads. DeepDTA is an explicitly labelled PyTorch architecture port.
No model selection routine accepts test labels.
"""
from __future__ import annotations
import ast
import importlib.util
import json
import math
import time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from bindra.manuscript.artifacts import write_json,sha256,timestamp,replace_with_retry
from bindra.manuscript.protocol import load_benchmark,TUNING,SEEDS,regression_metrics,benchmark_datasets,baseline_benchmark_seeds,benchmark_configurations,study_amendments

def module_at(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def alphabets():
    path=Path("data/external/baseline_sources/DeepDTA/source/datahelper.py")
    result={}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ("CHARPROTSET","CHARISOSMISET"):
                    result[target.id]=ast.literal_eval(node.value)
    return result["CHARPROTSET"],result["CHARISOSMISET"]

def encode(text,alphabet,length):
    values=torch.zeros(length,dtype=torch.long)
    for i,c in enumerate(text[:length]):
        if c not in alphabet:raise ValueError(f"unsupported character {c!r}")
        values[i]=alphabet[c]
    return values

class DeepDTAPort(nn.Module):
    """Official CNN-CNN layout, Glorot initialization, fixed 4/8 windows."""
    def __init__(self,dropout=.1):
        super().__init__()
        def stream(size,window):
            return nn.Sequential(nn.Embedding(size,128),Transpose(),nn.Conv1d(128,32,window),nn.ReLU(),
                nn.Conv1d(32,64,window),nn.ReLU(),nn.Conv1d(64,96,window),nn.ReLU(),nn.AdaptiveMaxPool1d(1),nn.Flatten())
        self.drug=stream(65,4);self.protein=stream(26,8)
        self.head=nn.Sequential(nn.Linear(192,1024),nn.ReLU(),nn.Dropout(dropout),nn.Linear(1024,1024),nn.ReLU(),
            nn.Dropout(dropout),nn.Linear(1024,512),nn.ReLU(),nn.Linear(512,1))
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
            if isinstance(m,nn.Embedding):nn.init.uniform_(m.weight,-.05,.05)
        nn.init.normal_(self.head[-1].weight,0,.05)
    def forward(self,batch):return self.head(torch.cat((self.drug(batch[0]),self.protein(batch[1])),1)).flatten()

class Transpose(nn.Module):
    def forward(self,x):return x.transpose(1,2)

BINDRA_PROFILES = {
    'compact160': {'model_dim':160, 'feedforward_multiplier':2, 'film_bottleneck':128, 'score_hidden':160},
    'wider192': {'model_dim':192, 'feedforward_multiplier':3, 'film_bottleneck':192, 'score_hidden':256},
    'deeper192': {'model_dim':192, 'feedforward_multiplier':3, 'film_bottleneck':192, 'score_hidden':256, 'cross_attention_layers':3},
    'wider256': {'model_dim':256, 'feedforward_multiplier':3, 'film_bottleneck':256, 'score_hidden':384},
    'deeper256': {'model_dim':256, 'feedforward_multiplier':3, 'film_bottleneck':256, 'score_hidden':384, 'cross_attention_layers':3},
    'pool4_192': {'model_dim':192, 'feedforward_multiplier':3, 'film_bottleneck':192, 'score_hidden':256, 'pool_heads':4},
    'ffn4_192': {'model_dim':192, 'feedforward_multiplier':4, 'film_bottleneck':192, 'score_hidden':256},
}


def benchmark_architecture(out, explicit=None):
    """Read the prespecified shape at launch; never derive it from test results."""
    path=Path(out)/'benchmark_architecture.json'
    planned=json.loads(path.read_text())['profile'] if path.exists() else 'compact160'
    profile=explicit or planned
    if profile not in BINDRA_PROFILES:raise ValueError(f'unknown BINDRA architecture profile: {profile}')
    if explicit and path.exists() and explicit!=planned:raise ValueError('architecture conflicts with the prespecified run manifest')
    return profile


class BenchmarkBindra(nn.Module):
    """Dedicated single-score benchmark head: KIBA never enters pX heads."""
    def __init__(self,*,global_only=False,dropout=.1,protein_last_initial=None,architecture='compact160'):
        from bindra.model import BindraModel,BindraConfig
        from bindra.encoders.ligand_kpgt import KPGTConfig
        from bindra.heads.affinity import AffinityHeadConfig
        super().__init__()
        if architecture not in BINDRA_PROFILES:raise ValueError(f'unknown BINDRA architecture profile: {architecture}')
        self.architecture=architecture;shape=BINDRA_PROFILES[architecture]
        self.backbone=BindraModel(BindraConfig(protein_dim=1152,model_dim=shape['model_dim'],ligand=KPGTConfig.mini(),
            cross_attention_heads=8,cross_attention_layers=shape.get('cross_attention_layers',2),feedforward_multiplier=shape['feedforward_multiplier'],pool_heads=shape.get('pool_heads',2),
            film_bottleneck=shape['film_bottleneck'],dropout=dropout,assay_conditioning=False,
            head=AffinityHeadConfig(hidden_dim=shape['score_hidden'],share_trunk=True)))
        self.global_only=global_only
        if protein_last_initial:
            from bindra.encoders.protein_last import ESMCLastBlock
            self.protein_last=ESMCLastBlock(protein_last_initial)
        else:self.protein_last=None
        # Affinity endpoint heads are unused, so they cannot receive accidental KIBA labels.
        self.backbone.heads.requires_grad_(False)
        width=4*shape['model_dim'] if global_only else self.backbone.config.pair_dim
        self.score=nn.Sequential(nn.Linear(width,shape['score_hidden']),nn.GELU(),nn.Dropout(dropout),nn.Linear(shape['score_hidden'],1))
        if global_only:
            self.backbone.fusion.requires_grad_(False)
            if self.backbone.film is not None:self.backbone.film.requires_grad_(False)
            if self.backbone.protein_pool is not None:self.backbone.protein_pool.requires_grad_(False)
            if self.backbone.ligand_pool is not None:self.backbone.ligand_pool.requires_grad_(False)
    def forward(self,batch):
        protein,mask,ligands=batch
        if self.protein_last is not None:protein,mask=self.protein_last(protein)
        if not self.global_only:
            representation=self.backbone(protein,mask,ligands).pair_representation
        else:
            from bindra.fusion.adapters import masked_mean
            ligand=self.backbone.ligand_encoder.encode_for_fusion(ligands)
            adapted=self.backbone.adapters(protein,ligand.tokens,ligand.graph_states)
            representation=torch.cat((masked_mean(adapted['protein'],mask),adapted['ligand_graph']),1)
        return self.score(representation).flatten()

class EntityInputs:
    def __init__(self,benchmark,model_name,root="data/cache/manuscript"):
        from rdkit import Chem,RDLogger
        RDLogger.DisableLog("rdApp.*")
        self.benchmark=benchmark;self.model_name=model_name;self.root=Path(root)/benchmark.name/model_name
        self.root.mkdir(parents=True,exist_ok=True)
        self.drugs=benchmark.frame.drop_duplicates("drug_index").set_index("drug_index")["smiles"].to_dict()
        self.proteins=benchmark.frame.drop_duplicates("target_index").set_index("target_index")["sequence"].to_dict()
        self.protein_tokens={};self.drug_tokens={}
        if model_name in ("deepdta_port","graphdta_gin","mgraphdta"):
            pchars,schars=alphabets()
            self.protein_tokens={i:encode(s,pchars,1200 if model_name=="mgraphdta" else 1000) for i,s in self.proteins.items()}
            if model_name=="deepdta_port":self.drug_tokens={i:encode(s,schars,100) for i,s in self.drugs.items()}
        self.graphs={};self.parts={};self.residues={}
        if model_name in ("graphdta_gin","mgraphdta"):
            from torch_geometric.data import Data
            path=self.root/"graphs.pt"
            if path.exists():self.graphs=torch.load(path,weights_only=False)
            else:
                if model_name=="mgraphdta":
                    module=module_at("data/external/baseline_sources/MGraphDTA/regression/preprocessing.py","mgraph_preprocessing")
                    preprocessing=object.__new__(module.GNNDataset)
                for i,s in self.drugs.items():
                    mol=Chem.MolFromSmiles(s)
                    if model_name=="mgraphdta":
                        x,edges,attr=preprocessing.mol2graph(mol)
                        span=x.max()-x.min()
                        if not span:raise ValueError("degenerate MGraphDTA graph normalization")
                        x=(x-x.min())/span
                    else:
                        from rdkit.Chem import rdchem
                        symbols=['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','As','Al','I','B','V','K','Tl','Yb','Sb','Sn','Ag','Pd','Co','Se','Ti','Zn','H','Li','Ge','Cu','Au','Ni','Cd','In','Mn','Zr','Cr','Pt','Hg','Pb','Unknown']
                        def onehot(value,choices):
                            value=value if value in choices else choices[-1];return [value==v for v in choices]
                        raw=[onehot(a.GetSymbol(),symbols)+onehot(a.GetDegree(),list(range(11)))+onehot(a.GetTotalNumHs(),list(range(11)))+
                             onehot(a.GetValence(rdchem.ValenceType.IMPLICIT),list(range(11)))+[a.GetIsAromatic()] for a in mol.GetAtoms()]
                        x=torch.tensor(raw,dtype=torch.float32);x=x/x.sum(1,keepdim=True)
                        links=[(a,b) for bond in mol.GetBonds() for a,b in [(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()),(bond.GetEndAtomIdx(),bond.GetBeginAtomIdx())]]
                        edges=torch.tensor(links,dtype=torch.long).reshape(-1,2).T.contiguous();attr=None
                    self.graphs[i]=Data(x=x,edge_index=edges,edge_attr=attr)
                torch.save(self.graphs,path)
        if model_name in ("bindra","bindra_global"):
            from bindra.features.cache import ProteinFeatureCache
            from bindra.encoders.ligand_featurizers import LigandBatchBuilder
            from bindra.encoders.ligand_kpgt import KPGTConfig
            from bindra.encoders.protein_esmc import ESMCProteinEncoder
            caches=[ProteinFeatureCache(p) for p in ("data/cache/proteins","data/cache/proteins_external","data/cache/proteins_manuscript") if (Path(p)/"index.json").exists()]
            fields=('weights_checksum','revision','feature_schema_version','output_dim','preprocessing_policy')
            contracts=[{key:cache.metadata.to_dict().get(key) for key in fields} for cache in caches]
            if contracts and any(contract!=contracts[0] for contract in contracts[1:]):raise ValueError('incompatible frozen protein cache contracts')
            self.protein_encoder_metadata=caches[0].metadata.to_dict() if caches else None
            missing=[]
            for i,sequence in self.proteins.items():
                for cache in caches:
                    key=cache.metadata.cache_key(sequence)
                    if key in cache:
                        self.residues[i]=cache.get(key).residue_features;break
                if i not in self.residues:missing.append((i,sequence))
            if missing:
                from bindra.runtime.device import select_device,DeviceRequirement
                encoder=ESMCProteinEncoder(device=select_device(DeviceRequirement(min_memory_gib=12)))
                for i,sequence in missing:
                    feature=encoder.encode(sequence)
                    with ProteinFeatureCache("data/cache/proteins_manuscript",metadata=feature.encoder_metadata,mode="w") as cache:
                        cache.put(feature.encoder_metadata.cache_key(sequence),feature)
                    self.residues[i]=feature.residue_features
                del encoder
            path=self.root.parent/"ligand_parts.pt"
            if path.exists():self.parts=torch.load(path,weights_only=False)
            else:
                builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
                from dataclasses import replace
                if Path("data/cache/knowledge/compact-keys.npy").exists():builder=replace(builder,knowledge_cache="data/cache/knowledge")
                for i,s in self.drugs.items():self.parts[i]=builder.featurize(s)
                torch.save(self.parts,path)
        write_json(self.root/"cache_manifest.json",{"source_files":benchmark.manifest["files"],"model":model_name,
            "protein_encoder_metadata":getattr(self,'protein_encoder_metadata',None),
            "scope":"deterministic input featurization; learned weights and transformations remain training-only",
            "sequence_truncation":None if model_name.startswith("bindra") else (1200 if model_name=="mgraphdta" else 1000)})

    def batches(self,indices,batch_size,*,seed=None):
        order=np.asarray(indices).copy()
        if seed is not None:np.random.default_rng(seed).shuffle(order)
        if self.model_name.startswith("bindra"):
            from bindra.data.batching import BatchingPolicy,length_bucketed_batches
            targets=self.benchmark.frame.target_index.to_numpy()[order]
            lengths=[len(self.residues[int(i)]) for i in targets]
            groups=length_bucketed_batches(lengths,BatchingPolicy(residue_budget=32768,max_pairs=batch_size),shuffle=False)
            return [order[g] for g in groups]
        return [order[i:i+batch_size] for i in range(0,len(order),batch_size)]

    def cache_on_device(self,device,cap_GiB=3):
        """Frozen ESM only: padded entity gather cache when it fits the cap."""
        if hasattr(self,'upstream_windows'):return  # Final representations move with the trainable block.
        if not self.residues or device.type!="cuda" or hasattr(self,"residue_pool"):return
        length=math.ceil(max(len(x) for x in self.residues.values())/128)*128
        count=max(self.residues)+1
        size=count*length*1152*2
        if size>cap_GiB*1024**3:return
        self.residue_pool=torch.zeros(count,length,1152,dtype=torch.bfloat16,device=device)
        self.residue_lengths=torch.zeros(count,dtype=torch.long,device=device)
        for i,x in self.residues.items():
            self.residue_pool[i,:len(x)].copy_(x.to(device));self.residue_lengths[i]=len(x)
        print(f"Frozen ESM GPU gather cache: {size/1024**3:.2f} GiB; learned ligand/fusion states remain live",flush=True)

    def prepare(self,indices,*,cache=False):
        """CPU-only collation, optionally reused for fixed validation batches."""
        from bindra.encoders.ligand_featurizers import LigandBatchBuilder
        from bindra.encoders.ligand_kpgt import KPGTConfig
        drugs=self.benchmark.frame.drug_index.to_numpy()[indices]
        targets=self.benchmark.frame.target_index.to_numpy()[indices]
        if not hasattr(self,"builder"):self.builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
        if not hasattr(self,"validation_graphs"):self.validation_graphs=OrderedDict();self.validation_graph_bytes=0
        key=tuple(int(i) for i in drugs)
        if cache and key in self.validation_graphs:
            ligands=self.validation_graphs[key][0];self.validation_graphs.move_to_end(key)
        else:
            ligands=self.builder.collate([self.parts[int(i)] for i in drugs])
            if cache:
                from bindra.manuscript.speed import tensor_bytes
                size=tensor_bytes(ligands)
                while self.validation_graphs and self.validation_graph_bytes+size>512*1024**2:
                    _,(_,old_size)=self.validation_graphs.popitem(last=False);self.validation_graph_bytes-=old_size
                if size<=512*1024**2:
                    self.validation_graphs[key]=(ligands,size);self.validation_graph_bytes+=size
        return targets,ligands

    def batch(self,indices,device,*,prepared=None,cache=False):
        drugs=self.benchmark.frame.drug_index.to_numpy()[indices];targets=self.benchmark.frame.target_index.to_numpy()[indices]
        if self.model_name=="deepdta_port":
            return (torch.stack([self.drug_tokens[int(i)] for i in drugs]).to(device),torch.stack([self.protein_tokens[int(i)] for i in targets]).to(device))
        if self.model_name in ("graphdta_gin","mgraphdta"):
            from torch_geometric.data import Batch
            data=[]
            for drug,target in zip(drugs,targets):
                graph=self.graphs[int(drug)].clone();graph.target=self.protein_tokens[int(target)].unsqueeze(0);data.append(graph)
            return Batch.from_data_list(data).to(device)
        targets,ligands=prepared if prepared is not None else self.prepare(indices,cache=cache)
        ligands=ligands.to(device,non_blocking=True,validate=False)
        if hasattr(self,'upstream_windows'):
            windows=self.upstream_windows.collate([self.proteins[int(i)] for i in targets]).to(device)
            return windows,None,ligands
        length=max(len(self.residues[int(i)]) for i in targets)
        length=math.ceil(length/128)*128
        if hasattr(self,"residue_pool"):
            ids=torch.tensor(targets.copy(),device=device)
            features=self.residue_pool[:,:length].index_select(0,ids).float()
            mask=torch.arange(length,device=device)[None,:]<self.residue_lengths[ids,None]
            return features,mask,ligands
        features=torch.zeros(len(targets),length,1152,dtype=torch.bfloat16,pin_memory=device.type=="cuda")
        mask=torch.zeros(len(targets),length,dtype=torch.bool,pin_memory=device.type=="cuda")
        for n,i in enumerate(targets):
            x=self.residues[int(i)];features[n,:len(x)]=x;mask[n,:len(x)]=True
        return features.to(device,dtype=torch.float32,non_blocking=True),mask.to(device,non_blocking=True),ligands

def build_model(name,dropout,*,protein_last_initial=None,architecture='compact160'):
    if name=="deepdta_port":return DeepDTAPort(dropout)
    if name=="graphdta_gin":
        module=module_at("data/external/baseline_sources/GraphDTA/models/ginconv.py","graphdta_official")
        return module.GINConvNet(dropout=dropout)
    if name=="mgraphdta":
        module=module_at("data/external/baseline_sources/MGraphDTA/regression/model.py","mgraphdta_official")
        model=module.MGraphDTA(block_num=3,vocab_protein_size=26)
        for m in model.modules():
            if isinstance(m,nn.Dropout):m.p=dropout
        return model
    if name in ("bindra","bindra_global"):return BenchmarkBindra(global_only=name=="bindra_global",dropout=dropout,protein_last_initial=protein_last_initial,architecture=architecture)
    raise ValueError(f"unsupported trainable model {name}")

def predict(model,inputs,indices,device,batch_size):
    model.eval();ids=[];predictions=[]
    with torch.inference_mode():
        for chunk in inputs.batches(indices,batch_size):
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                value=model(inputs.batch(chunk,device,cache=True) if isinstance(inputs,EntityInputs) else inputs.batch(chunk,device)).flatten()
            ids.extend(chunk);predictions.extend(value.float().cpu().tolist())
    order=np.argsort(ids)
    return np.asarray(ids)[order],np.asarray(predictions)[order]

class CachedMoleculeLoader:
    """Use every molecule, merging a trailing singleton into its preceding batch."""
    def __init__(self,inputs,ids,shuffle):
        self.inputs=inputs;self.ids=np.asarray(ids);self.smiles=list(ids);self.shuffle=shuffle
        self.epoch=0;self.dropped=[];self.batch_size=64
    def __len__(self):
        count=math.ceil(len(self.ids)/64)
        return count-1 if count>1 and len(self.ids)%64==1 else count
    def set_epoch(self,epoch):self.epoch=epoch
    def __iter__(self):
        from bindra.encoders.ligand_featurizers import LigandBatchBuilder
        from bindra.encoders.ligand_kpgt import KPGTConfig
        ids=self.ids.copy()
        if self.shuffle:np.random.default_rng(SEEDS[0]+self.epoch).shuffle(ids)
        chunks=[ids[start:start+64] for start in range(0,len(ids),64)]
        if len(chunks)>1 and len(chunks[-1])==1:
            last=chunks.pop();chunks[-1]=np.concatenate((chunks[-1],last))
        builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
        for chunk in chunks:
            if len(chunk)<2:raise ValueError("pretraining requires at least two molecules")
            yield builder.collate([self.inputs.parts[int(i)] for i in chunk])

def full_pretraining_refit(inputs,training_drugs,selection_checkpoint,out,device):
    """Refit on the entire eligible pool at validation-selected duration."""
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig
    from bindra.training.pretrain import PretrainRunner,PretrainConfig
    selected=torch.load(selection_checkpoint,map_location="cpu",weights_only=False)
    duration=int(selected["epoch"])
    directory=Path(out)/"refit-all-eligible";destination=directory/"last.pt"
    scope={"eligible_molecules":len(training_drugs),"drug_indices":training_drugs,"selected_epochs":duration,
        "selection_checkpoint_sha256":sha256(selection_checkpoint),"selection":"training-pool-only unsupervised validation",
        "return_checkpoint":"last epoch; fixed duration; no training-loss checkpoint selection"}
    if (directory/"complete.json").exists():
        if json.loads((directory/"scope.json").read_text())!=scope:raise ValueError("full pretraining refit scope mismatch")
        return destination
    write_json(directory/"scope.json",scope);torch.manual_seed(SEEDS[0]);np.random.seed(SEEDS[0])
    runner=PretrainRunner(KPGTLigandArmModule(KPGTConfig.mini()),PretrainConfig(epochs=duration,batch_size=64,patience=0),
        device=device,run_directory=directory,provenance=scope)
    if destination.exists():runner.load_checkpoint(destination)
    runner.fit(CachedMoleculeLoader(inputs,training_drugs,True),None)
    write_json(directory/"complete.json",{"finished_at":timestamp(),"epochs":duration,"molecules":len(training_drugs)})
    return destination

def pretraining_drug_ids(benchmark,train_ids):
    # Keep published affinity rows intact; duplicate SMILES need only one unsupervised example.
    frame=benchmark.frame.iloc[train_ids].sort_values("drug_index").drop_duplicates("smiles")
    return sorted(frame.drug_index.astype(int).tolist())

def fold_pretraining(benchmark,inputs,train_ids,out,device,*,refit_all=False):
    """Select duration within the fold, refit on all eligible molecules, reuse across trials."""
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.training.pretrain import PretrainRunner,PretrainConfig
    out=Path(out);destination=out/"best.pt"
    training_drugs=pretraining_drug_ids(benchmark,train_ids)
    provenance={"dataset":benchmark.name,"scope":"supervised-training-fold molecules only",
        "drug_indices":training_drugs,"source_files":benchmark.manifest["files"],"initialization_seed":SEEDS[0]}
    if destination.exists() and (out/"complete.json").exists():
        if json.loads((out/"scope.json").read_text())!=provenance:raise ValueError("pretraining scope mismatch")
        return full_pretraining_refit(inputs,training_drugs,destination,out,device) if refit_all or out.name=="full-training" else destination
    out.mkdir(parents=True,exist_ok=True);write_json(out/"scope.json",provenance)
    rng=np.random.default_rng(SEEDS[0]);order=rng.permutation(training_drugs)
    nval=max(2,math.ceil(.05*len(order)))
    if len(order)<4:raise ValueError("too few training-fold molecules for ligand pretraining")
    torch.manual_seed(SEEDS[0]);np.random.seed(SEEDS[0])
    arm=KPGTLigandArmModule(KPGTConfig.mini())
    runner=PretrainRunner(arm,PretrainConfig(epochs=10,batch_size=64,patience=3),device=device,run_directory=out,provenance=provenance)
    if (out/"last.pt").exists():runner.load_checkpoint(out/"last.pt")
    runner.fit(CachedMoleculeLoader(inputs,order[nval:],True),CachedMoleculeLoader(inputs,order[:nval],False))
    if not destination.exists():raise RuntimeError("ligand pretraining ended without a best checkpoint")
    write_json(out/"complete.json",{"finished_at":timestamp(),"initialization_seed":SEEDS[0]})
    return full_pretraining_refit(inputs,training_drugs,destination,out,device) if refit_all or out.name=="full-training" else destination

def fit(benchmark,name,inputs,train_ids,val_ids,*,config,seed,out,device,max_epochs=200,patience=20,batch_size=64,final=False,ligand_pretraining=None,protein_last_initial=None,architecture='compact160'):
    """Never accepts test validation; final fits have no validation or selection."""
    if set(train_ids)&set(benchmark.test):raise ValueError("test pair in training")
    if val_ids is not None and set(val_ids)&set(benchmark.test):raise ValueError("test pair used for checkpoint selection")
    pool=set(benchmark.train)
    if not set(train_ids)<=pool or (val_ids is not None and not set(val_ids)<=pool):raise ValueError("pair IDs outside the official training pool")
    if val_ids is not None and set(train_ids)&set(val_ids):raise ValueError("training and validation pairs overlap")
    if len(set(train_ids))!=len(train_ids):raise ValueError("duplicate training pairs")
    if final and (set(train_ids)!=pool or val_ids is not None):raise ValueError("final training requires the full official training pool and no selection labels")
    if not final and val_ids is None:raise ValueError("tuning requires validation")
    if device.type=="cuda" and torch.cuda.get_device_properties(device).total_memory<12*1024**3:
        raise ValueError("benchmark training requires the >=12 GiB GPU; do not rely on CUDA ordinal ordering")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inputs.cache_on_device(device)
    torch.manual_seed(seed);np.random.seed(seed)
    model_args={}
    if protein_last_initial:model_args['protein_last_initial']=protein_last_initial
    if architecture!='compact160':model_args['architecture']=architecture
    model=build_model(name,config["dropout"],**model_args).to(device)
    initialization_sha256=sha256(ligand_pretraining) if ligand_pretraining else None
    if ligand_pretraining is not None:
        pretraining=torch.load(ligand_pretraining,map_location="cpu",weights_only=False)
        model.backbone.ligand_encoder.module.load_state_dict(pretraining["model_state_dict"],strict=True)
    from bindra.manuscript.speed import runtime_policy,enable_segment_compilation,LossAccumulator,prefetched_batches
    acceleration=runtime_policy(out)
    if device.type=="cuda" and acceleration.get("compiled_segments"):enable_segment_compilation()
    protein_lr_multiplier=float(config.get('protein_lr_multiplier',.1))
    if not 0<protein_lr_multiplier<=1:raise ValueError('invalid final-block learning-rate multiplier')
    optimizer_name=config.get('optimizer','adam')
    if optimizer_name not in ('adam','adamw'):raise ValueError('unsupported benchmark optimizer')
    schedule=config.get('lr_schedule','constant')
    if schedule not in ('constant','cosine_warmup'):raise ValueError('unsupported learning-rate schedule')
    if schedule=='cosine_warmup' and int(config.get('schedule_epochs',0))<max_epochs:
        raise ValueError('fixed schedule horizon must cover the training duration')
    if protein_last_initial:
        groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('protein_last.')],'lr':config['learning_rate']},
            {'params':[p for p in model.protein_last.parameters() if p.requires_grad],'lr':config['learning_rate']*protein_lr_multiplier}]
    else:groups=[p for p in model.parameters() if p.requires_grad]
    optimizer_class=torch.optim.AdamW if optimizer_name=='adamw' else torch.optim.Adam
    optimizer=optimizer_class(groups,lr=config["learning_rate"],weight_decay=float(config.get('weight_decay',0.)),
        fused=bool(acceleration.get("fused_adam")) if device.type=="cuda" else False)
    history=[];best=float("inf");bad=0;start=0
    state=out/"last.pt"
    if state.exists():
        checkpoint=torch.load(state,map_location=device,weights_only=False)
        if checkpoint["config"]!=config or checkpoint["seed"]!=seed:raise ValueError("resume configuration mismatch")
        if checkpoint.get('architecture_profile','compact160')!=architecture:raise ValueError('resume architecture mismatch; use a separate run directory')
        if checkpoint.get("ligand_pretraining_sha256")!=initialization_sha256:
            raise ValueError("resume pretraining initialization mismatch; archive the old trial and start fresh")
        if checkpoint.get('protein_last_initial_sha256')!=(sha256(protein_last_initial) if protein_last_initial else None):
            raise ValueError('resume protein last-block initialization mismatch')
        if not np.array_equal(checkpoint["train_pair_ids"],train_ids):raise ValueError("resume training pair order mismatch")
        if (checkpoint["validation_pair_ids"] is None)!=(val_ids is None) or (val_ids is not None and not np.array_equal(checkpoint["validation_pair_ids"],val_ids)):
            raise ValueError("resume validation pair order mismatch")
        model.load_state_dict(checkpoint["model"]);optimizer.load_state_dict(checkpoint["optimizer"])
        if device.type=="cuda" and acceleration.get("fused_adam"):
            for group in optimizer.param_groups:group.update(fused=True,foreach=False)
            for optimizer_state in optimizer.state.values():
                if "step" in optimizer_state:optimizer_state["step"]=optimizer_state["step"].to(device)
        history=checkpoint["history"];start=checkpoint["epoch"]+1;best=checkpoint["best"];bad=checkpoint["bad"]
        torch.set_rng_state(checkpoint["rng"].cpu())
        if device.type=="cuda" and checkpoint.get("cuda_rng") is not None:torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(),device)
        if (out/"complete.json").exists():return history
    def save_state(path,epoch):
        data={"kind":"bindra-benchmark-regressor-v1","model_name":name,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
            "history":history,"epoch":epoch,"config":config,"seed":seed,"best":best,"bad":bad,"rng":torch.get_rng_state(),
            "architecture_profile":architecture,
            "architecture_config":model.backbone.config.to_dict() if isinstance(model,BenchmarkBindra) else None,
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None,"dataset_manifest":benchmark.manifest,
            "train_pair_ids":np.asarray(train_ids),"validation_pair_ids":val_ids,"final":final,
            "ligand_pretraining":str(ligand_pretraining) if ligand_pretraining else None,
            "ligand_pretraining_sha256":initialization_sha256}
        data.update(protein_last_initial=str(protein_last_initial) if protein_last_initial else None,
            protein_last_initial_sha256=sha256(protein_last_initial) if protein_last_initial else None,
            protein_last_lr_multiplier=protein_lr_multiplier if protein_last_initial else None,
            protein_training='last transformer block only; final LayerNorm frozen' if protein_last_initial else 'frozen encoder')
        data["acceleration"]=acceleration
        from bindra.manuscript.speed import compilation_status
        data["compiler_status"]=compilation_status()
        temp=Path(str(path)+".tmp");torch.save(data,temp);replace_with_retry(temp,path)
    from bindra.manuscript.live import TrainingProgress
    progress=TrainingProgress(out/"progress.json",dataset=benchmark.name,model=name,seed=seed,
        config=config,final=final,epoch_cap=max_epochs,patience=patience)
    progress.update(force=True,phase="ready",completed_epoch=start,epoch=start+1,
        best_validation_mse=best,bad_epochs=bad,batches_completed=0,pairs_processed=0)
    for epoch in range(start,max_epochs):
        # Epoch-indexed schedule is a pure function: resumption cannot restart warmup.
        if schedule=='cosine_warmup':
            factor=learning_rate_factor(epoch,config)
            for number,group in enumerate(optimizer.param_groups):
                group['lr']=config['learning_rate']*factor*(protein_lr_multiplier if protein_last_initial and number==1 else 1.)
        model.train();started=time.perf_counter();total=count=0
        losses=LossAccumulator(device)
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        chunks=inputs.batches(train_ids,batch_size,seed=seed+epoch)
        progress.update(force=True,phase="training",epoch=epoch+1,batches_completed=0,
            batches_total=len(chunks),pairs_processed=0,pairs_total=len(train_ids),epoch_elapsed_seconds=0)
        for batch_number,(chunk,prepared) in enumerate(prefetched_batches(inputs,chunks),1):
            targets=torch.tensor(benchmark.frame.label.to_numpy()[chunk],dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                prediction=model(inputs.batch(chunk,device,prepared=prepared) if prepared is not None else inputs.batch(chunk,device)).flatten()
                loss=torch.mean((prediction.float()-targets)**2)
            if device.type=="cuda":torch._assert_async(torch.isfinite(loss),"nonfinite training loss")
            elif not torch.isfinite(loss):raise RuntimeError("nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            losses.add(loss,len(chunk));count+=len(chunk)
            if time.monotonic()-progress.last_write>=progress.interval:total=losses.total()
            progress.update(batches_completed=batch_number,pairs_processed=count,
                running_training_mse=total/count,epoch_elapsed_seconds=time.perf_counter()-started)
        total=losses.total()
        mse=None
        if not final:
            progress.update(force=True,phase="validation",batches_completed=len(chunks),pairs_processed=count,
                epoch_elapsed_seconds=time.perf_counter()-started)
            ids,p=predict(model,inputs,val_ids,device,batch_size)
            mse=float(np.mean((p-benchmark.frame.iloc[ids].label.to_numpy())**2))
        seconds=time.perf_counter()-started
        record={"epoch":epoch,"training_mse":total/count,"validation_mse":mse,"seconds":seconds,
            "pairs_per_second":count/seconds,"peak_allocated_GiB":torch.cuda.max_memory_allocated(device)/1024**3 if device.type=="cuda" else 0}
        history.append(record)
        progress.update(force=True,phase="checkpointing")
        if final or mse<best:
            best=mse if mse is not None else best;bad=0;save_state(out/"best.pt",epoch)
        else:bad+=1
        save_state(state,epoch)
        write_json(out/"history.json",{"model":name,"seed":seed,"config":config,"history":history,"final":final,"architecture_profile":architecture,
            "source": "PyTorch port of official CNN-CNN architecture" if name=="deepdta_port" else "official source or BINDRA",
            "pretraining": {"protein":"ESM-C frozen upstream; final transformer block adapted" if protein_last_initial else "fixed ESM-C; historical sequence exposure unknown", "ligand_checkpoint":str(ligand_pretraining),
                "ligand_scope":"audited broad corpus; benchmark chemical series excluded" if protein_last_initial else "supervised training fold only",
                "protein_training":"final ESM-C transformer block trainable" if protein_last_initial else "frozen"} if name.startswith("bindra") else "none"})
        progress.update(force=True,phase="epoch_complete",completed_epoch=epoch+1,
            best_validation_mse=best,bad_epochs=bad,validation_mse=mse,
            epoch_elapsed_seconds=seconds,seconds_per_epoch=seconds)
        print(f"{benchmark.name} {name} seed {seed} epoch {epoch}: train {record['training_mse']:.4f} val {mse} {seconds:.1f}s",flush=True)
        if not final and bad>=patience:break
    write_json(out/"complete.json",{"epochs_completed":len(history),"seed":seed,"config":config,"final":final})
    progress.update(force=True,phase="complete",completed_epoch=len(history))
    return history


def learning_rate_factor(epoch,config):
    horizon=int(config['schedule_epochs']);warmup=int(config.get('warmup_epochs',5))
    if not 0<=warmup<horizon:raise ValueError('invalid warmup duration')
    if epoch<warmup:return (epoch+1)/warmup
    position=min(1.,max(0.,(epoch-warmup)/max(1,horizon-warmup-1)))
    return .05+.95*.5*(1+math.cos(math.pi*position))

def run_model(dataset,name,*,out="runs/manuscript/20261012",device=None,max_epochs=200,patience=20,batch_size=64,
    ligand_pretraining=None,protein_last_initial=None,protein_upstream_cache=None,architecture=None):
    from bindra.runtime.device import select_device,DeviceRequirement,describe_device,torch_build_info
    if dataset not in benchmark_datasets(out):raise ValueError('dataset excluded from the active study')
    architecture=benchmark_architecture(out,architecture)
    benchmark=load_benchmark(dataset);device=torch.device(device) if device else select_device(DeviceRequirement(min_memory_gib=12))
    torch.set_num_threads(4)
    fp32_precision='highest' if architecture!='compact160' else 'high'
    if device.type=="cuda":torch.cuda.set_device(device);torch.set_float32_matmul_precision(fp32_precision)
    inputs=EntityInputs(benchmark,name)
    if bool(protein_last_initial)!=bool(protein_upstream_cache):raise ValueError('last-block training requires its upstream window cache')
    if protein_last_initial:
        from bindra.encoders.protein_last import UpstreamWindowCache
        inputs.upstream_windows=UpstreamWindowCache(protein_upstream_cache)
    root=Path(out)/dataset/"matched"/name
    track_path=root/'track.json'
    if track_path.exists() and json.loads(track_path.read_text()).get('architecture_profile','compact160')!=architecture:
        raise ValueError('run architecture mismatch; retain existing results and use a separate run directory')
    print(f'Benchmark device: {describe_device(device)}',flush=True)
    write_json(root/'runtime.json',{'device':describe_device(device),'torch_build':torch_build_info(),
        'precision':f'bf16 autocast; fp32 loss; {fp32_precision} fp32 matmul precision',
        'float32_matmul_precision':fp32_precision,'CPU_threads':4,'max_pairs':batch_size,
        'residue_budget':32768,'frozen_ESM_GPU_cache_cap_GiB':3,'test_used_for_selection':False})
    write_json(root/'track.json',{'track':'broad ligand pretraining + ESM-C last-block adaptation' if protein_last_initial else 'fold-only ligand pretraining + frozen ESM-C',
        'architecture_profile':architecture,'architecture_shape':BINDRA_PROFILES[architecture],
        'external_ligand_checkpoint':str(ligand_pretraining) if ligand_pretraining else None,
        'external_ligand_checkpoint_sha256':sha256(ligand_pretraining) if ligand_pretraining else None,
        'protein_last_initial':str(protein_last_initial) if protein_last_initial else None,
        'protein_last_initial_sha256':sha256(protein_last_initial) if protein_last_initial else None,'protein_lr_multiplier':.1 if protein_last_initial else None,
        'configuration_order':benchmark_configurations(out),'comparison_qualification':'different pretraining/protein adaptation protocol; do not pool with the frozen-encoder track'})
    if architecture!='compact160' and protein_last_initial and device.type=='cuda':
        from bindra.manuscript.memory_profile import profile_training_batch
        profile_training_batch(benchmark,inputs,device,Path(out),architecture=architecture,protein_last_initial=protein_last_initial,
            ligand_pretraining=ligand_pretraining,batch_size=batch_size)
    configurations=[]
    for number,config in enumerate(TUNING):
        if number+1 not in benchmark_configurations(out):continue
        scores=[];durations=[]
        for fold in range(5):
            path=root/f"tuning-{number}"/f"fold-{fold}"
            train,val=benchmark.inner(fold)
            pretraining=ligand_pretraining or (fold_pretraining(benchmark,inputs,train,Path(out)/dataset/"pretraining"/f"fold-{fold}",device) if name.startswith("bindra") else None)
            history=fit(benchmark,name,inputs,train,val,config=config,seed=SEEDS[0],out=path,device=device,
                max_epochs=max_epochs,patience=patience,batch_size=batch_size,ligand_pretraining=pretraining,protein_last_initial=protein_last_initial,architecture=architecture)
            best=min(history,key=lambda h:h["validation_mse"])
            scores.append(best["validation_mse"]);durations.append(best["epoch"]+1)
        configurations.append({"configuration_id":number+1,"config":config,"mean_validation_mse":float(np.mean(scores)),"fold_mse":scores,"durations":durations})
    selected=min(configurations,key=lambda h:h["mean_validation_mse"])
    duration=math.ceil(float(np.median(selected["durations"])))
    write_json(root/"selection.json",{"all_configurations":configurations,"selected":selected,"final_epochs":duration,
        "primary_metric":"DTA MSE","concordance_index":"required reported secondary metric","test_used_for_selection":False,"architecture_profile":architecture,
        "final_seeds":baseline_benchmark_seeds(out),"configuration_ids":benchmark_configurations(out),
        "discontinued_configurations":study_amendments(out).get('discontinued_configurations',[])})
    if study_amendments(out).get('optimization',{}).get('enabled'):
        from bindra.manuscript.davis_optimization import freeze_candidates
        freeze_candidates(out,selected)
    for seed in baseline_benchmark_seeds(out):
        path=root/f"seed-{seed}"
        pretraining=ligand_pretraining or (fold_pretraining(benchmark,inputs,benchmark.train,Path(out)/dataset/"pretraining"/"full-training",device) if name.startswith("bindra") else None)
        fit(benchmark,name,inputs,benchmark.train,None,config=selected["config"],seed=seed,out=path,device=device,
            max_epochs=duration,batch_size=batch_size,final=True,ligand_pretraining=pretraining,protein_last_initial=protein_last_initial,architecture=architecture)
        score_final(benchmark,name,inputs,path,selected['config'],device,batch_size,
            protein_last_initial=protein_last_initial,architecture=architecture)
    return root


def score_final(benchmark,name,inputs,path,config,device,batch_size,*,protein_last_initial=None,architecture='wider192'):
    """Evaluate a completed, frozen fit; this function never selects a model."""
    path=Path(path)
    if not (path/'complete.json').exists():raise ValueError('final fit is incomplete')
    payload=torch.load(path/'last.pt',map_location='cpu',weights_only=False)
    if not payload.get('final') or payload.get('validation_pair_ids') is not None:raise ValueError('test scoring requires a fixed-duration final fit')
    if payload['config']!=config or payload.get('architecture_profile','compact160')!=architecture:raise ValueError('final scoring contract mismatch')
    if set(payload['train_pair_ids'])!=set(benchmark.train):raise ValueError('final fit did not use the declared training pool')
    source_hash=sha256(path/'last.pt');old=path/'metrics.json'
    if old.exists():
        previous=json.loads(old.read_text())
        if previous.get('checkpoint_sha256')==source_hash:return previous
        raise ValueError('refusing to overwrite frozen test results from another checkpoint')
    model=build_model(name,config['dropout'],protein_last_initial=protein_last_initial,architecture=architecture).to(device)
    model.load_state_dict(payload['model']);del payload
    ids,p=predict(model,inputs,benchmark.test,device,batch_size)
    frame=benchmark.frame.iloc[ids][['pair_id','drug_index','target_index','label']].copy();frame['predicted']=p
    frame.to_parquet(path/'test_predictions.parquet',index=False)
    metrics=regression_metrics(frame.label,p,scale=benchmark.manifest['scale'],threshold=benchmark.manifest['classification_threshold'])
    if benchmark.name=='davis':
        plateau=benchmark.frame.iloc[ids].at_detection_limit.to_numpy()
        metrics['detection_limit_analysis']={'n_at_limit':int(plateau.sum()),'n_non_limit':int((~plateau).sum()),
            'assumed_pKd_upper_bound':5.,'bound_violation_fraction':float(np.mean(p[plateau]>5)) if plateau.any() else None,
            'non_limit_metrics':regression_metrics(frame.label.to_numpy()[~plateau],p[~plateau],scale='pKd',threshold=7.) if (~plateau).sum()>1 else None}
    metrics.update(checkpoint_sha256=source_hash,test_used_for_selection=False,scored_at=timestamp())
    write_json(old,metrics)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return metrics
