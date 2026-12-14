"""Frozen controlled ensembles for replacement case studies and conditioning.

This session loads the trained downstream research checkpoints with their
original frozen encoders. It never constructs the superseded adapted ESM block.
Only prediction scalars and aligned physical attention maps are averaged.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from bindra.ensemble import BenchmarkEnsembleSession, FEATURE_SCHEMA, cpu_tree, mean_exports, summarize_predictions
from .artifacts import sha256, timestamp, write_json
from .followup_features import FrozenFeatureStore, prepare, PRETRAIN

SCHEMA = 'bindra-controlled-ensemble-v1'
SEEDS = (20261001, 20261002, 20261003)


def portable_digest(manifest):
    fields = ('kind','scale','aggregation','feature_schema','arm','encoder_contract','members')
    value = {key:manifest[key] for key in fields}
    value['members'] = [{key:row[key] for key in ('seed','sha256')} for row in value['members']]
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def freeze_manifest(study_root, destination, arm):
    from .followup_confirmation import decision
    from .winner_publication import retained_roles, verification_status
    root=Path(study_root);chosen=decision(root,required=True)
    if arm not in retained_roles(chosen).values():raise ValueError('only frozen retained architectures are eligible')
    if not verification_status(root,['warm','cold_drug','cold_protein'])['complete']:
        raise ValueError('final prediction verification must pass before replacement cases')
    contract=json.loads((root/'features/davis/manifest.json').read_text())
    members=[]
    for seed in SEEDS:
        path=(root/'experiments/davis/warm'/arm/f'seed-{seed}'/'best.pt').resolve()
        members.append({'seed':seed,'path':str(path),'sha256':sha256(path)})
    value={'kind':SCHEMA,'scale':'pKd','endpoint':'Kd','aggregation':'arithmetic_mean_pKd',
           'feature_schema':FEATURE_SCHEMA,'arm':arm,'encoder_contract':contract,'members':members,
           'ligand_checkpoint':str(PRETRAIN.resolve()),'validation_selection_sha256':sha256(root/'experiments/davis/warm/validation_confirmation/selection.json'),
           'source_study':str(root.resolve()),'created_at':timestamp()}
    value['sha256']=portable_digest(value)
    path=Path(destination)
    if path.exists():
        old=json.loads(path.read_text())
        if old['sha256']!=value['sha256']:raise ValueError('final ensemble identity changed')
        return old
    write_json(path,value);return value


def validate_manifest(value):
    if (value.get('kind')!=SCHEMA or value.get('scale')!='pKd' or value.get('endpoint')!='Kd'
        or value.get('aggregation')!='arithmetic_mean_pKd' or value.get('feature_schema')!=FEATURE_SCHEMA
        or tuple(row['seed'] for row in value.get('members',[]))!=SEEDS):
        raise ValueError('incompatible controlled ensemble manifest')
    if portable_digest(value)!=value.get('sha256'):raise ValueError('controlled ensemble checksum mismatch')
    for row in value['members']:
        if sha256(row['path'])!=row['sha256']:raise ValueError('controlled member checkpoint changed')
    if sha256(value['ligand_checkpoint'])!=value['encoder_contract']['ligand_checkpoint_sha256']:
        raise ValueError('frozen ligand encoder changed')
    return value


class FinalEnsembleSession(BenchmarkEnsembleSession):
    def __init__(self,manifest,*,feature_root,device='cpu'):
        self.manifest_path=str(manifest) if isinstance(manifest,(str,Path)) else None
        self.manifest=validate_manifest(json.loads(Path(manifest).read_text()) if self.manifest_path else manifest)
        self.members=self.manifest['members'];self.checksum=self.manifest['sha256'];self.device=torch.device(device)
        self.feature_root=Path(feature_root);self._models={};self._parts=OrderedDict();self._bonds=OrderedDict()
        self._ligand_arm=None;self._store=None;self.config=None
        if self.device.type=='cuda':torch.cuda.set_device(self.device)
        torch.set_float32_matmul_precision('highest');torch.set_num_threads(min(4,torch.get_num_threads()))
        if (self.feature_root/'manifest.json').exists():self._refresh_store()

    def _refresh_store(self):
        self._store=FrozenFeatureStore(self.feature_root,protein_limit=512,ligand_limit=4096)
        if self._store.manifest!=self.manifest['encoder_contract']:raise ValueError('final features differ from trained encoder contract')

    def prepare_inputs(self,frame):
        frame=frame[['sequence','smiles']].drop_duplicates()
        if not len(frame):return
        from .final_features import prepare_inputs
        prepare_inputs(self,frame)

    def _ensure(self,sequence,smiles):
        from .followup_features import digest
        texts=list(smiles)
        missing=(not (self.feature_root/'protein'/(digest(sequence)+'.pt')).exists()
                 or any(not (self.feature_root/'ligand'/(digest(s)+'.pt')).exists() for s in texts))
        if missing:self.prepare_inputs(pd.DataFrame({'sequence':[sequence]*len(texts),'smiles':texts}))
        if self._store is None:self._refresh_store()

    def prepare_sequences(self,sequences):
        values=sorted(set(sequences))
        if values:self.prepare_inputs(pd.DataFrame({'sequence':values,'smiles':['CCO']*len(values)}))

    def _model(self,index):
        from .followup_training import load_predictor
        if index not in self._models:
            model,saved=load_predictor(self.members[index]['path'],self.device)
            identity=saved['identity']
            if (identity['model_config']['arm']!=self.manifest['arm'] or identity['fit_config']['seed']!=self.members[index]['seed']
                or identity['feature_contract']!=self.manifest['encoder_contract'] or identity['scale']!='pKd'):
                raise ValueError('final member identity/encoder contract mismatch')
            for path,digest in identity.get('implementation_sha256',{}).items():
                if sha256(path)!=digest:raise ValueError('trained forward implementation changed')
            self._models[index]=model.eval().requires_grad_(False);self.config=model.config
        return self._models[index]

    def _features(self,sequence,smiles):
        self._ensure(sequence,[smiles])
        return self._store.batch(pd.DataFrame({'sequence':[sequence],'smiles':[smiles]}),self.device)

    def _autocast(self):
        return torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda')

    def predict_many_details(self,sequence,smiles,endpoint='Kd',*,batch_size=32,metadata=None):
        self._endpoint(endpoint);texts=list(smiles)
        if not texts:return summarize_predictions([[],[],[]])
        self._ensure(sequence,texts);frame=pd.DataFrame({'pair_id':[str(i) for i in range(len(texts))],
                                                      'sequence':[sequence]*len(texts),'smiles':texts})
        from .followup_training import predict
        values=[predict(self._model(i),self._store,frame,device=self.device,
                        batch_size=min(batch_size,max(1,32768//len(sequence)))) for i in range(3)]
        return summarize_predictions(values)

    def ligand_arm(self):
        if self._ligand_arm is None:
            from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
            from bindra.encoders.ligand_kpgt import KPGTConfig
            arm=KPGTLigandArmModule(KPGTConfig.mini())
            payload=torch.load(self.manifest['ligand_checkpoint'],map_location='cpu',weights_only=False)
            arm.module.load_state_dict(payload['model_state_dict'],strict=True)
            self._ligand_arm=arm.to(self.device).eval().requires_grad_(False)
        return self._ligand_arm

    def _graphs(self,smiles):
        from bindra.encoders.ligand_featurizers import LigandBatchBuilder
        from bindra.encoders.ligand_kpgt import KPGTConfig
        builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
        for text in smiles:
            if text not in self._parts:self._parts[text]=builder.featurize(text)
        return self.ligand_arm().collate_smiles(list(smiles)).to(self.device)

    def _ligand_mapping(self,smiles):
        item=self._store.ligand(smiles)
        return SimpleNamespace(token_types=item['token_types'],token_to_atom=item['token_to_atom'],
            token_to_bond=item['token_to_bond'],num_atoms=item['num_atoms'],atom_index_maps={},molecule_id=smiles,
            encoder_metadata=SimpleNamespace(name='LiGhT-mini (original five-epoch frozen encoder)'))

    def _explain_member(self,index,sequence,smiles,*,gradients=False):
        from bindra.ibam.export import export_ibam,AggregationPolicy
        model=self._model(index)
        if not model.config.uses_cross_attention:raise ValueError('pooled BINDRA does not compute cross-attention iBAMs')
        features=self._features(sequence,smiles)
        if gradients:features=replace(features,protein_features=features.protein_features.detach().requires_grad_(True))
        with torch.set_grad_enabled(gradients), (nullcontext() if gradients else self._autocast()):
            adapted=model.adapt(features,detach=not gradients);out=model.forward_adapted(adapted,need_attention=True)
            score=out.values.float()[0]
        ligand=self._ligand_mapping(smiles)
        export=export_ibam(cpu_tree(out.fusion),ligand,residue_positions=torch.arange(len(sequence)),
                           policy=AggregationPolicy(),model_checkpoint=self.members[index]['sha256'],
                           protein_encoder='original ESM-C600M frozen + member-specific adapter')
        return export,out,features.protein_features,score,features,ligand

    def _bond_map(self,smiles):
        if smiles not in self._bonds:
            from bindra.ibam.bond_map import build_bond_map
            batch=self._graphs([smiles]);arm=self.ligand_arm()
            with torch.inference_mode(),self._autocast():
                output=arm.encode_for_fusion(batch,return_attention=True)
                module=arm.module.model;distance=module.dist_attn_layer(module._featurize_path(batch.graphs,batch.graphs.path))
            mapping=self._parts[smiles].graph
            atoms=tuple(a for a,k in zip(self._ligand_mapping(smiles).token_to_atom,self._ligand_mapping(smiles).token_types) if k in ('atom','bond'))
            bond=build_bond_map(tuple(a.detach().float().cpu() for a in output.attention),distance.detach().float().cpu(),batch.graphs.to('cpu'),bond_to_atoms=atoms)
            matrix=bond.by_layer_head[-1].mean(0)
            self._bonds[smiles]=replace(bond,matrix=matrix,hub=matrix.sum(0),knowledge_mass=np.clip(1-matrix.sum(1),0,None))
            while len(self._bonds)>128:self._bonds.popitem(last=False)
        return self._bonds[smiles]

    def explain(self,sequence,smiles,endpoint='Kd',metadata=None):
        self._endpoint(endpoint);members=[]
        for index in range(3):
            export,out,_,score,_,_=self._explain_member(index,sequence,smiles)
            members.append(SimpleNamespace(export=export,output=cpu_tree(out),bond_map=self._bond_map(smiles),
                l2p_by_layer_head=np.stack([a[0].detach().float().cpu().numpy() for a in out.fusion.l2p_attention]),
                prediction_pKd=float(score.detach()),seed=self.members[index]['seed'],checkpoint_sha256=self.members[index]['sha256']))
        fusion=members[0].output.fusion
        fusion=replace(fusion,**{name:tuple(torch.stack([getattr(m.output.fusion,name)[i] for m in members]).mean(0)
                    for i in range(len(getattr(fusion,name)))) for name in ('p2l_attention','l2p_attention')})
        values=np.array([m.prediction_pKd for m in members])
        return mean_exports([m.export for m in members],self.checksum),SimpleNamespace(members=members,
            member_predictions=values,prediction_pKd=float(values.mean()),fusion=fusion,pair_representation=None)

    def _member_conditioning(self,index,sequence,smiles):
        export,out,_,_,features,_=self._explain_member(index,sequence,smiles)
        with torch.inference_mode(),self._autocast():adapted=self._model(index).adapt(features)
        residues=adapted.protein[0].detach().float().cpu();tokens=adapted.ligand[0].detach().float().cpu()
        physical=np.array([k in ('atom','bond') for k in export.token_types]);weights=torch.from_numpy(export.token_residue[physical]).float()
        mapped=torch.zeros(export.num_atoms,residues.shape[-1]);counts=torch.zeros(export.num_atoms,1)
        for values,atoms in zip(weights@residues,[a for a,k in zip(export.token_to_atom,physical) if k]):
            for atom in atoms:mapped[atom]+=values/len(atoms);counts[atom]+=1/len(atoms)
        return {'target_mean':residues.mean(0),'target_residues':residues,'seed_tokens':tokens[torch.from_numpy(physical)],
                'seed_atom_context':mapped/counts.clamp_min(1),'global_fusion':out.pair_representation[0].detach().float().cpu(),
                'checkpoint_sha256':self.members[index]['sha256']},export.policy.policy_hash

    def precache_conditioning(self,requests,directory):
        from bindra.generation.ensemble_analog import CONDITION_SCHEMA
        from bindra.encoders.protein_last import atomic_torch_save
        from bindra.ibam.export import AggregationPolicy
        unique=sorted(set((str(sequence),str(smiles)) for sequence,smiles in requests))
        # Encode distinct molecules once before member-major fusion, rather
        # than constructing the ligand encoder for each previously unseen seed.
        self.prepare_inputs(pd.DataFrame(unique,columns=['sequence','smiles']))
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        def key(sequence,smiles):
            return hashlib.sha256(f'{CONDITION_SCHEMA}|{self.checksum}|{sequence}|{smiles}'.encode()).hexdigest()
        profile_path=directory/'batch_profile.json'
        if profile_path.exists():
            profile=json.loads(profile_path.read_text())
            if profile['ensemble_sha256']!=self.checksum:raise ValueError('conditioning profile identity mismatch')
        else:
            # Numerical/throughput profiling changes implementation only, never
            # queries, model selection, conditioning content, or sample budget.
            probe=unique[:8]
            profile=self._profile_conditioning(probe)
            write_json(profile_path,profile)
        batch_limit=profile['selected_batch_size'];started=time.perf_counter()
        policy=AggregationPolicy().policy_hash
        for index in range(3):
            self._model(index)
            pending=[(s,m) for s,m in unique if not (directory/f'{key(s,m)}.pt').exists()
                     and not (directory/'members'/f'{key(s,m)}-{index}.pt').exists()]
            # Same-protein, nearby-token-length batches reduce padded work.
            pending.sort(key=lambda row:(row[0],len(self._store.ligand(row[1])['tokens']),row[1]))
            completed=len(unique)-len(pending);offset=0
            while offset<len(pending):
                sequence,smiles=pending[offset];tokens=len(self._store.ligand(smiles)['tokens'])
                size=max(1,min(batch_limit,32768//len(sequence),524288//max(1,len(sequence)*tokens)))
                batch=[]
                for row in pending[offset:offset+size]:
                    if row[0]!=sequence:break
                    batch.append(row)
                try:
                    values=self._member_conditioning_batch(index,batch) if batch_limit>1 else [self._member_conditioning(index,*batch[0])[0]]
                except torch.cuda.OutOfMemoryError:
                    # No partial writes or stochastic state changes precede this retry.
                    if batch_limit==1:raise
                    batch_limit=max(1,batch_limit//2);torch.cuda.empty_cache()
                    write_json(directory/'batch_fallback.json',{'selected_batch_size':batch_limit,'reason':'CUDA memory limit','at':timestamp()})
                    continue
                for (sequence,smiles),member in zip(batch,values):
                    target_key=hashlib.sha256(f"{self.members[index]['sha256']}|{sequence}".encode()).hexdigest()
                    target=directory/'targets'/f'{target_key}.pt'
                    if not target.exists():atomic_torch_save({k:member[k] for k in ('target_mean','target_residues')},target)
                    compact={k:v for k,v in member.items() if k not in ('target_mean','target_residues')}
                    compact['target_reference']=str(target.resolve())
                    atomic_torch_save({'member':compact,'aggregation_hash':policy,'affinity_checkpoint_sha256':self.checksum},
                                      directory/'members'/f'{key(sequence,smiles)}-{index}.pt')
                offset+=len(batch);completed+=len(batch)
                if completed%max(1,10*batch_limit)<len(batch) or offset==len(pending):
                    elapsed=time.perf_counter()-started
                    write_json(directory/'progress.json',{'state':'caching','member':index+1,'members':3,
                        'completed':completed,'total':len(unique),'batch_size':batch_limit,
                        'new_contexts_per_second':offset/max(elapsed,1e-9),'updated_at':timestamp()})
        for sequence,smiles in unique:
            digest=key(sequence,smiles);complete=directory/f'{digest}.pt'
            if complete.exists():continue
            parts=[torch.load(directory/'members'/f'{digest}-{i}.pt',map_location='cpu',weights_only=False) for i in range(3)]
            if any(p['affinity_checkpoint_sha256']!=self.checksum or p['aggregation_hash']!=policy for p in parts):
                raise ValueError('partial condition cache identity mismatch')
            atomic_torch_save({'members':[p['member'] for p in parts],'affinity_checkpoint_sha256':self.checksum,
                'aggregation_hash':policy,'feature_schema':FEATURE_SCHEMA,'conditioning_affinity_scale':'pKd'},complete)
        write_json(directory/'complete.json',{'affinity_checkpoint_sha256':self.checksum,'contexts':len(unique),
            'batch_size':batch_limit,'completed_at':timestamp()})

    def _member_conditioning_batch(self,index,requests):
        """Same semantics as scalar export, without full CPU attention copies."""
        frame=pd.DataFrame(requests,columns=['sequence','smiles'])
        features=self._store.batch(frame,self.device);model=self._model(index)
        with torch.inference_mode(),self._autocast():
            adapted=model.adapt(features);out=model.forward_adapted(adapted,need_attention=True)
        # Aggregate on float32 exactly as export_ibam: last layer, mean heads.
        weights=out.fusion.l2p_attention[-1].detach().float().mean(1).cpu()
        proteins=adapted.protein.detach().float().cpu();ligands=adapted.ligand.detach().float().cpu()
        fusion=out.pair_representation.detach().float().cpu();values=[]
        for row,(sequence,smiles) in enumerate(requests):
            mapping=self._ligand_mapping(smiles);n=len(mapping.token_types)
            physical=torch.tensor([k in ('atom','bond') for k in mapping.token_types])
            residues=proteins[row,:len(sequence)];contexts=weights[row,:n,:len(sequence)][physical]@residues
            mapped=torch.zeros(mapping.num_atoms,residues.shape[-1]);counts=torch.zeros(mapping.num_atoms,1)
            for context,atoms in zip(contexts,[a for a,p in zip(mapping.token_to_atom,physical) if p]):
                for atom in atoms:mapped[atom]+=context/len(atoms);counts[atom]+=1/len(atoms)
            values.append({'target_mean':residues.mean(0),'target_residues':residues,
                'seed_tokens':ligands[row,:n][physical],'seed_atom_context':mapped/counts.clamp_min(1),
                'global_fusion':fusion[row],'checkpoint_sha256':self.members[index]['sha256']})
        return values

    def _profile_conditioning(self,probe):
        def sync():
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        if len(probe)<2:return {'ensemble_sha256':self.checksum,'selected_batch_size':1,'reason':'insufficient profile inputs'}
        length=max(len(s) for s,_ in probe);tokens=max(len(self._store.ligand(s)['tokens']) for _,s in probe)
        probe=probe[:max(1,min(8,32768//length,524288//max(1,length*tokens)))]
        for index in range(3):self._member_conditioning_batch(index,probe[:1])
        sync();start=time.perf_counter()
        expected=[[self._member_conditioning(index,*row)[0] for row in probe] for index in range(3)]
        sync();scalar=time.perf_counter()-start
        if self.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.device)
        sync();start=time.perf_counter()
        try:
            actual=[self._member_conditioning_batch(index,probe) for index in range(3)]
            sync();batched=time.perf_counter()-start
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return {'ensemble_sha256':self.checksum,'selected_batch_size':1,'reason':'profile exceeded CUDA memory','at':timestamp()}
        checks={f'member_{index}/{key}':all(torch.allclose(a[key],b[key],atol=.002,rtol=.02) for a,b in zip(actual[index],expected[index]))
                for index in range(3) for key in expected[index][0] if torch.is_tensor(expected[index][0][key])}
        passed=all(checks.values());faster=batched<scalar
        return {'ensemble_sha256':self.checksum,'selected_batch_size':len(probe) if passed and faster else 1,
            'numerical_checks':checks,'atol':.002,'rtol':.02,'precision':'bf16 CUDA / fp32 CPU',
            'scalar_seconds':scalar,'batched_seconds':batched,'measured_speedup':scalar/batched,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None,
            'scope':'deterministic first eight frozen cache requests; numerical/implementation profile only; no model/query selection',
            'at':timestamp()}

    def sensitivity_controls(self,sequence,smiles,swap_sequence=None):
        from scipy.stats import spearmanr
        from .bond_validation import reordered_smiles
        renamed,_=reordered_smiles(smiles);records=[]
        def rho(a,b):
            value=float(spearmanr(a,b).statistic) if np.ptp(a)>0 and np.ptp(b)>0 else None
            return value if value is not None and np.isfinite(value) else None
        for i in range(3):
            base,_,_,base_score,features,_=self._explain_member(i,sequence,smiles)
            changed,_,_,changed_score,_,_=self._explain_member(i,sequence,renamed)
            model=self._model(i);physical=np.array([x in ('atom','bond') for x in base.token_types])
            salience=base.token_residue[physical].mean(0);score=float(base_score.detach());rng=np.random.default_rng(20261001)
            def forward(value):
                with torch.inference_mode(),self._autocast():
                    out=model(value,need_attention=True)
                weights=out.fusion.l2p_attention[-1][0].mean(0)[torch.from_numpy(physical).to(self.device)]
                return float(out.values.float()[0]),weights.mean(0).float().cpu().numpy()
            n=max(1,math.ceil(.1*len(sequence)));top=np.argsort(-salience,kind='stable')[:n]
            def zero(ids):
                tensor=features.protein_features.clone();tensor[:,ids]=0
                return forward(replace(features,protein_features=tensor))[0]-score
            perturb={'fraction':.1,'scope':'zero original residue features through every predictor branch; out-of-distribution intervention, not mutation',
                'top_residue_delta_pKd':zero(top),'random_residue_delta_pKd':[zero(rng.choice(len(sequence),n,replace=False)) for _ in range(10)]}
            saved={k:v.detach().clone() for k,v in model.state_dict().items()};randomized=[]
            try:
                with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type=='cuda' else []):
                    torch.manual_seed(20261001)
                    for label,module in (('score_head',model.score),('cross_attention',model.fusion),('adapters',model.adapters)):
                        for layer in module.modules():
                            reset=getattr(layer,'reset_parameters',None)
                            if callable(reset):reset()
                        value,attention=forward(features);randomized.append({'progressive_through':label,'prediction_pKd':value,'residue_attention_spearman':rho(salience,attention)})
            finally:model.load_state_dict(saved,strict=True);model.eval().requires_grad_(False)
            if not all(torch.equal(model.state_dict()[k],v) for k,v in saved.items()):raise RuntimeError('randomization failed to restore final-model weights')
            other=changed.token_residue[np.array([x in ('atom','bond') for x in changed.token_types])].mean(0)
            records.append({'seed':self.members[i]['seed'],'baseline_pKd':score,'atom_order_delta_pKd':float(changed_score)-score,
                'atom_order_residue_attention_spearman':rho(salience,other),'feature_perturbations':perturb,'progressive_parameter_randomization':randomized})
        swaps={'ligand_swapped_ethanol_pKd':self.predict(sequence,'CCO')['Kd']}
        if swap_sequence:swaps['target_swapped_pKd']=self.predict(swap_sequence,smiles)['Kd']
        return {'members':records,'swaps':swaps,'weights_restored':True,'interpretation':'learned-parameter dependence and model sensitivity; not causal binding importance'}
