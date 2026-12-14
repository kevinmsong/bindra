"""Train/validation-only compact-generator pilot; no held-out test selection."""
from pathlib import Path
from dataclasses import asdict
import argparse,gc,json,time,hashlib
import numpy as np
import pandas as pd
import torch
from bindra.generation.ensemble_analog import (EnsembleAnalogConfig,EnsembleAnalogDataset,
    EnsembleAnalogModel,compact_config,configure_generator_acceleration,generate)
from bindra.generation.analog import sequences
from bindra.generation.digress.noise import DiscreteGraphNoise,CategoricalMarginals
from bindra.manuscript.artifacts import write_json,sha256,timestamp


class CachedSession:
    def __init__(self,root,device,lookup):
        self.device=device;self.lookup=lookup;self.root=root
        manifest=json.loads((root/'ensemble.json').read_text());self.checksum=manifest['sha256'];self.members=manifest['members']
    def conditioning(self,sequence,smiles,endpoint):
        from bindra.generation.ensemble_analog import CONDITION_SCHEMA
        key=hashlib.sha256(f'{CONDITION_SCHEMA}|{self.checksum}|{sequence}|{smiles}'.encode()).hexdigest()
        result=torch.load(self.root/'generator/condition_cache'/f'{key}.pt',map_location='cpu',weights_only=False)
        if result['affinity_checkpoint_sha256']!=self.checksum:raise ValueError('pilot cache identity mismatch')
        for member,expected in zip(result['members'],self.members):
            if member['checkpoint_sha256']!=expected['sha256']:raise ValueError('pilot member order mismatch')
            if 'target_reference' in member:member.update(torch.load(member['target_reference'],map_location='cpu',weights_only=False))
        return result
    def predict_many(self,*args):raise RuntimeError('pilot affinity scoring forbidden')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='runs/manuscript/20261017/ensemble-case-studies')
    parser.add_argument('--out',default='runs/manuscript/20261017/ensemble-case-studies/generator/revisions/compact-v1/pilot')
    args=parser.parse_args();root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    from bindra.manuscript.followup_study import resolve_device
    device=resolve_device();torch.set_num_threads(4);lookup=sequences();session=CachedSession(root,device,lookup)
    pairs=pd.read_parquet(root/'generator/cohort/analog_pairs.parquet')
    benchmarks=[]
    for name,config in [('historical',EnsembleAnalogConfig()),('compact',compact_config())]:
        dataset=EnsembleAnalogDataset(pairs[pairs.partition.isin(['train','val'])],session,root/'generator/condition_cache',
            sequence_lookup=lookup,prepool_residues=config.target_residue_tokens if config.prepool_residues else None,
            cache_mib=config.condition_cache_mib)
        ids=np.flatnonzero(dataset.pairs.partition.to_numpy()=='train')[:config.batch_size]
        model=EnsembleAnalogModel(config).to(device)
        noise=DiscreteGraphNoise(CategoricalMarginals.uniform(len(__import__('bindra.generation.analog',fromlist=['ATOM_STATES']).ATOM_STATES),5))
        acceleration=configure_generator_acceleration(model,dataset,ids,config,device,noise) if name=='compact' else {'passed':True,'requested':False}
        if not acceleration['passed']:raise RuntimeError('compact Triton numerical gate failed')
        def step():
            atoms,bonds,keep,sizes,mask,examples=dataset.batch(ids,config,device,training=True)
            t=torch.full((len(ids),),250,device=device,dtype=torch.long)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                condition,cmask=model.batch_conditions(examples)
                a,b=model.denoiser(atoms,bonds,t,condition,mask,cmask)
                atom_loss=torch.nn.functional.cross_entropy(a.float().transpose(1,2),atoms.argmax(-1),reduction='none')
                amask=mask&~keep
                pair=mask[:,:,None]&mask[:,None,:]&~(keep[:,:,None]&keep[:,None,:])
                pair=pair&torch.triu(torch.ones_like(pair),diagonal=1)
                bond_loss=torch.nn.functional.cross_entropy(b.float().permute(0,3,1,2),bonds.argmax(-1),reduction='none')
                pooled=(condition*cmask[:,:,None]).sum(1)/cmask.sum(1,keepdim=True)
                loss=(atom_loss*amask).sum()/amask.sum()+.5*(bond_loss*pair).sum()/pair.sum()+.1*torch.nn.functional.cross_entropy(model.size(pooled).float(),sizes)
            model.zero_grad(set_to_none=True);loss.backward()
        for _ in range(2):step()
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        for _ in range(4):step()
        torch.cuda.synchronize(device);seconds=time.perf_counter()-started
        result={'name':name,'trainable_parameters':sum(p.numel() for p in model.parameters()),
            'batch_size':config.batch_size,'pairs_per_second':4*len(ids)/seconds,
            'seconds_per_batch':seconds/4,'peak_allocated_GiB':torch.cuda.max_memory_allocated(device)/1024**3,
            'acceleration':acceleration,'config':asdict(config),
            'scope':'warm-cache train-only forward/backward; no optimizer updates; not an epoch ETA'}
        benchmarks.append(result);write_json(out/'throughput.json',{'at':timestamp(),'device':str(device),'benchmarks':benchmarks})
        print(name,result['trainable_parameters'],result['pairs_per_second'],'pairs/s',flush=True)
        del model,dataset;gc.collect();torch.cuda.empty_cache()
    # Same frozen historical weights, three prespecified sampler policies.
    # Queries are validation-only, one per endpoint, selected by stable pair id.
    validation=pairs[pairs.partition=='val'].copy()
    from bindra.generation.analog import aligned_graphs
    chosen=[]
    for endpoint in ['Kd','Ki','IC50']:
        for row in validation[validation.endpoint==endpoint].sort_values('pair_id').itertuples():
            try:aligned_graphs(row.seed_smiles)
            except ValueError:continue
            chosen.append(row);break
    write_json(out/'validation_queries.json',{'selection':'first encodable validation pair per endpoint by stable pair id; no prediction selection',
        'pair_ids':[r.pair_id for r in chosen],'draws_per_query_policy':16,'test_used':False})
    checkpoint=root/'generator/structured/seed-20261001/best.pt';results=[]
    for row in chosen:
        for policy,steps in [('unconstrained',500),('unconstrained',100),('valence-connected-v1',100)]:
            folder=out/'sampling'/row.pair_id/f'{policy}-{steps}'
            draws=generate(session,checkpoint,lookup[row.sequence_sha256],row.seed_smiles,row.endpoint,
                n=16,random_seed=20261001,out=folder,sequence_lookup=lookup,
                sampling_policy=policy,sampling_steps=steps,score_affinity=False)
            meta=json.loads((folder/'manifest.json').read_text())
            results.append({'pair_id':row.pair_id,'endpoint':row.endpoint,'policy':policy,'steps':steps,
                'n':len(draws),'valid':int(draws.raw_valid.sum()),'validity':float(draws.raw_valid.mean()),
                'unique_valid':draws.loc[draws.raw_valid,'smiles'].nunique(),
                'sampling_seconds':meta['sampling_seconds'],'rejections':draws.reason.dropna().value_counts().to_dict()})
            write_json(out/'sampling_quality.json',{'at':timestamp(),'checkpoint_sha256':sha256(checkpoint),
                'test_used':False,'results':results,'interpretation':'small validation diagnostic; does not establish held-out quality'})
            print(row.endpoint,policy,steps,results[-1]['validity'],flush=True)
    write_json(out/'complete.json',{'at':timestamp(),'test_used':False,'passed':True,
        'throughput':str(out/'throughput.json'),'sampling_quality':str(out/'sampling_quality.json')})


if __name__=='__main__':main()
