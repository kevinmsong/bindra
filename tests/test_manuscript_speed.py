import gzip
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from bindra.manuscript.benchmark_training import EntityInputs,CachedMoleculeLoader
from bindra.manuscript.speed import LossAccumulator,prefetched_batches
from bindra.data.batching import BatchingPolicy,length_bucketed_batches

def test_vectorized_batch_plan_preserves_every_seeded_pair_and_boundary():
    x=object.__new__(EntityInputs);x.model_name='bindra';x.residues={0:'A'*70,1:'A'*530,2:'A'*1200}
    x.benchmark=SimpleNamespace(frame=pd.DataFrame({'target_index':np.arange(200)%3}))
    for seed in (17,18):
        order=np.arange(200);np.random.default_rng(seed).shuffle(order)
        lengths=[len(x.residues[int(x.benchmark.frame.iloc[i].target_index)]) for i in order]
        groups=length_bucketed_batches(lengths,BatchingPolicy(residue_budget=32768,max_pairs=64),shuffle=False)
        old=[order[g] for g in groups];new=x.batches(np.arange(200),64,seed=seed)
        assert len(new)==len(old)
        assert all(np.array_equal(a,b) for a,b in zip(new,old))

def test_loss_transfers_preserve_python_sum_order_and_leave_no_graph():
    losses=LossAccumulator(torch.device('cpu'));reference=0.
    for i in range(100):
        value=torch.tensor(i/37,dtype=torch.float32,requires_grad=True);count=i+1
        losses.add(value,count);reference+=float(value.detach())*count
        assert not losses.values[-1].requires_grad
        if i%9==0:assert losses.total()==reference
    assert losses.total()==reference and not losses.values

@pytest.mark.parametrize('size',[64,65,68,129])
def test_pretraining_keeps_trailing_singleton(size,monkeypatch):
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    monkeypatch.setattr(LigandBatchBuilder,'collate',lambda self,parts:parts)
    inputs=SimpleNamespace(parts={i:i for i in range(size)})
    loader=CachedMoleculeLoader(inputs,np.arange(size),False);batches=list(loader)
    assert len(batches)==len(loader) and min(map(len,batches))>=2
    assert [i for batch in batches for i in batch]==list(range(size))

def test_cached_topology_matches_uncached_token_outputs_and_gradients():
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandBatch,KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    torch.manual_seed(11);builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
    batch=builder.collate([builder.featurize(s) for s in ('CCO','CC','[Na+]')])
    arm=KPGTLigandArmModule(KPGTConfig.mini());arm.eval()
    def run(candidate):
        arm.zero_grad(set_to_none=True);out=arm.encode_for_fusion(candidate)
        (out.tokens.square().sum()+out.graph_states.square().sum()).backward()
        return out,{k:p.grad.clone() for k,p in arm.named_parameters() if p.grad is not None}
    cached,grad=run(batch)
    # CPU construction computes metadata; explicitly remove it for the reference path.
    object.__setattr__(batch.graphs,'topology',None)
    uncached,old_grad=run(batch)
    torch.testing.assert_close(cached.tokens,uncached.tokens,rtol=0,atol=0)
    torch.testing.assert_close(cached.graph_states,uncached.graph_states,rtol=0,atol=0)
    assert torch.equal(cached.token_mask,uncached.token_mask)
    assert torch.equal(cached.physical_mask,uncached.physical_mask)
    for k in grad:torch.testing.assert_close(grad[k],old_grad[k],rtol=0,atol=0)

def test_alias_and_normalized_chemistry_cannot_enter_pretraining(tmp_path):
    from bindra.training.pretrain import train_only_molecules
    processed=tmp_path/'processed';splits=tmp_path/'splits';(processed/'observations').mkdir(parents=True);(processed/'ligands').mkdir()
    rows=pd.DataFrame({'observation_id':['t1','t2','t3','v1','v2'],'ligand_ref':['a','b','safe','alias','parent'],
        'identity_key':['same','charged','safe','same','neutral'],'leakage_key':['same','parent','safe','same','parent']})
    rows.to_parquet(processed/'observations/rows.parquet')
    pd.DataFrame({'ligand_ref':['a','b','safe','alias','parent'],'standardized_smiles':['CCO','C[NH3+]','CCC','CCO','CN'],
        'status':['OK']*5}).to_parquet(processed/'ligands/rows.parquet')
    ids=splits/'cold_drug/ids';ids.mkdir(parents=True)
    for name,values in {'train':['t1','t2','t3'],'test':['v1','v2']}.items():
        with gzip.open(ids/f'{name}.txt.gz','wt') as f:f.write('\n'.join(values))
    assert train_only_molecules(processed,splits,'cold_drug')==['CCC']

def test_pretraining_deduplicates_smiles_without_using_test_rows():
    from bindra.manuscript.benchmark_training import pretraining_drug_ids
    b=SimpleNamespace(frame=pd.DataFrame({'drug_index':[4,2,7,1], 'smiles':['CCO','CCO','CCC','CCN']}))
    assert pretraining_drug_ids(b,np.array([0,1,2]))==[2,7]
    assert len(b.frame)==4  # Supervised benchmark entities/labels remain untouched.

def test_compile_fallback_is_limited_to_compiler_failures(monkeypatch):
    from bindra.manuscript.speed import guarded_compile,compilation_status
    from torch._dynamo.exc import Unsupported
    calls=[]
    def compiler(*args,**kwargs):
        def fail(x):calls.append(x);raise Unsupported('test shape limit')
        return fail
    monkeypatch.setattr(torch,'compile',compiler)
    run=guarded_compile(lambda x:x+1,'test')
    assert run(2)==3 and run(3)==4 and calls==[2]
    assert not compilation_status()['test']['enabled']
    monkeypatch.setattr(torch,'compile',lambda *args,**kwargs:lambda x:(_ for _ in ()).throw(RuntimeError('numerical failure')))
    with pytest.raises(RuntimeError,match='numerical failure'):guarded_compile(lambda x:x,'bad')(1)
