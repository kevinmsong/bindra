"""Resident collation and larger batches preserve physical mappings/update groups."""
from dataclasses import fields
import json

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript.followup_features import FrozenFeatureStore,SCHEMA,digest
from bindra.manuscript.performance_features import ResidentFeatureStore
from bindra.manuscript.followup_performance import pack_legacy_chunks
from bindra.manuscript.performance_segments import enable_segments,restore_segments


def store_fixture(directory):
    directory.mkdir()
    manifest={'schema':SCHEMA,'protein_contract':{'frozen':True},'ligand_checkpoint_sha256':'fixture'}
    (directory/'manifest.json').write_text(json.dumps(manifest))
    (directory/'protein').mkdir();(directory/'ligand').mkdir()
    for i,sequence in enumerate(('ACD','ACDEF','ACDEFGH')):
        torch.save({'schema':SCHEMA,'input_sha256':digest(sequence),'encoder_identity':manifest['protein_contract'],
                    'features':torch.arange(len(sequence)*12).reshape(len(sequence),12).to(torch.bfloat16)+i},
                   directory/'protein'/f'{digest(sequence)}.pt')
    for i,smiles in enumerate(('C','CC','CCC')):
        n=i+3
        torch.save({'schema':SCHEMA,'input_sha256':digest(smiles),'encoder_identity':'fixture',
                    'tokens':torch.arange(n*8).reshape(n,8).to(torch.bfloat16),
                    'physical_mask':torch.arange(n)<n-2,'graph_states':torch.arange(24).to(torch.bfloat16)+i},
                   directory/'ligand'/f'{digest(smiles)}.pt')
    return pd.DataFrame({'sequence':['ACDEFGH','ACD','ACDEF','ACD'],'smiles':['CC','CCC','C','CC']})


def test_resident_ragged_gather_is_exact_and_preserves_shuffled_duplicate_rows(tmp_path):
    frame=store_fixture(tmp_path/'features')
    baseline=FrozenFeatureStore(tmp_path/'features')
    resident=ResidentFeatureStore(tmp_path/'features')
    resident.prepare_resident(frame,'cpu')
    for part in (frame,frame.iloc[[3,0,1,1]],frame.iloc[:1]):
        expected=baseline.batch(part,'cpu');actual=resident.batch(part,'cpu')
        for field in fields(expected):
            torch.testing.assert_close(getattr(actual,field.name),getattr(expected,field.name),atol=0,rtol=0)
            assert not getattr(actual,field.name).requires_grad


def test_budget_fallback_does_not_truncate_inputs(tmp_path):
    frame=store_fixture(tmp_path/'features')
    store=ResidentFeatureStore(tmp_path/'features',resident_budget_bytes=1)
    assert store.prepare_resident(frame,'cpu')['backend']=='pinned'
    expected=FrozenFeatureStore(tmp_path/'features').batch(frame,'cpu')
    actual=store.batch(frame,'cpu')
    torch.testing.assert_close(actual.protein_features,expected.protein_features,atol=0,rtol=0)


def optimizer_groups(parts,target=128):
    groups=[];pending=[];n=0
    for i,p in enumerate(parts):
        pending.extend(p);n+=len(p)
        if n>=target or i==len(parts)-1:
            groups.append(pending);pending=[];n=0
    return groups


@pytest.mark.parametrize('physical',[32,64,128])
@pytest.mark.parametrize('partial_position',[0,2,4,9])
def test_larger_physical_batches_preserve_exact_update_pair_groups(physical,partial_position):
    sizes=[32]*10;sizes[partial_position]=20
    offsets=np.cumsum([0]+sizes)
    parts=[np.arange(offsets[i],offsets[i+1]) for i in range(len(sizes))]
    packed=pack_legacy_chunks(parts,physical)
    assert all(len(p)<=physical for p in packed)
    assert optimizer_groups(packed)==optimizer_groups(parts)
    np.testing.assert_array_equal(np.concatenate(packed),np.concatenate(parts))


def test_deterministic_prefix_compilation_keeps_parameter_names_dropout_and_gradients():
    from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig,CachedFeatures
    torch.manual_seed(10)
    cfg=FollowupModelConfig(arm='E',protein_dim=12,ligand_dim=8,graph_components=(8,8,8),
        model_dim=24,cross_attention_heads=4,pool_heads=2,film_bottleneck=24,score_hidden=16,dropout=.2)
    model=FollowupModel(cfg)
    x=CachedFeatures(torch.randn(2,7,12),torch.ones(2,7,dtype=torch.bool),
        torch.randn(2,5,8),torch.ones(2,5,dtype=torch.bool),torch.ones(2,5,dtype=torch.bool),torch.randn(2,24))
    before={k:v.clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone()
    expected=model(x).values
    variables=tuple(model.parameters())
    gradients=torch.autograd.grad(expected.sum(),variables)
    records,restorers=enable_segments(model,backend='eager',device='cpu')
    torch.set_rng_state(rng)
    actual=model(x).values
    received=torch.autograd.grad(actual.sum(),variables)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    for a,b in zip(received,gradients):
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
    assert any(r['passed'] for r in records)
    assert set(before)==set(model.state_dict())
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    restore_segments(restorers)


def test_runtime_preserves_existing_batch_config_and_rejects_changed_policy(tmp_path,monkeypatch):
    from bindra.manuscript import followup_training as training
    from bindra.manuscript import followup_performance as performance
    selected={'schema':'bindra-followup-performance-v1','physical_batch_max':128,'legacy_microbatch':32,
              'extended_compile':True,'protein_cache_limit':512,'resident_budget_bytes':10000,'feature_backend':'resident'}
    (tmp_path/'performance_policy.json').write_text(json.dumps(selected))
    received=[]
    for name in ('chunks','profile','_compile'):
        monkeypatch.setattr(training,name,getattr(training,name))
    monkeypatch.setattr(training,'fit',lambda *args,**kw: received.append(kw['config']) or 'checkpoint')
    performance.install(tmp_path)
    cfg=training.FitConfig()
    old=tmp_path/'old';old.mkdir()
    (old/'manifest.json').write_text(json.dumps({'fit_config':{'physical_batch':32}}))
    training.fit(None,None,None,None,old,config=cfg)
    assert received[-1].physical_batch == 32
    assert not json.loads((old/'runtime_execution.json').read_text())['extended_compile']
    new=tmp_path/'new'
    training.fit(None,None,None,None,new,config=cfg)
    assert received[-1].physical_batch == 128
    assert received[-1].effective_batch == 128
    selected['physical_batch_max']=64
    (tmp_path/'performance_policy.json').write_text(json.dumps(selected))
    with pytest.raises(ValueError,match='runtime identity'):
        training.fit(None,None,None,None,new,config=cfg)


def test_cpu_thread_count_does_not_change_seeded_model_initialization():
    from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(16);torch.manual_seed(20261001)
        expected={k:v.clone() for k,v in FollowupModel(FollowupModelConfig()).state_dict().items()}
        torch.set_num_threads(4);torch.manual_seed(20261001)
        actual=FollowupModel(FollowupModelConfig()).state_dict()
        assert all(torch.equal(value,actual[key]) for key,value in expected.items())
    finally:
        torch.set_num_threads(old)
