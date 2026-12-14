"""Exercise leakage guards and epoch-boundary resumption without external models."""
import numpy as np
import pandas as pd
import pytest
import torch
from bindra.manuscript.protocol import Benchmark
from bindra.manuscript import benchmark_training as training

class Inputs:
    def __init__(self,frame):self.frame=frame
    def cache_on_device(self,device):pass
    def batches(self,indices,batch_size,seed=None):
        ids=np.asarray(indices).copy()
        if seed is not None:np.random.default_rng(seed).shuffle(ids)
        return [ids[i:i+batch_size] for i in range(0,len(ids),batch_size)]
    def batch(self,ids,device):return torch.tensor(self.frame.iloc[ids].x.to_numpy(),dtype=torch.float32,device=device)[:,None]

def fixture():
    frame=pd.DataFrame({'label':np.linspace(5,8,12),'x':np.linspace(-1,1,12)})
    benchmark=Benchmark('davis',frame,tuple(np.array([i,i+5]) for i in range(5)),np.array([10,11]),{'scale':'pKd'})
    return benchmark,Inputs(frame)

def test_resume_preserves_optimizer_and_dropout_stream(tmp_path,monkeypatch):
    monkeypatch.setattr(training,'build_model',lambda *args:torch.nn.Sequential(torch.nn.Linear(1,4),torch.nn.Dropout(.3),torch.nn.Linear(4,1)))
    benchmark,inputs=fixture()
    kwargs={'config':{'learning_rate':.01,'dropout':.3},'seed':17,'device':torch.device('cpu'),'batch_size':3}
    training.fit(benchmark,'fixture',inputs,np.arange(8),np.array([8,9]),out=tmp_path/'full',max_epochs=2,**kwargs)
    training.fit(benchmark,'fixture',inputs,np.arange(8),np.array([8,9]),out=tmp_path/'resumed',max_epochs=1,**kwargs)
    # Simulate an interruption after the epoch checkpoint, before completion.
    (tmp_path/'resumed'/'complete.json').unlink()
    training.fit(benchmark,'fixture',inputs,np.arange(8),np.array([8,9]),out=tmp_path/'resumed',max_epochs=2,**kwargs)
    full=torch.load(tmp_path/'full'/'last.pt',weights_only=False)
    resumed=torch.load(tmp_path/'resumed'/'last.pt',weights_only=False)
    assert full['history'][-1]['validation_mse']==resumed['history'][-1]['validation_mse']
    assert all(torch.equal(full['model'][key],resumed['model'][key]) for key in full['model'])
    for key,state in full['optimizer']['state'].items():
        assert torch.equal(state['exp_avg'],resumed['optimizer']['state'][key]['exp_avg'])

@pytest.mark.parametrize('train_ids,val_ids',[(np.array([0,10]),np.array([8])),(np.array([0,1]),np.array([11]))])
def test_test_pairs_cannot_train_or_select(tmp_path,train_ids,val_ids):
    benchmark,inputs=fixture()
    with pytest.raises(ValueError,match='test'):
        training.fit(benchmark,'fixture',inputs,train_ids,val_ids,config={'learning_rate':.01,'dropout':.1},seed=17,out=tmp_path,device=torch.device('cpu'))

def test_predictions_are_exported_in_pair_id_order():
    benchmark,inputs=fixture()
    ids,p=training.predict(torch.nn.Identity(),inputs,np.array([9,2,7]),torch.device('cpu'),2)
    np.testing.assert_array_equal(ids,[2,7,9])
    np.testing.assert_allclose(p,benchmark.frame.iloc[ids].x)

def test_resume_rejects_a_different_pretraining_initialization(tmp_path,monkeypatch):
    monkeypatch.setattr(training,'build_model',lambda *args:torch.nn.Linear(1,1))
    benchmark,inputs=fixture()
    kwargs={'config':{'learning_rate':.01,'dropout':.1},'seed':17,'device':torch.device('cpu'),'batch_size':3}
    training.fit(benchmark,'fixture',inputs,np.arange(8),np.array([8,9]),out=tmp_path,max_epochs=1,**kwargs)
    payload=torch.load(tmp_path/'last.pt',weights_only=False)
    payload['ligand_pretraining_sha256']='different-initialization'
    torch.save(payload,tmp_path/'last.pt')
    with pytest.raises(ValueError,match='pretraining initialization mismatch'):
        training.fit(benchmark,'fixture',inputs,np.arange(8),np.array([8,9]),out=tmp_path,max_epochs=2,**kwargs)

def test_partial_protein_optimizer_groups_resume_exactly(tmp_path,monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.protein_last=torch.nn.Linear(1,3)
            self.score=torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(3,1))
        def forward(self,x):return self.score(self.protein_last(x))
    monkeypatch.setattr(training,'build_model',lambda *args,**kwargs:Model())
    initial=tmp_path/'protein-init.pt';initial.write_bytes(b'immutable initial protein block')
    b,x=fixture();kwargs={'config':{'learning_rate':.01,'dropout':.3},'seed':17,'device':torch.device('cpu'),
        'batch_size':3,'protein_last_initial':initial}
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'full',max_epochs=2,**kwargs)
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'resumed',max_epochs=1,**kwargs)
    (tmp_path/'resumed/complete.json').unlink()
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'resumed',max_epochs=2,**kwargs)
    a=torch.load(tmp_path/'full/last.pt',weights_only=False);z=torch.load(tmp_path/'resumed/last.pt',weights_only=False)
    assert [g['lr'] for g in z['optimizer']['param_groups']]==[.01,.001]
    assert all(torch.equal(a['model'][k],z['model'][k]) for k in a['model'])
    for k in a['optimizer']['state']:assert torch.equal(a['optimizer']['state'][k]['exp_avg'],z['optimizer']['state'][k]['exp_avg'])
