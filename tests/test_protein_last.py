"""Trainable last-layer caches must retain windows and never cache learned outputs."""
from types import SimpleNamespace
import torch
from torch import nn
from bindra.encoders.protein_last import ESMCLastBlock,LastWindowBatch,UpstreamWindowCache

class Block(nn.Module):
    def __init__(self):super().__init__();self.projection=nn.Linear(4,4)
    def forward(self,x,mask,output_attentions=False):return self.projection(x),None

def test_final_block_receives_gradients_with_frozen_inputs_and_norm():
    torch.manual_seed(8);block=Block();norm=nn.LayerNorm(4,bias=False)
    model=ESMCLastBlock(block=block,norm=norm,activation_checkpointing=True);model.train()
    batch=LastWindowBatch(torch.randn(1,4,4),torch.ones(1,4,dtype=torch.bool),torch.tensor([1,2]),
        torch.tensor([0,1]),torch.ones(1,2,1),torch.ones(1,2,dtype=torch.bool),torch.tensor([0]))
    before,_=model(batch);before.square().sum().backward()
    assert not batch.hidden.requires_grad and batch.hidden.grad is None
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in block.parameters())
    assert all(p.grad is None and not p.requires_grad for p in norm.parameters())
    opt=torch.optim.Adam(block.parameters(),lr=.01);opt.step()
    after,_=model(batch)
    assert not torch.equal(before,after)

def test_window_mapping_merges_overlap_after_recomputing_last_layer():
    cache=object.__new__(UpstreamWindowCache)
    # Two overlapping windows cover residues [0,3) and [2,4), with BOS/EOS retained.
    sequence='ACDE'
    first={'start':0,'end':3,'hidden':torch.tensor([[0.],[1.],[2.],[3.],[0.]]),'keep':torch.tensor([0,1,1,1,0],dtype=torch.bool)}
    second={'start':2,'end':4,'hidden':torch.tensor([[0.],[5.],[4.],[0.]]),'keep':torch.tensor([0,1,1,0],dtype=torch.bool)}
    cache.get=lambda s:{'windows':[first,second]}
    batch=cache.collate([sequence,sequence])
    class IdentityBlock(nn.Module):
        def forward(self,x,mask,output_attentions=False):return x,None
    model=ESMCLastBlock(block=IdentityBlock(),norm=nn.Identity(),activation_checkpointing=False)
    output,mask=model(batch)
    torch.testing.assert_close(output[:,:,0],torch.tensor([[1.,2.,4.,4.],[1.,2.,4.,4.]]))
    assert batch.hidden.shape[0]==2 and bool(mask.all())
    assert int(batch.token_mask.sum())==9  # Special tokens present; padded positions excluded.

def test_final_feature_cache_contract_is_rejected(tmp_path):
    import json,pytest
    (tmp_path/'index.json').write_text(json.dumps({'contract':{'schema':'protein-esmc-v2-postln-native'},'sequences':{}}))
    with pytest.raises(ValueError,match='final output caches'):UpstreamWindowCache(tmp_path)

def test_microbatching_windows_preserves_outputs_and_gradients():
    import copy
    torch.manual_seed(11);a=ESMCLastBlock(block=Block(),norm=nn.LayerNorm(4,bias=False),window_token_budget=100)
    z=copy.deepcopy(a);z.window_token_budget=4
    batch=LastWindowBatch(torch.randn(3,4,4),torch.ones(3,4,dtype=torch.bool),torch.arange(12),
        torch.arange(12),torch.ones(3,4,1),torch.ones(3,4,dtype=torch.bool),torch.arange(3))
    outputs=[]
    for model in (a,z):
        values,_=model(batch);values[:,:,0].sum().backward();outputs.append(values)
    torch.testing.assert_close(outputs[0],outputs[1])
    for p,q in zip(a.block.parameters(),z.block.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
