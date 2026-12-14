import numpy as np
import pytest
import torch
from bindra.generation.analog import aligned_graphs,decode,condition_tokens,ATOM_STATES,AnalogModel,AnalogConfig

def test_mapped_scaffold_with_different_canonical_orders_and_sizes():
    seed,product,order=aligned_graphs('Cc1ccccc1','OCCc1ccccc1')
    k=seed['core_count']
    assert seed['count']!=product['count']
    assert np.array_equal(seed['atoms'][:k],product['atoms'][:k])
    assert np.array_equal(seed['bonds'][:k,:k],product['bonds'][:k,:k])
    decoded=decode(product['atoms'][:product['count']],product['bonds'][:product['count'],:product['count']],seed)
    assert decoded['raw_valid'] and decoded['scaffold_preserved']

def test_formal_charge_roundtrip():
    seed,_,_=aligned_graphs('[NH3+]Cc1ccccc1')
    result=decode(seed['atoms'][:seed['count']],seed['bonds'][:seed['count'],:seed['count']],seed)
    assert result['raw_valid'] and '+' in result['smiles']
    assert any(ATOM_STATES[i][1]==1 for i in seed['atoms'])

def test_scaffold_constraint_and_stereo_failure_are_explicit():
    seed,_,_=aligned_graphs('c1ccccc1C')
    atoms=seed['atoms'][:seed['count']].copy();atoms[0]=ATOM_STATES.index(('N',0,0))
    result=decode(atoms,seed['bonds'][:seed['count'],:seed['count']],seed)
    assert not result['scaffold_preserved']
    with pytest.raises(ValueError,match='stereochemistry'):
        aligned_graphs('c1ccccc1[C@H](O)C')

def test_target_and_ibam_conditioning_controls_preserve_capacity():
    context={'target_mean':torch.arange(8).float(),'seed_tokens':torch.ones(4,8),
        'seed_atom_context':torch.arange(24).reshape(3,8).float(),'global_fusion':torch.ones(16)}
    a=condition_tokens(context,[0,1,2],'Ki',1,'structured')
    b=condition_tokens(context,[0,1,2],'Ki',1,'seed_only')
    c=condition_tokens(context,[0,1,2],'Ki',1,'uniform')
    assert a.shape==b.shape==c.shape
    assert not torch.equal(a,b) and not torch.equal(a,c)
    changed={**context,'target_mean':torch.zeros(8)}
    assert not torch.equal(a,condition_tokens(changed,[0,1,2],'Ki',1,'structured'))
    assert torch.equal(b,condition_tokens(changed,[0,1,2],'Ki',1,'seed_only'))

def test_variable_size_head_and_denoiser_receive_gradients():
    config=AnalogConfig(model_dim=16,n_layers=1,n_heads=2,max_atoms=8,timesteps=4)
    model=AnalogModel(config,17)
    atoms=torch.nn.functional.one_hot(torch.ones(2,8,dtype=torch.long),len(ATOM_STATES)).float()
    bonds=torch.nn.functional.one_hot(torch.zeros(2,8,8,dtype=torch.long),5).float()
    conditions=torch.randn(2,3,17);mask=torch.ones(2,8,dtype=torch.bool)
    a,b=model.denoiser(atoms,bonds,torch.ones(2,dtype=torch.long),conditions,mask)
    loss=a.square().mean()+b.square().mean()+model.size(conditions.mean(1)).square().mean()
    loss.backward()
    assert model.size[-1].weight.grad.abs().sum()>0
    assert model.denoiser.atom_out.weight.grad.abs().sum()>0
    assert torch.allclose(b,b.transpose(1,2))

def test_aromatic_explicit_hydrogen_roundtrip():
    from rdkit import Chem
    smiles='c1ccc2[nH]ccc2c1'
    seed,_,_=aligned_graphs(smiles)
    n=seed['count'];result=decode(seed['atoms'][:n],seed['bonds'][:n,:n],seed)
    assert result['raw_valid']
    assert result['smiles']==Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
