import json
from dataclasses import replace
import numpy as np
import pytest
import torch
from bindra.generation.analog import ATOM_STATES, aligned_graphs, decode
from bindra.generation.ensemble_analog import EnsembleAnalogConfig, EnsembleAnalogModel, compact_config,config_identity
from bindra.generation.digress.chemistry import ValenceConnectedDraw
from bindra.generation.digress.noise import CategoricalMarginals,DiscreteGraphNoise
from bindra.generation.digress.sampler import ScaffoldConstraint,sample


def test_exact_skipped_posterior_matches_exhaustive_mixture():
    noise=DiscreteGraphNoise(CategoricalMarginals.uniform(3,2),timesteps=4)
    marginal=torch.tensor([.2,.3,.5]);pred=torch.tensor([[[.1,.6,.3]]]);xt=torch.tensor([[[0.,1.,0.]]])
    actual=noise.posterior(xt,pred,marginal,torch.tensor([4]),previous_t=torch.tensor([2]),exact=True)[0,0]
    at=float(noise.alpha_bar[4]);ass=float(noise.alpha_bar[2]);transition=at/ass
    expected=torch.zeros(3)
    for clean in range(3):
        prior=ass*torch.eye(3)[clean]+(1-ass)*marginal
        likelihood=transition*torch.eye(3)[1]+(1-transition)*marginal[1]
        posterior=prior*likelihood;posterior/=posterior.sum()
        expected+=pred[0,0,clean]*posterior
    assert torch.allclose(actual,expected,atol=1e-6)
    final=noise.posterior(xt,pred,marginal,torch.tensor([2]),previous_t=torch.tensor([0]),exact=True)
    assert torch.allclose(final,pred,atol=1e-6)


def test_reduced_sampling_uses_requested_calls_and_preserves_core():
    noise=DiscreteGraphNoise(CategoricalMarginals.uniform(2,5),timesteps=10)
    calls=[]
    def denoiser(a,b,t,*args):calls.append(int(t[0]));return a,b
    a=torch.nn.functional.one_hot(torch.ones(1,3,dtype=torch.long),2).float()
    b=torch.nn.functional.one_hot(torch.zeros(1,3,3,dtype=torch.long),5).float()
    keep=torch.tensor([[True,True,False]])
    aa,bb=sample(denoiser,noise,conditions=torch.zeros(1,2,4),atom_mask=torch.ones(1,3,dtype=torch.bool),
        constraint=ScaffoldConstraint(keep,a,b),sampling_steps=3,exact_posterior=True)
    assert len(calls)==3 and calls[0]==10
    assert torch.equal(aa[:,:2],a[:,:2]) and torch.equal(bb[:,:2,:2],b[:,:2,:2])
    assert torch.equal(bb,bb.transpose(1,2))


@pytest.mark.parametrize('state',[('C',0,0),('N',1,0),('O',0,0)])
def test_joint_draw_is_connected_valid_and_preserves_charged_categories(state):
    seed,_,_=aligned_graphs('Cc1ccccc1',max_atoms=12)
    index=ATOM_STATES.index(state);support=np.zeros(len(ATOM_STATES),bool);support[index]=True
    drawer=ValenceConnectedDraw(ATOM_STATES,support);n=9
    ap=np.zeros((n,len(ATOM_STATES)));ap[:,index]=1
    bp=np.ones((n,n,5));bp[...,0]=10
    keep=np.arange(n)<seed['core_count']
    for random_seed in range(8):
        a,b,failure=drawer.draw_one(ap,bp,keep,seed['atoms'][:n],seed['bonds'][:n,:n],np.random.default_rng(random_seed))
        result=decode(a,b,seed)
        assert failure is None and result['raw_valid'],result['reason']
        assert result['scaffold_preserved'] and not result['repair_applied']
        assert (a[~keep]==index).all() and np.array_equal(b,b.T)
        assert not (b[~(keep[:,None]&keep[None,:])]==4).any()


def test_infeasible_connection_is_retained_without_redrawing_or_repair():
    seed,_,_=aligned_graphs('c1ccccc1',max_atoms=8)
    keep=np.arange(7)<6
    seed['atoms'][:6]=ATOM_STATES.index(('C',0,1))
    index=ATOM_STATES.index(('C',0,0));support=np.zeros(len(ATOM_STATES),bool);support[index]=True
    drawer=ValenceConnectedDraw(ATOM_STATES,support)
    ap=np.ones((7,len(ATOM_STATES)));bp=np.ones((7,7,5))
    a,b,failure=drawer.draw_one(ap,bp,keep,seed['atoms'][:7],seed['bonds'][:7,:7],np.random.default_rng(1))
    assert failure and not decode(a,b,seed)['raw_valid']


def test_kekule_core_ports_preserve_substituted_pyridone_aromaticity():
    seed,_,_=aligned_graphs('Cn1ccccc1=O',max_atoms=12)
    index=ATOM_STATES.index(('C',0,0));support=np.zeros(len(ATOM_STATES),bool);support[index]=True
    drawer=ValenceConnectedDraw(ATOM_STATES,support,seed_graph=seed)
    n=seed['count'];ap=np.ones((n,len(ATOM_STATES)));bp=np.ones((n,n,5));keep=np.arange(n)<seed['core_count']
    for random_seed in range(8):
        a,b,failure=drawer.draw_one(ap,bp,keep,seed['atoms'][:n],seed['bonds'][:n,:n],np.random.default_rng(random_seed))
        result=decode(a,b,seed)
        assert failure is None and result['raw_valid'],result['reason']


def test_seed_absolute_stereo_survives_reconstruction_neighbour_order():
    from rdkit import Chem
    smiles='C[C@@H]1CN(c2cc(F)c(-c3cc(F)c(=O)n(C)c3)cc2NC(=O)c2c[nH]c(=O)cc2C(F)(F)F)C[C@H](C)N1C'
    seed,_,_=aligned_graphs(smiles);n=seed['count']
    result=decode(seed['atoms'][:n],seed['bonds'][:n,:n],seed,assign_core_stereo=True)
    assert result['raw_valid'] and result['scaffold_preserved']
    assert result['smiles']==Chem.MolToSmiles(Chem.MolFromSmiles(smiles),isomericSmiles=True)
    assert not result['repair_applied']


@pytest.mark.parametrize('arm',['structured','global','uniform','shuffled','seed_only','target_shuffled'])
def test_vectorized_conditioning_matches_reference_values_and_gradients(arm):
    torch.set_num_threads(2);torch.manual_seed(2)
    examples=[]
    for smiles in ['Cc1ccccc1','CCc1ccccc1']:
        seed,_,order=aligned_graphs(smiles,max_atoms=12);n=seed['count']
        members=[{'target_mean':torch.randn(8),'target_residues':torch.randn(15,8),
            'seed_tokens':torch.randn(n-1,8),'seed_atom_context':torch.randn(n,8),'global_fusion':torch.randn(48)} for _ in range(3)]
        examples.append({'context':{'members':members},'seed_graph':seed,'seed_order':order,
            'endpoint':'Kd','permutation':np.arange(n)[::-1].copy()})
    cfg=EnsembleAnalogConfig(model_dim=16,n_layers=1,n_heads=2,member_width=8,target_residue_tokens=4,arm=arm)
    reference=EnsembleAnalogModel(cfg);vector=EnsembleAnalogModel(replace(cfg,vectorized_conditions=True))
    vector.load_state_dict(reference.state_dict())
    left,lmask=reference.batch_conditions(examples);right,rmask=vector.batch_conditions(examples)
    for l,lm,r,rm in zip(left,lmask,right,rmask):assert torch.allclose(l[lm],r[rm],atol=2e-6)
    left[lmask].square().mean().backward();right[rmask].square().mean().backward()
    for (name,l),(_,r) in zip(reference.named_parameters(),vector.named_parameters()):
        if l.grad is not None:assert torch.allclose(l.grad,r.grad,atol=3e-6),name


def test_compact_parameters_and_old_identity_are_separate():
    old=EnsembleAnalogConfig();new=compact_config()
    assert 'sampling_policy' not in config_identity(old)
    assert config_identity(new)['sampling_policy']=='valence-connected-v1'
    count=lambda cfg:sum(p.numel() for p in EnsembleAnalogModel(cfg).parameters())
    assert count(new)<count(old)/2
    assert new.timesteps==500 and new.sampling_steps==100
