"""Replacement studies must use controlled checkpoints and real model paths."""
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript import final_session as final
from bindra.manuscript.artifacts import sha256
from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig,CachedFeatures
from bindra.manuscript.followup_training import KIND


def fixture(tmp_path,arm='F'):
    cfg=FollowupModelConfig(arm=arm,protein_dim=10,ligand_dim=6,graph_components=(6,6,6),
        model_dim=8,cross_attention_heads=2,cross_attention_layers=2,pool_heads=2,film_bottleneck=8,score_hidden=16,dropout=0)
    torch.manual_seed(12)
    protein=torch.randn(1,5,10);ligand=torch.randn(1,4,6);graph=torch.randn(1,18)
    class Store:
        manifest={'schema':'SYNTHETIC FROZEN FEATURES'}
        def batch(self,frame,device):
            n=len(frame)
            return CachedFeatures(protein.expand(n,-1,-1).clone().to(device),torch.ones(n,5,dtype=torch.bool,device=device),
                ligand.expand(n,-1,-1).clone().to(device),torch.ones(n,4,dtype=torch.bool,device=device),
                torch.tensor([[True,True,False,False]],device=device).expand(n,-1),graph.expand(n,-1).clone().to(device))
        def ligand(self,text):
            return {'token_types':['bond','bond','knowledge','knowledge'],'token_to_atom':[(0,1),(1,2),(),()],
                    'token_to_bond':[0,1,None,None],'num_atoms':3}
    store=Store();members=[]
    for seed in final.SEEDS:
        torch.manual_seed(seed);model=FollowupModel(cfg)
        path=tmp_path/f'{seed}.pt'
        identity={'model_config':asdict(cfg),'fit_config':{'seed':seed},'feature_contract':store.manifest,'scale':'pKd'}
        torch.save({'kind':KIND,'model':model.state_dict(),'identity':identity},path)
        members.append({'path':str(path),'sha256':sha256(path),'seed':seed})
    pretrain=tmp_path/'pretrain.pt';pretrain.write_bytes(b'SYNTHETIC CHECKPOINT')
    contract={**store.manifest,'ligand_checkpoint_sha256':sha256(pretrain)}
    store.manifest=contract
    # Bind the same exact cache contract into the actual serialized members.
    for row in members:
        value=torch.load(row['path'],weights_only=False);value['identity']['feature_contract']=contract
        torch.save(value,row['path']);row['sha256']=sha256(row['path'])
    manifest={'kind':final.SCHEMA,'scale':'pKd','endpoint':'Kd','aggregation':'arithmetic_mean_pKd',
        'feature_schema':final.FEATURE_SCHEMA,'arm':arm,'encoder_contract':contract,'members':members,'ligand_checkpoint':str(pretrain)}
    manifest['sha256']=final.portable_digest(manifest)
    session=final.FinalEnsembleSession(manifest,feature_root=tmp_path/'features',device='cpu')
    session._store=store;session._ensure=lambda *a:None
    return session


def test_actual_members_arithmetic_and_prediction_order(tmp_path):
    session=fixture(tmp_path)
    result=session.predict_many_details('AAAAA',['CCO','CCC','CCN'],batch_size=2)
    assert np.allclose(result['mean'],np.mean(result['member_predictions'],axis=0))
    assert np.allclose(result['member_sd'],np.std(result['member_predictions'],axis=0,ddof=1))
    assert len(result['mean'])==3 and all(not p.requires_grad for m in session._models.values() for p in m.parameters())
    assert session.predict('AAAAA','CCO')['Kd']==pytest.approx(result['mean'][0])


def test_endpoint_predictions_cannot_use_untrained_heads(tmp_path):
    session=fixture(tmp_path)
    for endpoint in ('Ki','IC50','KIBA'):
        with pytest.raises(ValueError,match='pKd only'):session.predict('AAAAA','CCO',endpoint)


def test_member_specific_iBAM_alignment_and_product_free_conditioning(tmp_path):
    session=fixture(tmp_path)
    exports=[session._explain_member(i,'AAAAA','CCO')[0] for i in range(3)]
    assert [e.model_checkpoint for e in exports]==[row['sha256'] for row in session.members]
    assert exports[0].residue_atom.shape==(5,3)
    assert not np.array_equal(exports[0].residue_token,exports[1].residue_token)
    context=session.conditioning('AAAAA','CCO','Ki')
    assert context['generator_endpoint']=='Ki' and context['conditioning_affinity_scale']=='pKd'
    assert len(context['members'])==3
    for row in context['members']:
        assert row['seed_atom_context'].shape==(3,8)
        assert row['global_fusion'].shape==(48,)
        assert all(not value.requires_grad for value in row.values() if torch.is_tensor(value))
        assert not any('product' in key for key in row)


def test_protein_gradient_traverses_predictor_while_model_parameters_stay_frozen(tmp_path):
    session=fixture(tmp_path)
    _,_,features,score,_,_=session._explain_member(0,'AAAAA','CCO',gradients=True)
    gradient=torch.autograd.grad(score,features)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
    assert all(p.grad is None for p in session._model(0).parameters())


def test_pooled_model_never_fabricates_cross_attention(tmp_path):
    session=fixture(tmp_path,'C-matched')
    assert np.isfinite(session.predict_many('AAAAA',['CCO'])).all()
    with pytest.raises(ValueError,match='does not compute'):session._explain_member(0,'AAAAA','CCO')


def test_manifest_rejects_reordered_or_modified_members(tmp_path):
    session=fixture(tmp_path);value=copy.deepcopy(session.manifest)
    value['members'].reverse()
    with pytest.raises(ValueError):final.validate_manifest(value)
    path=Path(session.members[0]['path']);path.write_bytes(b'CHANGED CHECKPOINT')
    with pytest.raises(ValueError,match='checkpoint changed'):final.validate_manifest(session.manifest)


def test_randomization_restores_every_parameter(tmp_path):
    session=fixture(tmp_path)
    before=[{k:v.clone() for k,v in session._model(i).state_dict().items()} for i in range(3)]
    result=session.sensitivity_controls('AAAAA','CCO')
    assert result['weights_restored'] and len(result['members'])==3
    for i in range(3):
        assert all(torch.equal(v,session._model(i).state_dict()[k]) for k,v in before[i].items())


def test_batched_context_preserves_member_coordinates_masks_and_atom_mapping(tmp_path):
    session=fixture(tmp_path)
    requests=[('AAAAA','CCO'),('AAAAA','CCN'),('AAAAA','CCC')]
    for index in range(3):
        actual=session._member_conditioning_batch(index,requests)
        expected=[session._member_conditioning(index,*row)[0] for row in requests]
        for a,b in zip(actual,expected):
            assert a.keys()==b.keys()
            for name in a:
                if torch.is_tensor(a[name]):assert torch.allclose(a[name],b[name],atol=1e-6,rtol=1e-5),name
                else:assert a[name]==b[name]


def test_batched_cache_resume_preserves_frozen_files_and_target_references(tmp_path):
    session=fixture(tmp_path);session.prepare_inputs=lambda frame:None
    session._store.ligand=lambda text:{'token_types':['bond','bond','knowledge','knowledge'],
        'token_to_atom':[(0,1),(1,2),(),()],'token_to_bond':[0,1,None,None],'num_atoms':3,'tokens':torch.zeros(4,6)}
    session._profile_conditioning=lambda probe:{'ensemble_sha256':session.checksum,'selected_batch_size':8}
    root=tmp_path/'conditions';requests=[('AAAAA','CCO'),('AAAAA','CCN')]
    session.precache_conditioning(requests,root)
    before={str(p):sha256(p) for p in root.rglob('*.pt')}
    session.precache_conditioning(requests,root)
    assert before=={str(p):sha256(p) for p in root.rglob('*.pt')}
    contexts=list(root.glob('*.pt'));assert len(contexts)==2
    for path in contexts:
        record=torch.load(path,weights_only=False)
        assert record['affinity_checkpoint_sha256']==session.checksum
        assert len(record['members'])==3
        assert all(Path(m['target_reference']).is_file() for m in record['members'])
