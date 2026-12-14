"""Synthetic-only integration: checkpoint/resume, conditioning and sampling."""
import json
import pandas as pd
import torch
import pytest
from rdkit import Chem
from bindra.manuscript.artifacts import sha256,write_json
from bindra.generation.analog import AnalogConfig,train,generate

def test_independent_generator_train_resume_and_bundle_guard(tmp_path,monkeypatch):
    import bindra.platform
    import bindra.generation.analog as analog
    guide=tmp_path/'synthetic-guide.txt';guide.write_text('synthetic test only')
    class FixtureSession:
        def __init__(self,*args,**kwargs):
            self.device=torch.device('cpu');self.checkpoint=str(guide);self.checksum=sha256(guide)
            self.payload={'provenance':{'split_regime':'cold_drug','split_id':'fixture','split_manifest_sha256':'fixture','observations_combined_sha256':'fixture'}}
        def conditioning(self,sequence,smiles,endpoint):
            n=Chem.MolFromSmiles(smiles).GetNumAtoms()
            return {'target_mean':torch.arange(8).float()/8,'seed_tokens':torch.ones(n,8),
                'seed_atom_context':torch.ones(n,8),'global_fusion':torch.ones(16)}
        def predict(self,*args,**kwargs):return {'Ki':7.}
    monkeypatch.setattr(bindra.platform,'BindraSession',FixtureSession)
    monkeypatch.setattr(analog,'sequences',lambda:{'t1':'AAA','t2':'CCC'})
    pairs=pd.DataFrame([{'pair_id':'a','seed_identity':'A','product_identity':'B','scaffold_key':'s1','partition':'train',
        'seed_smiles':'Cc1ccccc1','product_smiles':'Oc1ccccc1','sequence_sha256':'t1','endpoint':'Ki','delta':1},
        {'pair_id':'b','seed_identity':'B','product_identity':'A','scaffold_key':'s1','partition':'train',
        'seed_smiles':'Oc1ccccc1','product_smiles':'Cc1ccccc1','sequence_sha256':'t1','endpoint':'Ki','delta':-1},
        {'pair_id':'c','seed_identity':'C','product_identity':'D','scaffold_key':'s2','partition':'val',
        'seed_smiles':'Cc1ccncc1','product_smiles':'Oc1ccncc1','sequence_sha256':'t2','endpoint':'Ki','delta':1}])
    path=tmp_path/'pairs.parquet';pairs.to_parquet(path,index=False)
    write_json(tmp_path/'cohort_manifest.json',{'pair_table_sha256':sha256(path),'split_id':'fixture','split_manifest_sha256':'fixture','observations_combined_sha256':'fixture'})
    config=AnalogConfig(model_dim=16,n_layers=1,n_heads=2,max_atoms=8,timesteps=4,batch_size=2,epochs=1)
    checkpoint=train(path,guide,out=tmp_path/'generator',config=config,device='cpu')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert payload['kind']=='bindra-analog-generator-v2'
    assert set(payload['train_pair_ids'])=={'a','b'} and payload['validation_pair_ids']==['c']
    assert payload['optimizer'] and payload['identity']['affinity_sha256']==sha256(guide)
    # A completed epoch resumes without repeating it.
    train(path,guide,out=tmp_path/'generator',config=config,device='cpu')
    samples=generate(FixtureSession(),checkpoint,'AAA','Cc1ccccc1','Ki',n=3)
    assert len(samples)==3
    assert all(samples.sampled_atom_count>=6)
    assert set(['raw_valid','reason','scaffold_preserved','sampled_atom_count']).issubset(samples)
    with pytest.raises(ValueError,match='measured training support'):
        generate(FixtureSession(),checkpoint,'CCC','Cc1ccccc1','Ki',n=1,delta=1.)
    with pytest.raises(ValueError,match='schema mismatch'):
        broken=dict(payload,graph_schema='invalid');torch.save(broken,tmp_path/'broken.pt')
        generate(FixtureSession(),tmp_path/'broken.pt','AAA','Cc1ccccc1','Ki',n=1)
