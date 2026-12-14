"""A real miniature diffusion fit/sample/resume, using synthetic frozen features."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pytest
from rdkit import Chem
from bindra.manuscript.artifacts import sha256,write_json
from bindra.generation.ensemble_analog import EnsembleAnalogConfig,train,generate,shuffled_target


class FrozenSession:
    device=torch.device('cpu')
    checksum='synthetic-ensemble-test-only'
    members=[{'seed':20261001+i,'sha256':str(i)} for i in range(3)]
    def conditioning(self,sequence,smiles,endpoint):
        n=Chem.MolFromSmiles(smiles).GetNumAtoms()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            members=[{'target_mean':torch.randn(8),'target_residues':torch.randn(4,8),'seed_tokens':torch.randn(n,8),
                'seed_atom_context':torch.randn(n,8),'global_fusion':torch.randn(48),'checkpoint_sha256':str(i)} for i in range(3)]
        from bindra.ensemble import FEATURE_SCHEMA
        return {'members':members,'affinity_checkpoint_sha256':self.checksum,'feature_schema':FEATURE_SCHEMA,
                'conditioning_affinity_scale':'pKd'}
    def predict_many(self,sequence,smiles):return np.full(len(smiles),5.)


@pytest.mark.parametrize('compact',[False,True])
def test_train_sample_and_completed_resume_preserve_weights_and_draw_count(tmp_path,compact):
    torch.set_num_threads(2)
    rows=[];lookup={}
    for partition,left,right,sequence in [('train','Cc1ccccc1','Oc1ccccc1','AAAA'),
        ('val','Cc1ccccn1','Oc1ccccn1','CCCC'),('test','Cc1ccoc1','Oc1ccoc1','DDDD')]:
        digest=hashlib.sha256(sequence.encode()).hexdigest();lookup[digest]=sequence
        for a,b in [(left,right),(right,left)]:
            rows.append({'pair_id':partition+a,'partition':partition,'seed_smiles':a,'product_smiles':b,
                'seed_identity':a,'product_identity':b,'seed_component':partition,'product_component':partition,
                'series_component':partition,'sequence_sha256':digest,'endpoint':'Kd','comparability_group_id':partition,
                'delta':1.,'delta_eligible':False,'edit_key':partition,
                'ligand_pretraining_exposed':False,'davis_supervised_chemistry_exposed':False})
    path=tmp_path/'analog_pairs.parquet';pd.DataFrame(rows).to_parquet(path,index=False)
    write_json(tmp_path/'cohort_manifest.json',{'pair_table_sha256':sha256(path)})
    session=FrozenSession()
    config=EnsembleAnalogConfig(model_dim=16,member_width=8,n_layers=1,n_heads=2,target_residue_tokens=4,
        max_atoms=10,timesteps=2,epochs=1,batch_size=2)
    if compact:
        from bindra.generation.ensemble_analog import compact_config
        config=compact_config(model_dim=16,member_width=8,n_layers=1,n_heads=2,target_residue_tokens=4,
            max_atoms=10,timesteps=4,sampling_steps=2,epochs=1,batch_size=2)
    output=tmp_path/'fit'
    checkpoint=train(path,session,out=output,config=config,sequence_lookup=lookup)
    digest=sha256(checkpoint)
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert payload['identity']['affinity_sha256']==session.checksum
    assert len(payload['history'])==1 and payload['optimizer']['state']
    assert payload['delta_support']=={}
    assert train(path,session,out=output,config=config,sequence_lookup=lookup)==checkpoint
    assert sha256(checkpoint)==digest
    draws=generate(session,checkpoint,'DDDD','Cc1ccoc1',n=3,out=tmp_path/'samples',sequence_lookup=lookup)
    assert len(draws)==3 and set(draws.sample_id)=={0,1,2}
    assert (tmp_path/'samples/samples.parquet').exists()
    assert (tmp_path/'samples/complete.json').exists()
    assert all(draws.raw_valid==draws.repaired_valid)
    assert not draws.repair_applied.any()
    assert sha256(checkpoint)==digest


def test_target_shuffle_is_product_free_stable_and_never_actual_target():
    targets=['a','b','c']
    first=shuffled_target('a','Cc1ccccc1',targets)
    assert first!='a'
    assert first==shuffled_target('a','Cc1ccccc1',list(reversed(targets)))


def test_condition_cache_rejects_schema_and_member_order_mismatch(tmp_path):
    from bindra.generation.ensemble_analog import EnsembleAnalogDataset
    sequence='AAAA';digest=hashlib.sha256(sequence.encode()).hexdigest()
    frame=pd.DataFrame([{'pair_id':'synthetic-cache-test','seed_smiles':'Cc1ccccc1','product_smiles':'Oc1ccccc1',
        'partition':'train','sequence_sha256':digest,'endpoint':'Kd','delta_eligible':False}])
    dataset=EnsembleAnalogDataset(frame,FrozenSession(),tmp_path/'cache',max_atoms=10,sequence_lookup={digest:sequence})
    dataset.context(dataset.pairs.iloc[0]);path=next((tmp_path/'cache').glob('*.pt'))
    original=torch.load(path,weights_only=False)
    for field,value in [('feature_schema','incompatible'),('members',list(reversed(original['members'])))]:
        changed={**original,field:value};torch.save(changed,path)
        dataset.memory.clear();dataset.memory_bytes=0
        with pytest.raises(ValueError):dataset.context(dataset.pairs.iloc[0])
