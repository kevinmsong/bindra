import pandas as pd
import pytest
from bindra.generation.analog import audit_pair_partitions

def pairs():
    return pd.DataFrame([{'pair_id':'a','seed_identity':'A','product_identity':'B','scaffold_key':'s1','partition':'train',
        'seed_smiles':'Cc1ccccc1','product_smiles':'Oc1ccccc1','sequence_sha256':'t1','endpoint':'Ki','delta':1},
        {'pair_id':'b','seed_identity':'C','product_identity':'D','scaffold_key':'s2','partition':'val',
        'seed_smiles':'Cc1ccncc1','product_smiles':'Oc1ccncc1','sequence_sha256':'t2','endpoint':'Ki','delta':1}])

def test_series_and_identity_leakage_rejected():
    frame=pairs();audit_pair_partitions(frame)
    frame.loc[1,'scaffold_key']='s1'
    with pytest.raises(ValueError,match='leakage'):audit_pair_partitions(frame)
    frame=pairs();frame.loc[1,'seed_identity']='B'
    with pytest.raises(ValueError,match='leakage'):audit_pair_partitions(frame)

def test_self_edit_rejected():
    frame=pairs();frame.loc[0,'product_identity']='A'
    with pytest.raises(ValueError,match='self analog'):audit_pair_partitions(frame)
