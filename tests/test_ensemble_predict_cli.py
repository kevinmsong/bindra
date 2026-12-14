"""Preserve CSV order through grouped ensemble inference; reject missing inputs."""
import numpy as np
import pandas as pd
import pytest


def test_predict_cli_keeps_interleaved_target_rows_and_member_predictions(tmp_path,monkeypatch):
    class Session:
        checksum='test-only'
        def __init__(self,*args,**kwargs):pass
        def predict_many_details(self,sequence,smiles):
            values=np.array([len(sequence)+len(text) for text in smiles],float)
            return {'mean':values,'member_sd':np.ones(len(values)),'member_predictions':np.stack([values-1,values,values+1])}
    import bindra.platform
    monkeypatch.setattr(bindra.platform,'BenchmarkEnsembleSession',Session)
    from bindra.cli.predict import main
    source=tmp_path/'input.csv';destination=tmp_path/'predictions.csv'
    pd.DataFrame({'sequence':['AAA','CCCC','AAA'],'smiles':['C','CC','CCC'],'id':[3,1,2]}).to_csv(source,index=False)
    assert main(['--input',str(source),'--out',str(destination)])==0
    result=pd.read_csv(destination)
    assert result.id.tolist()==[3,1,2]
    assert result.predicted_pKd.tolist()==[4.,6.,6.]
    assert np.allclose(result[['member_1_pKd','member_2_pKd','member_3_pKd']].mean(axis=1),result.predicted_pKd)


def test_predict_cli_rejects_missing_rows_and_unused_endpoint_heads(tmp_path):
    from bindra.cli.predict import main
    source=tmp_path/'input.csv'
    pd.DataFrame({'sequence':['AAA',None],'smiles':['C','CC']}).to_csv(source,index=False)
    with pytest.raises(SystemExit):main(['--input',str(source)])
    with pytest.raises(SystemExit):main(['--sequence','AAA','--smiles','C','--endpoint','Ki'])
