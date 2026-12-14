"""Completed selection checkpoints must initialize all-molecule fold refits."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from bindra.manuscript import benchmark_training as training
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.protocol import SEEDS

def test_completed_fold_selection_routes_to_full_refit(tmp_path,monkeypatch):
    benchmark=SimpleNamespace(name='fixture',frame=pd.DataFrame({'drug_index':[0,1,2,3],
        'smiles':['CC','CCC','CCCC','CCO']}),manifest={'files':{}})
    write_json(tmp_path/'scope.json',{'dataset':'fixture','scope':'supervised-training-fold molecules only',
        'drug_indices':[0,1,2,3],'source_files':{},'initialization_seed':SEEDS[0]})
    write_json(tmp_path/'complete.json',{})
    (tmp_path/'best.pt').write_bytes(b'selection checkpoint')
    called=[]
    def refit(inputs,ids,selection,out,device):
        called.append((ids,selection));return out/'refit-all-eligible/last.pt'
    monkeypatch.setattr(training,'full_pretraining_refit',refit)
    result=training.fold_pretraining(benchmark,None,np.arange(4),tmp_path,torch.device('cpu'),refit_all=True)
    assert result==tmp_path/'refit-all-eligible/last.pt' and called[0][0]==[0,1,2,3]
    assert training.fold_pretraining(benchmark,None,np.arange(4),tmp_path,torch.device('cpu'),refit_all=False)==tmp_path/'best.pt'
