"""Progress reporting must preserve protocol boundaries and training RNG."""
import json
import os
from datetime import datetime, timezone
import numpy as np
import torch
from bindra.manuscript.live import TrainingProgress
from scripts import training_progress as progress


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def state(root, monkeypatch):
    write(root/'status.json', {'state':'running','pid':123,'active_step':'davis_bindra'})
    monkeypatch.setattr(progress, 'worker_alive', lambda pid: bool(pid))


def test_partial_folds_do_not_become_a_five_fold_score(tmp_path, monkeypatch):
    state(tmp_path, monkeypatch)
    for f in range(4):
        directory=tmp_path/'davis/matched/bindra/tuning-0'/f'fold-{f}'
        write(directory/'history.json', {'config':{'learning_rate':.0001,'dropout':.1},
            'history':[{'epoch':0,'training_mse':.1,'validation_mse':(f+1)/10,'seconds':1}]})
        write(directory/'complete.json', {})
    s=progress.snapshot(tmp_path)
    c=next(c for c in s['configurations'] if c['dataset']=='davis' and c['model']=='bindra' and c['configuration']==1)
    assert c['folds_complete']==4 and c['mean_validation_mse'] is None
    directory=tmp_path/'davis/matched/bindra/tuning-0/fold-4'
    write(directory/'history.json', {'config':{'learning_rate':.0001,'dropout':.1},
        'history':[{'epoch':0,'training_mse':.1,'validation_mse':.5,'seconds':1}]})
    write(directory/'complete.json', {})
    c=next(c for c in progress.snapshot(tmp_path)['configurations'] if c['dataset']=='davis' and c['model']=='bindra' and c['configuration']==1)
    assert np.isclose(c['mean_validation_mse'], .3)


def test_live_first_epoch_has_no_invented_validation_metric(tmp_path, monkeypatch):
    state(tmp_path, monkeypatch)
    directory=tmp_path/'davis/matched/bindra/tuning-0/fold-0'
    write(directory/'progress.json', {'pid':123,'phase':'training','epoch':1,'completed_epoch':0,
        'updated_at':datetime.now(timezone.utc).isoformat(),'config':{'learning_rate':.0001,'dropout':.1},
        'batches_completed':3,'batches_total':100,'pairs_processed':192,'pairs_total':20036})
    s=progress.snapshot(tmp_path)
    assert s['current']['latest_epoch']==0
    assert s['current']['best_validation_mse'] is None
    assert s['current']['telemetry']['batches_completed']==3
    assert 'fetch' in progress.page(s, [])
    before=progress.snapshot(tmp_path)
    write(directory/'history.json', {'config':{'learning_rate':.0001,'dropout':.1},
        'history':[{'epoch':0,'training_mse':.4,'validation_mse':.5,'seconds':1}]})
    assert any('New best' in e for e in progress.changes(before, progress.snapshot(tmp_path)))


def test_telemetry_does_not_advance_random_streams(tmp_path):
    torch.manual_seed(17);np.random.seed(17)
    torch_before=torch.get_rng_state().clone();numpy_before=np.random.get_state()
    pulse=TrainingProgress(tmp_path/'progress.json', dataset='davis')
    pulse.update(force=True, phase='training', epoch=1, pairs_processed=64)
    pulse.update(force=True, phase='validation')
    assert torch.equal(torch_before, torch.get_rng_state())
    after=np.random.get_state()
    assert numpy_before[0]==after[0] and np.array_equal(numpy_before[1],after[1])
    assert numpy_before[2:]==after[2:]
    assert json.loads((tmp_path/'progress.json').read_text())['pid']==os.getpid()


def test_removed_datasets_and_global_baselines_leave_thirty_tuning_trials(tmp_path, monkeypatch):
    state(tmp_path, monkeypatch)
    write(tmp_path/'execution_amendments.json', {'models_to_train':['bindra']})
    # Historical optional artifacts must not inflate the active schedule.
    directory=tmp_path/'davis/matched/bindra_global/tuning-0/fold-0'
    write(directory/'history.json', {'config':{}, 'history':[{'epoch':0,'training_mse':.1,'validation_mse':.2}]})
    write(directory/'complete.json', {})
    s=progress.snapshot(tmp_path)
    assert s['total_tuning_trials']==30 and s['completed_tuning_trials']==0
    assert {(g['dataset'],g['model']) for g in s['groups']}=={('davis','bindra')}
    assert s['groups'][0]['final_test_seeds_total']==5


def test_discontinued_configuration_is_retained_outside_active_counts(tmp_path,monkeypatch):
    state(tmp_path,monkeypatch)
    write(tmp_path/'execution_amendments.json',{'initial_configuration_ids':[1,2,3,4,6]})
    for number in [4,5]:
        directory=tmp_path/f'davis/matched/bindra/tuning-{number}/fold-0'
        write(directory/'progress.json',{'pid':321,'config':{},'epoch':2,'updated_at':datetime.now(timezone.utc).isoformat()})
    s=progress.snapshot(tmp_path)
    assert s['total_tuning_trials']==25
    assert s['current']['configuration']==6
    assert len(s['discontinued_trials'])==1 and s['discontinued_trials'][0]['configuration']==5
