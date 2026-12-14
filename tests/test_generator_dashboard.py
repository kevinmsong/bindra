"""Metadata-only monitoring, phase handling, and honest sampling summaries."""
import json
import os
from pathlib import Path
from threading import Thread
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import pytest
from bindra.manuscript import generator_dashboard as monitor


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def setup(root):
    write(root/'status.json', {'state':'running','pid':os.getpid(),'active_step':'generator'})
    write(root/'generator/query_selection.json', {'selected':2})
    write(root/'device.json', {'selected':'cuda:1','description':'cuda:1 (RTX 5060 Ti, 12 of 15.9 GiB free)'})
    folder=root/'generator/structured/seed-20261001'
    write(folder/'history.json', {'config':{'epochs':20,'patience':3},'history':[
        {'epoch':1,'training_loss':1.5,'validation_loss':1.4,'training_seconds':100,'pairs_per_second':32},
        {'epoch':2,'training_loss':1.1,'validation_loss':1.2,'training_seconds':90,'pairs_per_second':36}]})
    write(folder/'progress.json', {'state':'training','epoch':3,'batch':10,'batches':10,'pairs':320,'epochs':20})
    return folder


def test_finished_training_pass_is_validation_not_a_stuck_training_batch(tmp_path):
    setup(tmp_path)
    result=monitor.snapshot(tmp_path)
    active=result['active']
    assert active['phase']=='validation_or_checkpoint'
    assert active['epochs_saved']==2 and active['epoch']==3
    assert active['best_validation_loss']==1.2 and active['best_epoch']==2
    assert active['latest_training_loss']==1.1
    assert active['median_training_seconds']==95
    assert active['validation_change_from_epoch1_pct']==pytest.approx(100*(1.4-1.2)/1.4)
    assert result['counts']['planned_draws']==3600
    assert result['counts']['training_complete']==0
    assert result['quality']==[] and result['quality_state']=='NOT_EVALUATED'
    assert result['gpu']=={'selected':'cuda:1','name':'RTX 5060 Ti'}
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('state', ['paused','failed'])
def test_paused_or_failed_sampling_is_not_displayed_as_running(tmp_path,state):
    folder=setup(tmp_path)
    write(folder/'training_complete.json',{'epochs':2})
    write(tmp_path/'status.json',{'state':state,'pid':os.getpid()})
    result=monitor.snapshot(tmp_path)
    assert result['active']['phase']==state
    assert result['counts']['training_complete']==1
    assert result['counts']['sampling_complete']==0


def test_sampling_counts_only_committed_draws_and_keeps_endpoint_strata_separate(tmp_path):
    folder=setup(tmp_path)
    write(folder/'training_complete.json',{'epochs':2})
    write(folder/'evaluation/q1/complete.json',{'n_samples':100})
    write(folder/'evaluation/q2/complete.json',{'n_samples':100})
    write(folder/'evaluation/q3/manifest.json',{'n_requested':100})
    write(folder/'evaluation.json',{'arm':'structured','seed':20261001,'queries':[
        {'endpoint':'Kd','primary_strict_kd':True,'n_samples':100,'raw_validity':.8,
         'training_novelty':0.,'measured_analog_recovery':0.},
        {'endpoint':'Ki','primary_strict_kd':False,'n_samples':100,'raw_validity':.2,
         'training_novelty':None,'measured_analog_recovery':None}]})
    result=monitor.snapshot(tmp_path)
    assert result['active']['phase']=='sampling'
    assert result['counts']['samples_exported']==200
    assert result['counts']['quality_evaluated_query_runs']==2
    quality={q['stratum']:q for q in result['quality']}
    assert quality['strict_davis_Kd']['raw_validity']==.8
    assert quality['Ki']['raw_validity']==.2
    assert quality['strict_davis_Kd']['training_novelty']==0.
    assert quality['Ki']['training_novelty'] is None
    assert quality['strict_davis_Kd']['measured_analog_recovery']==0.
    assert quality['strict_davis_Kd']['recovery_eligible_queries']==1
    assert quality['Ki']['recovery_eligible_queries']==0


def test_query_means_are_descriptive_not_draw_weighted(tmp_path):
    folder=setup(tmp_path)
    write(folder/'evaluation.json',{'arm':'structured','seed':20261001,'queries':[
        {'endpoint':'Kd','primary_strict_kd':True,'n_samples':100,'raw_validity':1.},
        {'endpoint':'Kd','primary_strict_kd':True,'n_samples':50,'raw_validity':0.}]})
    row=monitor.snapshot(tmp_path)['quality'][0]
    assert row['raw_validity']==.5 and row['n_draws']==150
    assert row['n_queries']==2


def test_completed_training_and_sampling_have_distinct_counts(tmp_path):
    folder=setup(tmp_path)
    write(folder/'training_complete.json',{})
    write(folder/'complete.json',{})
    result=monitor.snapshot(tmp_path)
    assert result['runs'][0]['phase']=='complete'
    assert result['counts']['training_complete']==result['counts']['sampling_complete']==1


def test_finalized_reports_supply_draw_counts_without_query_marker_scans(tmp_path, monkeypatch):
    folder=setup(tmp_path)
    write(folder/'complete.json',{})
    write(folder/'evaluation.json',{'arm':'structured','seed':20261001,'queries':[
        {'endpoint':'Kd','n_samples':100,'raw_validity':1.}]})
    original=Path.glob
    def guarded(path,pattern):
        if path == folder/'evaluation':
            raise AssertionError('immutable completed runs must not rescan query markers')
        return original(path,pattern)
    monkeypatch.setattr(Path,'glob',guarded)
    result=monitor.snapshot(tmp_path)
    assert result['counts']['samples_exported']==100
    assert result['runs'][0]['sampled_queries']==1


def test_mismatched_evaluation_identity_is_excluded(tmp_path):
    folder=setup(tmp_path)
    write(folder/'evaluation.json',{'arm':'seed_only','seed':20261001,'queries':[{'endpoint':'Kd','raw_validity':1.}]})
    result=monitor.snapshot(tmp_path)
    assert result['quality']==[]
    assert 'identity mismatch' in result['issues'][0]


def test_missing_study_is_pending_without_fabricated_losses(tmp_path):
    result=monitor.snapshot(tmp_path)
    assert len(result['runs'])==18
    assert result['active']['best_validation_loss'] is None
    assert result['counts']['planned_draws'] is None
    assert result['counts']['samples_exported']==0


def test_live_followup_route_reads_current_metadata_without_model_loads(tmp_path):
    from bindra.manuscript.followup_dashboard import make_handler
    old=tmp_path/'old';folder=setup(old)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(tmp_path/'new',predecessor=old))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        url=f'http://127.0.0.1:{server.server_port}'
        first=json.loads(urlopen(url+'/generator.json').read())
        assert first['active']['epoch']==3
        write(folder/'progress.json',{'epoch':4,'batch':2,'batches':10})
        assert json.loads(urlopen(url+'/generator.json').read())['active']['epoch']==4
        html=urlopen(url).read().decode()
        assert 'gm-chart' in html and 'gm-quality' in html
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
