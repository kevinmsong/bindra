"""Dashboard estimates and results must remain separate, complete and read-only."""
import json
from pathlib import Path
import numpy as np
import torch
import pytest
from scripts import dashboard_data as display
from scripts import training_progress as progress


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def test_eta_waits_for_measurements_and_counts_saved_work(tmp_path):
    path=tmp_path/'history.json'
    pulse={'completed_epoch':3,'epoch_cap':10,'pairs_processed':50,'pairs_total':100,'phase':'training','process_alive':True}
    current={'path':str(path),'telemetry':pulse,'final':True,'model':'bindra'}
    seeds=[{'trained':False,'completed_epochs':3},{'trained':False,'completed_epochs':0}]
    write(path,{'history':[{'seconds':60},{'seconds':60}]})
    assert display.timing(current,seeds)['current_seed_remaining_seconds'] is None
    write(path,{'history':[{'seconds':60}]*3})
    t=display.timing(current,seeds)
    assert t['current_seed_remaining_seconds']==6.5*60
    assert t['all_baseline_training_remaining_seconds']==16.5*60
    pulse.update(process_alive=False)
    assert display.timing(current,seeds)['current_seed_remaining_seconds']==7*60


def test_metrics_never_summarize_partial_or_missing_prediction_exports(tmp_path):
    seeds=[1,2,3,4,5]
    for seed in seeds:
        path=tmp_path/f'seed-{seed}'
        write(path/'metrics.json',{'mse':seed/10,'concordance_index':.8})
        if seed<5:(path/'test_predictions.parquet').write_bytes(b'fixture')
    rows=display.seed_rows(tmp_path,seeds,122,None)
    assert sum(r['scored'] for r in rows)==4
    assert display.metric_summary(rows) is None
    (tmp_path/'seed-5/test_predictions.parquet').write_bytes(b'fixture')
    rows=display.seed_rows(tmp_path,seeds,122,None)
    summary=display.metric_summary(rows)
    assert abs(summary['mse']['mean']-.3)<1e-12
    assert summary['mse']['sd']>0 and summary['mae'] is None


def test_saved_page_escapes_untrusted_text_and_remains_self_contained(tmp_path,monkeypatch):
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    s=progress.snapshot(tmp_path);s['error']='</script><script>alert(1)</script>'
    page=progress.page(s,[])
    assert '</script><script>alert(1)' not in page
    assert '\\u003c/script>' in page
    assert '__INITIAL__' not in page and 'https://cdn' not in page
    assert 'fetch(' in page and 'test_summary' in page
    assert 'BINDRA · Davis study' in page and 'Â·' not in page


def test_dashboard_reads_do_not_advance_training_random_streams(tmp_path):
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    torch.manual_seed(40);np.random.seed(40)
    a=torch.get_rng_state().clone();b=np.random.get_state()
    snapshot=progress.snapshot(tmp_path)
    assert snapshot['dashboard_revision']==3
    assert torch.equal(a,torch.get_rng_state())
    after=np.random.get_state()
    assert np.array_equal(b[1],after[1]) and b[2:]==after[2:]


def test_final_seed_milestones_identify_the_seed():
    run={'dataset':'davis','model':'bindra','seed':20261001,'complete':False}
    before={'state':'running','trials':[],'final_runs':[]}
    after={'state':'running','trials':[],'final_runs':[run]}
    assert any('Started full-pool' in message and '20261001' in message for message in progress.changes(before,after))


def test_single_seed_baseline_has_no_seed_sd_and_keeps_five_optimized_rows(tmp_path):
    write(tmp_path/'execution_amendments.json',{'baseline_benchmark_seeds':[20261001]})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    directory=tmp_path/'davis/matched/bindra/seed-20261001'
    write(directory/'metrics.json',{'mse':.2,'concordance_index':.9})
    (directory/'test_predictions.parquet').write_bytes(b'fixture')
    d=progress.snapshot(tmp_path)['dashboard']
    assert len(d['seed_rows'])==1 and len(d['optimized_seed_rows'])==5
    assert d['test_summary']['mse']=={'mean':.2,'sd':None}
    assert d['stages'][1]['total']==1 and d['stages'][3]['total']==5


def test_candidate_display_ranks_only_completed_screen_validation(tmp_path):
    specs=[{'id':f'candidate-{i:03d}','architecture':'wider192','config':{'learning_rate':.00015,'dropout':.1}} for i in range(3)]
    write(tmp_path/'candidates.json',{'candidates':specs})
    screens=[{'candidate':specs[0],'state':'complete','validation_mse':.3,'test_mse':.01},
        {'candidate':specs[1],'state':'complete','validation_mse':.2,'test_mse':999}]
    confirmed=[{'candidate':specs[1],'fold_mse':[.2]*5}]
    write(tmp_path/'confirmation/candidate-001/fold-0/complete.json',{})
    rows=display.candidate_rows(tmp_path,screens,confirmed,{'candidates':[specs[1]]},None,
        {'candidate':'candidate-002','phase':'screening'},'running')
    assert [r['screen_rank'] for r in rows]==[2,1,None]
    assert rows[1]['confirmation_mean_mse']==.2 and rows[1]['confirmation_folds']==1
    assert rows[1]['promoted'] and rows[2]['active'] and rows[2]['status']=='Screening'
    assert rows[2]['screening_validation_mse'] is None
    rows=display.candidate_rows(tmp_path,screens,[],{},None,{'candidate':'candidate-002','phase':'screening'},'paused')
    assert rows[2]['status']=='Paused'


def test_handoff_distinguishes_training_test_export_and_optimization(tmp_path):
    write(tmp_path/'execution_amendments.json',{'baseline_benchmark_seeds':[20261001],
        'skipped_initial_benchmark_seeds':[20261002,20261003,20261004,20261005]})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    directory=tmp_path/'davis/matched/bindra/seed-20261001'
    d=progress.snapshot(tmp_path)['dashboard']
    assert 'Finish the 1-seed' in d['handoff']['message']
    assert not d['handoff']['automatic'] and len(d['handoff']['skipped_initial_seeds'])==4
    write(directory/'complete.json',{})
    assert 'Export official-test results' in progress.snapshot(tmp_path)['dashboard']['handoff']['message']
    write(directory/'metrics.json',{'mse':.2});(directory/'test_predictions.parquet').write_bytes(b'fixture')
    assert 'next scheduled stage' in progress.snapshot(tmp_path)['dashboard']['handoff']['message']


def test_literature_gaps_require_completed_test_summaries():
    literature=[{'name':'DeepDTA','mse':.261,'ci':.878,'comparison_group':'official_fold_files_verified_selection_qualified'},
        {'name':'HGTDP-DTA','mse':.142,'ci':.91,'comparison_group':'affinity_graph_and_predicted_contacts'},
        {'name':'NHGNN-DTA','mse':.196,'comparison_group':'protocol_unverified'}]
    rows=display.literature_milestones(literature,None,None)
    assert all(r['initial_mse_gap'] is None and r['optimized_mse_gap'] is None for r in rows)
    rows=display.literature_milestones(literature,{'mse':{'mean':.25,'sd':None}},None)
    assert abs(rows[0]['initial_mse_gap']+.011)<1e-10
    assert rows[-1]['qualification']=='Additional affinity graph / predicted contacts'
    assert all(r['optimized_mse_gap'] is None for r in rows)
    assert any(r['qualification']=='Different split / unverified protocol' for r in rows)


def test_optimization_curve_exports_keep_training_validation_and_epochs(tmp_path):
    write(tmp_path/'screening/candidate-000/fold-0/history.json',{'history':[
        {'epoch':0,'training_mse':.4,'validation_mse':.5},{'epoch':1,'training_mse':.3,'validation_mse':.45}]})
    write(tmp_path/'final/seed-20261001/history.json',{'history':[
        {'epoch':0,'training_mse':.4,'validation_mse':None}]})
    curves=display.optimization_curves(tmp_path)
    assert len(curves)==2
    assert curves[0]['history'][1]=={'epoch':2,'training_mse':.3,'validation_mse':.45}
    assert curves[0]['fold']==1 and not curves[0]['final']
    assert curves[1]['final'] and curves[1]['seed']==20261001
    assert curves[1]['history'][0]['validation_mse'] is None


def test_completed_candidates_remain_in_history_when_active_trial_changes(tmp_path):
    directory=tmp_path/'davis/optimization'
    specs=[{'id':f'candidate-{i:03d}','architecture':'wider192','config':{'learning_rate':.0001,'dropout':.1}} for i in range(4)]
    write(directory/'candidates.json',{'candidates':specs})
    write(directory/'screening_results.json',{'records':[
        {'candidate':specs[0],'state':'complete','validation_mse':.25,'epochs':58},
        {'candidate':specs[1],'state':'complete','validation_mse':.29,'epochs':60}]})
    for spec in specs[:2]:
        write(directory/'screening'/spec['id']/'fold-0/history.json',{'history':[
            {'epoch':0,'training_mse':.4,'validation_mse':.5},
            {'epoch':1,'training_mse':.2,'validation_mse':.25},
            {'epoch':2,'training_mse':.1,'validation_mse':.3}]})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    d=progress.snapshot(tmp_path)['dashboard']['optimization']
    assert [r['id'] for r in d['tested_candidates']]==['candidate-000','candidate-001']
    previous=d['tested_candidates'][1]
    assert previous['screening_epochs']==60 and previous['screening_validation_mse']==.29
    assert previous['screening_best_epoch']==2 and previous['screening_curve_path'].endswith('history.json')
    screens=json.loads((directory/'screening_results.json').read_text())['records']
    first=display.candidate_rows(directory,screens,[],{},None,{'candidate':'candidate-002','phase':'screening'},'running')
    later=display.candidate_rows(directory,screens,[],{},None,{'candidate':'candidate-003','phase':'screening'},'running')
    assert first[1]==later[1]


def test_screening_cutoff_updates_budget_and_retains_skipped_rows(tmp_path):
    write(tmp_path/'execution_amendments.json',{'optimization':{'screening_stop_after_candidate':'candidate-019'}})
    directory=tmp_path/'davis/optimization'
    write(directory/'candidates.json',{'candidates':[{'id':f'candidate-{i:03d}','architecture':'wider192','config':{}} for i in range(36)]})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    d=progress.snapshot(tmp_path)['dashboard']
    assert d['optimization']['screening_total']==20 and d['stages'][2]['total']==20
    assert len(d['optimization']['skipped_candidates'])==16
    assert d['optimization']['candidates'][19]['status']=='Queued'
    assert d['optimization']['candidates'][20]['status']=='Skipped by request'
    assert len(d['optimized_seed_rows'])==5


@pytest.mark.parametrize('fold_count',[3,5])
def test_top_five_confirmation_retains_original_promotion_and_skipped_results(tmp_path,fold_count):
    write(tmp_path/'execution_amendments.json',{'optimization':{'confirmation_candidate_count':5,'confirmation_folds':list(range(fold_count))}})
    directory=tmp_path/'davis/optimization'
    specs=[{'id':f'candidate-{i:03d}','architecture':'wider192','config':{}} for i in range(8)]
    write(directory/'candidates.json',{'candidates':specs})
    write(directory/'promotion.json',{'candidates':specs})
    write(directory/'screening_results.json',{'records':[{'candidate':c,'state':'complete','validation_mse':.2+i/100,'epochs':60} for i,c in enumerate(specs)]})
    write(directory/'confirmation/candidate-000/fold-0/complete.json',{})
    write(directory/'confirmation/candidate-007/fold-0/complete.json',{})
    write(directory/'confirmation/candidate-000/fold-4/complete.json',{})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    original=(directory/'promotion.json').read_bytes()
    d=progress.snapshot(tmp_path)['dashboard']['optimization']
    assert d['confirmation_candidate_count']==5 and d['confirmation_folds_total']==5*fold_count
    assert d['confirmation_folds_done']==(1 if fold_count==3 else 2)
    assert len([c for c in d['candidates'] if c['promoted']])==5
    assert d['candidates'][5]['status']=='Confirmation skipped'
    assert len(d['tested_candidates'])==8
    assert (directory/'promotion.json').read_bytes()==original


def test_three_fold_candidate_mean_requires_all_same_declared_folds(tmp_path):
    candidate={'id':'candidate-000','architecture':'wider192','config':{}}
    write(tmp_path/'candidates.json',{'candidates':[candidate]})
    confirmed=[{'candidate':candidate,'fold_mse':[.2,.3,.4],'fold_ids':[0,1,2]}]
    rows=display.candidate_rows(tmp_path,[],confirmed,{},None,None,'paused',(0,1,2))
    assert abs(rows[0]['confirmation_mean_mse']-.3)<1e-10
    confirmed[0]['fold_ids']=[0,1,4]
    assert display.candidate_rows(tmp_path,[],confirmed,{},None,None,'paused',(0,1,2))[0]['confirmation_mean_mse'] is None


def test_user_selected_single_candidate_has_three_fits_and_explicit_handoff(tmp_path):
    write(tmp_path/'execution_amendments.json',{'optimization':{'confirmation_candidate_count':1,
        'confirmation_folds':[0,1,2],'selected_candidate_id':'candidate-000'}})
    directory=tmp_path/'davis/optimization'
    specs=[{'id':f'candidate-{i:03d}','architecture':'wider192','config':{}} for i in range(8)]
    write(directory/'candidates.json',{'candidates':specs});write(directory/'promotion.json',{'candidates':specs})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    d=progress.snapshot(tmp_path)['dashboard']
    assert d['optimization']['confirmation_folds_total']==3
    assert d['optimization']['requested_candidate_id']=='candidate-000'
    assert 'selected explicitly by the user' in d['handoff']['message']
    assert len(d['optimized_seed_rows'])==5


def test_three_seed_summary_waits_for_third_and_ignores_extra_seeds(tmp_path):
    write(tmp_path/'execution_amendments.json',{'benchmark_seeds':[20261001,20261002,20261003],
        'baseline_benchmark_seeds':[20261001]})
    write(tmp_path/'status.json',{'state':'paused','steps':{}})
    directory=tmp_path/'davis/optimization/final'
    for seed,value in [(20261001,.3),(20261002,.4),(20261004,.00001)]:
        path=directory/f'seed-{seed}';write(path/'metrics.json',{'mse':value})
        (path/'test_predictions.parquet').write_bytes(b'fixture')
    d=progress.snapshot(tmp_path)['dashboard']
    assert len(d['optimized_seed_rows'])==3 and d['optimized_test_summary'] is None
    path=directory/'seed-20261003';write(path/'metrics.json',{'mse':.5});(path/'test_predictions.parquet').write_bytes(b'fixture')
    d=progress.snapshot(tmp_path)['dashboard']
    assert abs(d['optimized_test_summary']['mse']['mean']-.4)<1e-10
    assert d['stages'][3]['total']==3 and d['optimized_test_summary']['mse']['sd']>0
