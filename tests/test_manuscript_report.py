"""Regression guards for historical table schemas and matched generator budgets."""
import json
import pytest
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.literature import build_registry
from bindra.manuscript.supporting_report import generator_report,ARMS
from bindra.manuscript.protocol import SEEDS

def test_flat_historical_metrics_are_not_dropped(tmp_path,monkeypatch):
    table=tmp_path/'data'/'benchmarks'/'literature';table.mkdir(parents=True)
    write_json(table/'fixture.json',{'models':[{'name':'Fixture model','year':2019,'davis_mse':.42,'davis_ci':.8,
        'kiba_mse':.2,'citation':'Fixture doi:10.1234/fixture'}]})
    monkeypatch.chdir(tmp_path)
    registry=build_registry(tmp_path/'study')
    model=next(x for x in registry['models'] if x['name']=='Fixture model')
    assert model['davis']=={'mse':.42,'ci':.8}
    assert 'kiba' not in model and 'kiba_mse' not in model
    assert model['source']=='https://doi.org/10.1234/fixture'
    assert not model['split_identity_verified']
    ssm=next(x for x in registry['models'] if x['name']=='SSM-DTA')
    assert ssm['comparison_group']=='different_random_70_10_20'

def test_unmatched_generator_query_budgets_fail(tmp_path):
    query={'query':'q1','n_samples':100,'measured_analog_recovered':0,'measured_analogs_available':1}
    for arm in ARMS:
        for seed in SEEDS:
            row=dict(query,query='other' if arm=='uniform' else 'q1')
            write_json(tmp_path/'generator'/arm/f'seed-{seed}'/'evaluation.json',{'queries':[row]})
    with pytest.raises(ValueError,match='unmatched'):
        generator_report(tmp_path)


@pytest.mark.parametrize('final_seed_count',[3,5])
@pytest.mark.parametrize('user_selected',[False,True])
def test_single_seed_report_is_complete_without_seed_sd(tmp_path,monkeypatch,user_selected,final_seed_count):
    import numpy as np
    import pandas as pd
    from bindra.manuscript import protocol,report,supporting_report
    from test_manuscript_training import fixture
    benchmark,_=fixture();benchmark.frame['pair_id']=np.arange(12)
    benchmark.manifest['classification_threshold']=7.
    write_json(tmp_path/'execution_amendments.json',{'baseline_benchmark_seeds':[20261001],
        'benchmark_seeds':list(protocol.BENCHMARK_SEEDS)[:final_seed_count],
        'optimization':{'enabled':True},'supporting_experiments_deferred':True})
    write_json(tmp_path/'literature_registry.json',{'models':[]})
    directory=tmp_path/'davis/matched/bindra/seed-20261001'
    write_json(directory/'metrics.json',{'mse':.2,'rmse':.45,'mae':.3,'concordance_index':.9,
        'pearson':.9,'spearman':.9,'rm2_deepdta':.8,'average_precision':.9})
    pd.DataFrame({'pair_id':benchmark.test,'predicted':[7.,8.]}).to_parquet(directory/'test_predictions.parquet')
    if user_selected:
        write_json(tmp_path/'davis/optimization/selection.json',{'selected_by':'explicit user choice'})
        for seed in protocol.benchmark_seeds(tmp_path):
            target=tmp_path/f'davis/optimization/final/seed-{seed}'
            write_json(target/'metrics.json',json.loads((directory/'metrics.json').read_text()))
            pd.DataFrame({'pair_id':benchmark.test,'predicted':[7.,8.]}).to_parquet(target/'test_predictions.parquet')
    monkeypatch.setattr(protocol,'load_benchmark',lambda _:benchmark)
    monkeypatch.setattr(report,'paired_intervals',lambda *a,**k:{'fixture':True})
    monkeypatch.setattr(report,'literature_figures',lambda *a:None)
    monkeypatch.setattr(supporting_report,'supporting_report',lambda _:{'generator':{'complete':False},
        'structures':{'complete':False},'companion':{'complete':False},'fishing':{'status':'pending'}})
    report.build_report(tmp_path)
    summary=json.loads((directory.parent/'summary.json').read_text())
    assert summary['seeds']==[20261001]
    assert summary['mean_seed_metrics']['mse']=={'mean':.2,'SD':None}
    status=json.loads((tmp_path/'report_status.json').read_text())
    assert status['completed_final_comparisons']==(2 if user_selected else 1)
    assert status['pending']==([] if user_selected else [f'davis/bindra_optimized: 0/{final_seed_count} final seeds scored'])
    if user_selected:
        final=json.loads((tmp_path/'davis/optimization/final/summary.json').read_text())
        assert final['selection'].startswith('explicit user choice')
        assert final['evaluation_phase']=='user-selected candidate after truncated search'
        assert len(final['seeds'])==final_seed_count
        rows=pd.read_csv(tmp_path/'bindra_benchmark_summary.csv')
        assert rows.loc[rows.model=='bindra_optimized','selected_by'].iloc[0]=='explicit user choice'
