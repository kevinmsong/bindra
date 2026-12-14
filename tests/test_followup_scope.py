"""Scope reductions affect execution/reporting without changing fit identities."""
import hashlib
import json

import pytest

from bindra.manuscript.followup_scope import effective_datasets, planned_final_fits


def amend(root, datasets):
    source = root/'study.json'
    source.write_text(json.dumps({'datasets':['davis','kiba','bindingdb']}))
    document = {'schema':'bindra-followup-scope-reduction-v1', 'datasets':datasets,
                'original_study_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    (root/'scope_amendment.json').write_text(json.dumps(document))
    return source


def test_explicit_davis_reduction_keeps_original_identity(tmp_path):
    source = amend(tmp_path, ['davis'])
    before = source.read_bytes()
    assert effective_datasets(tmp_path) == ('davis',)
    assert planned_final_fits(effective_datasets(tmp_path)) == 60
    assert source.read_bytes() == before


@pytest.mark.parametrize('datasets', [[], ['davis','davis'], ['new_dataset'], ['kiba','davis']])
def test_invalid_or_expanded_scope_is_rejected(tmp_path, datasets):
    amend(tmp_path, datasets)
    with pytest.raises(ValueError, match='subset|order'):
        effective_datasets(tmp_path)


def test_scope_rejects_changed_original_study(tmp_path):
    source = amend(tmp_path, ['davis'])
    source.write_text('{}')
    with pytest.raises(ValueError, match='different frozen study'):
        effective_datasets(tmp_path)


def test_unamended_historical_scope_is_unchanged(tmp_path):
    assert effective_datasets(tmp_path) == ('davis','kiba','bindingdb')
    assert planned_final_fits(effective_datasets(tmp_path)) == 150


def test_dashboard_only_counts_active_davis_protocols(tmp_path):
    from bindra.manuscript.followup_dashboard import snapshot
    amend(tmp_path, ['davis'])
    (tmp_path/'status.json').write_text(json.dumps({'steps':{
        'prepare/davis':{'state':'complete'}, 'prepare/kiba':{'state':'complete'},
        'prepare/bindingdb':{'state':'complete'}}}))
    result = snapshot(tmp_path)
    assert [d['dataset'] for d in result['datasets']] == ['davis']
    assert len(result['protocols']) == 5
    assert result['counts']['planned_final_fits'] == 60
    assert result['counts']['planned_feature_datasets'] == 1
    assert next(s for s in result['stages'] if s['name'] == 'prepare')['completed'] == 1


def test_report_only_requires_davis_comparisons(tmp_path):
    from bindra.manuscript.followup_report import report
    amend(tmp_path, ['davis'])
    result = report(tmp_path)
    assert result['datasets'] == ['davis']
    assert len(result['pending_comparisons']) == 5
    assert len(result['pending_classical_comparisons']) == 5
    assert not result['cross_dataset_protein_audit_required']


def test_execution_only_prepares_davis_after_scope_reduction(tmp_path, monkeypatch):
    from bindra.manuscript import followup_study, followup_data, pipeline
    source = amend(tmp_path, ['davis'])
    original = source.read_bytes()
    calls = []
    monkeypatch.setattr(followup_study, 'freeze', lambda root: None)
    monkeypatch.setattr(pipeline, 'archive_source', lambda root: {})
    monkeypatch.setattr(followup_data, 'prepare_dataset', lambda dataset, out: calls.append(dataset))
    result = followup_study.run(tmp_path, stage='prepare')
    assert calls == ['davis']
    assert result['datasets'] == ['davis']
    assert source.read_bytes() == original


def execution_amendment(root):
    value={'schema':'bindra-followup-execution-reduction-v1',
           'original_study_sha256':hashlib.sha256((root/'study.json').read_bytes()).hexdigest(),
           'protocols':['warm','cold_drug','cold_protein'],
           'ranking':False,'classical':False,'explain':False,
           'deferred_work':['cold-both','scaffold','ranking sweep','classical sweeps','expanded attribution']}
    (root/'execution_amendment.json').write_text(json.dumps(value))
    return value


def test_trimmed_execution_keeps_core_protocols_and_reduces_budget(tmp_path):
    from bindra.manuscript.followup_scope import effective_execution
    amend(tmp_path, ['davis'])
    execution_amendment(tmp_path)
    result=effective_execution(tmp_path)
    assert result['protocols'] == ['warm','cold_drug','cold_protein']
    assert planned_final_fits(('davis',),result['protocols']) == 42
    assert not any(result[k] for k in ('ranking','classical','explain'))


@pytest.mark.parametrize('protocols', [['cold_drug'],['warm','warm'],['warm','unknown'],['cold_drug','warm']])
def test_trimmed_protocols_must_keep_warm_and_valid_order(tmp_path, protocols):
    from bindra.manuscript.followup_scope import effective_execution
    amend(tmp_path, ['davis'])
    value=execution_amendment(tmp_path)
    value['protocols']=protocols
    (tmp_path/'execution_amendment.json').write_text(json.dumps(value))
    with pytest.raises(ValueError,match='protocol'):
        effective_execution(tmp_path)


def test_deferred_work_is_not_required_or_mislabeled_complete(tmp_path,monkeypatch):
    from bindra.manuscript.followup_dashboard import snapshot
    from bindra.manuscript.followup_report import report
    from bindra.manuscript import followup_explanation_report
    amend(tmp_path, ['davis'])
    execution_amendment(tmp_path)
    monkeypatch.setattr(followup_explanation_report,'report',lambda root:pytest.fail('deferred attribution must not run'))
    result=report(tmp_path)
    assert len(result['pending_comparisons']) == 3
    assert result['pending_classical_comparisons'] == []
    assert not result['ranking_required'] and not result['explanations_required']
    assert not result['ranking_study_complete'] and not result['explanations_complete']
    assert result['deferred_work']
    live=snapshot(tmp_path)
    assert len(live['protocols']) == 3
    assert live['counts']['planned_final_fits'] == 42
    assert next(s for s in live['stages'] if s['name']=='explain')['state'] == 'deferred'
