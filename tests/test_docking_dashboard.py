"""Live exports never masquerade as passing/finalized docking assessments."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from bindra.manuscript import docking_dashboard as dashboard


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    case = {'pdb_id':'TEST', 'component':'LIG', 'target':'P12345',
            'folder':'TEST_LIG', 'sequence_sha256':'abc', 'eligible_kd_query_coverage':1}
    write(root/'docking/cases.json', {'cases':[case]})
    write(root/'docking/TEST_LIG/redocking.json', {'gate':{'passed':True, 'successful_search_seeds':2},
        'searches':[{'top1_RMSD_A':1.1}, {'top1_RMSD_A':1.4}, {'top1_RMSD_A':4.2}]})
    write(root/'status.json', {'state':'running', 'active_step':'docking'})
    write(root/'docking/summary.json', {'state':'native_redocking_complete', 'generated_assessment_complete':False})
    pairs = root/'generator/cohort/analog_pairs.parquet'
    pairs.parent.mkdir(parents=True)
    pd.DataFrame({'partition':['train'], 'seed_smiles':['C'], 'product_smiles':['CC']}).to_parquet(pairs)
    samples = root/'generator/structured/seed-20261001/evaluation/query/samples.parquet'
    samples.parent.mkdir(parents=True)
    pd.DataFrame({'sample_id':[0,1,2,3,4], 'smiles':['C','CCC','CCCC','CCCCC','CCCCCC'],
                  'raw_valid':[True]*5, 'seed_copy':[False]*5, 'duplicate':[False]*5}).to_parquet(samples)
    write(samples.with_name('manifest.json'), {'sequence_sha256':'abc'})
    return samples


def test_plan_matches_hash_selection_and_excludes_training_identity(tmp_path):
    samples = fixture(tmp_path)
    plan = dashboard.build_plan(tmp_path)
    assert len(plan['compounds']) == 4
    assert plan['compounds'][0]['arm'] == 'structured'
    expected = {hashlib.sha256(f'{samples}|{i}'.encode()).hexdigest()[:20] for i in (1,2,3,4)}
    assert {r['stem'] for r in plan['compounds']} == expected


def test_live_export_counts_do_not_finalize_or_claim_qc_pass(tmp_path):
    fixture(tmp_path)
    plan = dashboard.build_plan(tmp_path)
    folder = tmp_path/'docking/TEST_LIG'
    stem = plan['compounds'][0]['stem']
    (folder/f'{stem}-seed-20261001.pdbqt').write_text('pose')
    (folder/f'{stem}-seed-20261001-posebusters.csv').write_text('check\nFalse\n')
    (folder/'native-seed-20261001.pdbqt').write_text('native')
    (folder/'native-seed-20261001-posebusters.csv').write_text('native')
    result = dashboard.snapshot(tmp_path)
    assert result['phase'] == 'running'  # old native-only summary is not live status
    assert result['pose_exports'] == result['qc_exports'] == 1
    assert result['planned_searches'] == 12
    assert result['preparation_failures'] is None
    assert not result['generated_assessment_complete']
    assert result['cases'][0]['native_gate'] is True


def test_failed_native_gate_is_excluded_and_final_failures_retained(tmp_path):
    fixture(tmp_path)
    write(tmp_path/'docking/TEST_LIG/redocking.json', {'gate':{'passed':False}})
    assert dashboard.build_plan(tmp_path)['compounds'] == []
    write(tmp_path/'docking/summary.json', {'generated_assessment_complete':True,
        'generated':[{'failure':'3D embedding failed'}, {'searches':[{'failure':'Vina process failed'}]}]})
    result = dashboard.snapshot(tmp_path)
    assert result['phase'] == 'complete'
    assert result['preparation_failures'] == result['search_failures'] == 1
    assert result['planned_searches'] == 0


def test_changed_cases_invalidate_monitor_plan(tmp_path):
    fixture(tmp_path)
    dashboard.build_plan(tmp_path)
    write(tmp_path/'docking/cases.json', {'cases':[]})
    assert dashboard.snapshot(tmp_path)['planned_searches'] is None


def test_generator_summary_keeps_zero_recovery_and_seed_variation():
    telemetry = {'runs':[{'arm':'structured','label':'Structured','seed':s,
                          'sampled':True,'best_validation_loss':v} for s,v in ((1,1.),(2,1.2))],
                 'quality':[{'arm':'structured','seed':s,'stratum':'strict_davis_Kd',
                             'n_queries':5,'raw_validity':.9,'measured_analog_recovery':0.} for s in (1,2)]}
    row = dashboard.generator_summary(telemetry)[0]
    assert row['completed_seeds'] == 2
    assert row['loss_mean'] == pytest.approx(1.1)
    assert row['loss_sd'] == pytest.approx(.2/2**.5)
    assert row['strict_kd_recovery'] == 0.
    assert row['validity'] == .9
