"""Prespecified replication budget and exact-identity completion gates."""
import json
import os
from collections import Counter

import pytest

from bindra.manuscript.generator_schedule import (
    ARMS, CONFIRMATION_ARMS, SEEDS, completion, load_schedule, required_runs, staged_schedule, full_schedule,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def declare(root):
    write(root/'generator/schedule.json', staged_schedule())
    return root/'generator'


def test_pilot_first_order_and_prespecified_replication(tmp_path):
    gen=declare(tmp_path)
    runs=required_runs(gen)
    assert runs[:6]==[(arm,20261001) for arm in ARMS]
    assert runs[6:]==[(arm,seed) for seed in (20261002,20261003) for arm in CONFIRMATION_ARMS]
    assert len(set(runs))==12
    counts=Counter(arm for arm,seed in runs)
    assert counts=={arm:3 if arm in CONFIRMATION_ARMS else 1 for arm in ARMS}
    assert all((r['evidence_tier']=='exploratory_single_seed') == (r['arm'] not in CONFIRMATION_ARMS)
               for r in load_schedule(gen)['runs'])
    assert not load_schedule(gen)['affinity_training_seeds_changed']


def test_legacy_budget_and_tamper_rejection(tmp_path):
    assert completion(tmp_path)['planned_fits']==18
    gen=declare(tmp_path)
    plan=staged_schedule();plan['runs'][0]['seed']=20261099
    write(gen/'schedule.json',plan)
    with pytest.raises(ValueError,match='modified generator schedule'):
        required_runs(gen)


def test_full_schedule_replication_order_counts_and_live_budget(tmp_path):
    from bindra.manuscript.generator_dashboard import snapshot
    gen=declare(tmp_path)
    write(gen/'schedule.json',full_schedule())
    write(gen/'query_selection.json',{'selected':50})
    runs=required_runs(gen)
    assert runs==[(arm,seed) for seed in SEEDS for arm in ARMS]
    assert len(set(runs))==18
    assert Counter(arm for arm,seed in runs)=={arm:3 for arm in ARMS}
    assert all(r['evidence_tier']=='replicated_confirmation' for r in load_schedule(gen)['runs'])
    result=snapshot(tmp_path)
    assert result['counts']['planned_runs']==18 and result['counts']['planned_draws']==90000
    assert all(row['planned_training_seeds']==3 for row in result['runs'])
    assert not completion(gen)['complete']


def test_twelve_completed_fits_cannot_pass_restored_eighteen_fit_gate(tmp_path,monkeypatch):
    from bindra.manuscript.followup_study import predecessor_gate
    import psutil
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:False)
    gen=declare(tmp_path)
    for arm,seed in required_runs(gen):write(gen/arm/f'seed-{seed}/complete.json',{})
    write(gen/'schedule.json',full_schedule())
    steps=('verify','prepare','structures','exposure','fishing','cache','generator','docking','report')
    write(tmp_path/'status.json',{'state':'complete','pid':999999,'steps':{key:{'state':'complete'} for key in steps}})
    write(tmp_path/'docking/summary.json',{'generated_assessment_complete':True})
    gate=predecessor_gate(tmp_path)
    assert not gate['passed'] and gate['completed_generator_fits']==12 and gate['planned_generator_fits']==18
    for arm,seed in required_runs(gen):write(gen/arm/f'seed-{seed}/complete.json',{})
    assert predecessor_gate(tmp_path)['passed']


def test_completion_requires_exact_planned_identities(tmp_path):
    gen=declare(tmp_path)
    for arm,seed in required_runs(gen):write(gen/arm/f'seed-{seed}/complete.json',{})
    assert completion(gen)=={'planned_fits':12,'completed_fits':12,'pending':[],'complete':True}
    (gen/'global/seed-20261003/complete.json').unlink()
    write(gen/'uniform/seed-20261003/complete.json',{})
    assert completion(gen)['pending']==[{'arm':'global','seed':20261003}]
    assert not completion(gen)['complete']


def test_live_monitor_follows_current_run_and_marks_parked_checkpoint(tmp_path):
    from bindra.manuscript.generator_dashboard import snapshot
    gen=declare(tmp_path)
    write(tmp_path/'status.json',{'pid':os.getpid(),'state':'running'})
    write(gen/'query_selection.json',{'selected':50})
    write(gen/'structured/seed-20261002/progress.json',{'epoch':1,'batch':20,'batches':20})
    write(gen/'active_run.json',{'arm':'global','seed':20261001,'phase':'training'})
    result=snapshot(tmp_path)
    assert result['counts']['planned_runs']==12
    assert result['counts']['planned_draws']==60000
    assert result['active']['arm']=='global'
    assert result['active']['phase']=='initializing'
    parked=next(row for row in result['runs'] if row['arm']=='structured' and row['seed']==20261002)
    assert parked['phase']=='deferred'
    write(tmp_path/'status.json',{'pid':os.getpid(),'state':'failed'})
    assert snapshot(tmp_path)['active']['phase']=='failed'


def test_followup_gate_and_pending_report_adopt_budget(tmp_path,monkeypatch):
    from bindra.manuscript.followup_study import predecessor_gate
    from bindra.manuscript.ensemble_results import generator_results
    import psutil
    gen=declare(tmp_path)
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:False)
    steps=('verify','prepare','structures','exposure','fishing','cache','generator','docking','report')
    write(tmp_path/'status.json',{'pid':999999,'state':'complete','steps':{key:{'state':'complete'} for key in steps}})
    write(tmp_path/'docking/summary.json',{'generated_assessment_complete':True})
    assert generator_results(tmp_path)['planned_fits']==12
    assert len(generator_results(tmp_path)['pending'])==12
    for arm,seed in required_runs(gen):write(gen/arm/f'seed-{seed}/complete.json',{})
    gate=predecessor_gate(tmp_path)
    assert gate['passed'] and gate['completed_generator_fits']==12 and gate['planned_generator_fits']==12


def test_runner_reuses_completed_first_fit_and_runs_other_initial_conditions_next(tmp_path,monkeypatch):
    import gzip
    from types import SimpleNamespace
    import pandas as pd
    from bindra.generation import ensemble_analog as runner
    import bindra.manuscript.focal_case as focal
    import bindra.manuscript.protocol as protocol
    gen=declare(tmp_path)
    completed=gen/'structured/seed-20261001/complete.json'
    write(completed,{'preserved':'existing-result'})
    original=completed.read_bytes()
    # A partially trained confirmation seed must remain parked, not take priority.
    write(gen/'structured/seed-20261002/progress.json',{'epoch':1})
    pairs=gen/'cohort/analog_pairs.parquet';pairs.parent.mkdir(parents=True)
    pd.DataFrame({'partition':['train'],'seed_smiles':['CC'],'product_smiles':['CCC']}).to_parquet(pairs)
    molecules=tmp_path/'molecules.gz'
    with gzip.open(molecules,'wt') as handle:handle.write('CC\n')
    pretraining=tmp_path/'pretraining.json'
    write(pretraining,{'molecules_file':str(molecules)})
    write(pairs.with_name('cohort_manifest.json'),{'ligand_pretraining_manifest':{'path':str(pretraining)}})
    monkeypatch.setattr(focal,'score',lambda *args:None)
    monkeypatch.setattr(protocol,'load_benchmark',lambda name:SimpleNamespace(frame=pd.DataFrame({'smiles':['CO'],'sequence':['AAA']})))
    monkeypatch.setattr(runner,'select_queries',lambda *args,**kwargs:(pd.DataFrame({'pair_id':['q']}),{'selected':1}))
    calls=[]
    class StopAtTrain(Exception):pass
    def train(*args,**kwargs):
        calls.append((kwargs['config'].arm,kwargs['config'].seed))
        raise StopAtTrain
    monkeypatch.setattr(runner,'train',train)
    with pytest.raises(StopAtTrain):
        runner.run_study(pairs,SimpleNamespace(checksum='fixed'),out=gen,sequence_lookup={})
    assert calls==[('global',20261001)]
    assert completed.read_bytes()==original
    assert json.loads((gen/'active_run.json').read_text())['stage']=='initial_comparison'


def test_reporting_keeps_single_seed_exploratory_and_seed_sd_unavailable(tmp_path):
    import pandas as pd
    from bindra.manuscript.ensemble_results import generator_results
    gen=declare(tmp_path)
    pd.DataFrame({'pair_id':['heldout-q']}).to_parquet(gen/'queries.parquet')
    for arm,seed in [('global',20261001),('global',20261002),('global',20261003),('uniform',20261001)]:
        folder=gen/arm/f'seed-{seed}'
        write(folder/'complete.json',{})
        write(folder/'evaluation.json',{'queries':[{'query':'heldout-q','n_samples':100,
            'endpoint':'Kd','primary_strict_kd':True,'series_component':'reserved-series',
            'raw_validity':.5+(seed-20261001)*.1}]})
    result=generator_results(tmp_path)
    assert result['completed_fits']==4 and not result['complete']
    uniform=next(row for row in result['summary'] if row['arm']=='uniform')
    assert uniform['n_training_seeds']==1 and uniform['seed_SD'] is None
    assert uniform['evidence_tier']=='exploratory_single_seed'
    global_only=next(row for row in result['summary'] if row['arm']=='global')
    assert global_only['n_training_seeds']==3 and global_only['seed_SD']==pytest.approx(.1)
    assert global_only['evidence_tier']=='replicated_confirmation'


def test_revision_gate_never_counts_historical_fits_and_rejects_escaping_paths(tmp_path):
    from bindra.manuscript.generator_schedule import resolve_root
    gen=declare(tmp_path)
    for arm,seed in required_runs(gen):write(gen/arm/f'seed-{seed}/complete.json',{})
    revision=gen/'revisions/compact-v1'
    write(revision/'revision.json',{'name':'Compact test revision'})
    write(revision/'schedule.json',staged_schedule())
    write(gen/'current_revision.json',{'schema':'bindra-generator-revision-pointer-v1','relative_path':'revisions/compact-v1'})
    assert resolve_root(gen)==revision.resolve()
    assert completion(gen)['completed_fits']==0 and not completion(gen)['complete']
    write(gen/'current_revision.json',{'schema':'bindra-generator-revision-pointer-v1','relative_path':'../outside'})
    with pytest.raises(ValueError,match='inside the revisions'):resolve_root(gen)
