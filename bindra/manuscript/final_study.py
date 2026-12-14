"""Versioned replacement studies using the two validation-retained ensembles.

Old studies stay as audit records; only this root supplies active case results.
Benchmark test exports are frozen and never choose replacement models or queries.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .artifacts import sha256,timestamp,write_json
from .final_session import FinalEnsembleSession,freeze_manifest

ROOT=Path('runs/manuscript/20261023/final-model-studies')
SOURCE=Path('runs/manuscript/20261018/architecture-generalization')
HISTORICAL=Path('runs/manuscript/20261017/ensemble-case-studies')
STAGES=('prepare','verify','features','structures','bond_controls','exposure','fishing_primary',
        'fishing_attention','focal','generator_cache','bond_edits','generator','docking','report')


def freeze_execution(root):
    from .ensemble_cases import lock_json
    files=('final_study.py','final_session.py','final_features.py','bond_validation.py','bond_control_reaudit.py',
           'ensemble_cases.py','ensemble_study.py','ensemble_docking.py','speed.py')
    identity={str(Path(__file__).with_name(name).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__).with_name(name)):
              sha256(Path(__file__).with_name(name)) for name in files}
    lock_json(Path(root)/'execution_identity.json',{'schema':'bindra-final-execution-v1','implementation_sha256':identity,
        'resumption':'identical sources, frozen ensemble identities and generator training manifests required'})


@contextmanager
def gpu_worker_lease():
    from .followup_study import acquire_worker_lock
    import psutil
    modules=('bindra.manuscript.final_study','bindra.manuscript.followup_study',
             'bindra.manuscript.ensemble_study','bindra.manuscript.pipeline')
    ancestors={p.pid for p in psutil.Process().parents()}
    for process in psutil.process_iter(['pid','cmdline']):
        if process.pid in ancestors or process.pid==os.getpid():continue
        args=process.info['cmdline'] or []
        if any(module in args for module in modules):raise RuntimeError(f'Another study worker is active: {process.pid}')
    path=Path('runs/manuscript/gpu-worker.lock');path.parent.mkdir(parents=True,exist_ok=True)
    acquire_worker_lock(path)
    try:yield
    finally:path.unlink(missing_ok=True)


def read(path,default=None):
    path=Path(path);return json.loads(path.read_text()) if path.exists() else default


def copy_input(source,destination,records):
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise ValueError('required frozen input missing: '+str(source))
    digest=sha256(source);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if sha256(destination)!=digest:raise ValueError('frozen replacement input changed: '+str(destination))
    else:shutil.copyfile(source,destination)
    records.append({'source':str(source.resolve()),'path':str(destination.resolve()),'sha256':digest})


def prepare(root=ROOT):
    from .followup_confirmation import decision
    from .winner_publication import retained_roles
    from .generator_schedule import full_schedule
    from bindra.generation.ensemble_analog import compact_config
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    roles=retained_roles(decision(SOURCE,required=True));records=[]
    manifests={}
    panel=read(HISTORICAL/'structures/prepared.json')
    for role,folder in (('BINDRA','primary'),('BINDRA-iBAM','attention')):
        branch=root/folder;branch.mkdir(exist_ok=True)
        manifests[folder]=freeze_manifest(SOURCE,branch/'ensemble.json',roles[role])
        for name in ('panel.json','prepared.json','sequences.txt'):
            copy_input(HISTORICAL/'structures'/name,branch/'structures'/name,records)
        for case in panel['complexes']:
            for name in ('mapping.json','contacts.npz'):
                copy_input(HISTORICAL/'structures'/case['folder']/name,branch/'structures'/case['folder']/name,records)
        for name in ('policy.json','prepared.json','queries.json','pools.parquet','classified.parquet','measurements.parquet'):
            if (HISTORICAL/'fishing'/name).exists():copy_input(HISTORICAL/'fishing'/name,branch/'fishing'/name,records)
        for name in ('manifest.json','classified.parquet','endpoint_shortfalls.json','assay_observations.parquet'):
            if (HISTORICAL/'focal_fak1'/name).exists():copy_input(HISTORICAL/'focal_fak1'/name,branch/'focal_fak1'/name,records)
        for name in ('chemical_reference.parquet','reference.json'):
            copy_input(HISTORICAL/'exposure'/name,branch/'exposure'/name,records)
        # Attach unchanged official test predictions to their exact model role.
        base=SOURCE/'experiments/davis/warm'/roles[role]
        copy_input(base/'ensemble_predictions.parquet',branch/'verification/frozen_test_predictions.parquet',records)
        copy_input(base/'summary.json',branch/'verification/frozen_test_summary.json',records)
    attention=root/'attention'
    for path in (HISTORICAL/'generator/cohort').iterdir():
        if path.is_file():copy_input(path,attention/'generator/cohort'/path.name,records)
    # These caches contain fixed graph targets, never learned member features.
    for path in (HISTORICAL/'generator/graph_cache').glob('*.pt'):
        copy_input(path,attention/'generator/graph_cache'/path.name,records)
    config=asdict(compact_config(implementation_revision='final-f-20261023'))
    from .ensemble_cases import lock_json
    lock_json(attention/'generator/config.json',config)
    lock_json(attention/'generator/schedule.json',full_schedule())
    lock_json(attention/'generator/revision.json',{'schema':'bindra-final-generator-retraining-v1','config':config,
        'conditioning_ensemble_sha256':manifests['attention']['sha256'],
        'supersedes':str(HISTORICAL/'generator/revisions/compact-v1'),
        'historical_results_are_active':False,'new_independent_fits':18,
        'authorization':'User explicitly requested all replacement studies and all 18 generator runs with the retained no-FiLM ensemble.'})
    # Reuse only immutable upstream encodings; learned downstream modules never
    # enter this shared feature cache. Missing case/seed inputs are encoded anew.
    cache=root/'features'
    for name in ('manifest.json',):copy_input(SOURCE/'features/davis'/name,cache/name,records)
    for kind in ('protein','ligand'):
        for path in (SOURCE/'features/davis'/kind).glob('*.pt'):copy_input(path,cache/kind/path.name,records)
    # Retain model-independent receptor search inputs, not old docking outcomes.
    for path in (HISTORICAL/'docking/selection_sources').glob('*.json'):
        copy_input(path,attention/'docking/selection_sources'/path.name,records)
    model_identity={k:v['sha256'] for k,v in manifests.items()}
    manifest={'schema':'bindra-final-replacement-study-v1','roles':roles,'models':model_identity,
        'source_benchmarks':str(SOURCE.resolve()),'superseded_cases':str(HISTORICAL.resolve()),
        'selection':'frozen three-seed validation decision; no replacement based on test results',
        'inputs_reused':'frozen candidate pools, panel, chemical splits, graph QC inputs and encoder-only caches; scores/maps/conditioning/generator weights/poses recomputed',
        'binding_endpoint':'pKd only','generator_endpoints':['Kd','Ki','IC50'],'generator_fits':18,
        'samples_per_query':100,'maximum_queries':50,'repair':'none','created_at':timestamp()}
    if (root/'study.json').exists():
        old=read(root/'study.json')
        if old['models']!=model_identity:raise ValueError('replacement study model identities changed')
        manifest=old
    else:write_json(root/'study.json',manifest)
    write_json(root/'input_provenance.json',{'artifacts':records,'at':timestamp()})
    write_json(root/'superseded_studies.json',{'active_results_are_replaced':True,'physical_records_preserved':True,
        'historical_root':str(HISTORICAL.resolve()),'reason':'user requested replacement with final-model redone studies',
        'active_case_results':str(root.resolve()),'benchmark_results_remain_authoritative':str(SOURCE.resolve())})
    write_json(Path('runs/manuscript/active_study.json'),{'root':str(root.resolve()),'dashboard':'http://127.0.0.1:8770/',
        'benchmark_root':str(SOURCE.resolve()),'superseded_case_root':str(HISTORICAL.resolve()),'at':timestamp()})
    return manifest


def verify(session,branch):
    from .followup_study import frames
    from .followup_training import predict
    from .winner_publication import verify_export,agreement
    frame,_=frames(SOURCE,'davis','warm');frame=frame[frame.partition=='test'].copy()
    frozen=pd.read_parquet(branch/'verification/frozen_test_predictions.parquet')
    result=verify_export(frame,frozen,read(branch/'verification/frozen_test_summary.json'),(20261001,20261002,20261003))
    session._refresh_store();checks=[]
    for i,member in enumerate(session.members):
        predicted=predict(session._model(i),session._store,frame,device=session.device,batch_size=32)
        check=agreement(predicted,frozen[f"prediction_seed_{member['seed']}"].to_numpy())
        checks.append({'seed':member['seed'],**check})
        if not check['passed']:raise ValueError('replacement session failed frozen prediction reproduction')
    result.update(complete=True,ensemble_sha256=session.checksum,members=checks,at=timestamp())
    write_json(branch/'verification/complete.json',result)
    exported=frame.copy();exported['predicted']=frozen.predicted.to_numpy()
    if 'at_detection_limit' not in exported:exported['at_detection_limit']=exported.label==5
    exported.to_parquet(branch/'verification/ensemble_test_predictions.parquet',index=False)
    return result


def case_features(session,root):
    from bindra.generation.analog import sequences
    branch=root/'attention';records=[]
    for case in read(branch/'structures/prepared.json')['complexes']:
        value=read(branch/'structures'/case['folder']/'mapping.json');records.append({'sequence':value['sequence'],'smiles':value['smiles']})
    lookup=sequences();pool=pd.read_parquet(branch/'fishing/pools.parquet')
    records.extend({'sequence':lookup[row.sequence_sha256],'smiles':row.standardized_smiles} for row in pool.itertuples())
    for query in read(branch/'fishing/queries.json')['queries']:
        records.append({'sequence':lookup[query['sequence_sha256']],'smiles':query['seed_smiles']})
    session.prepare_inputs(pd.DataFrame(records));return {'input_pairs':len(records)}


def report(root):
    from .ensemble_results import generator_results,structural_results,bond_results,docking_results,benchmark_results
    from .focal_molecule_maps import render
    from .focal_annotations import export
    root=Path(root);branch=root/'attention'
    studies={'structures':structural_results(branch),'bond_controls':bond_results(branch),
             'generator':generator_results(branch),'docking':docking_results(branch)}
    render(branch);export(branch)
    for role in ('primary','attention'):benchmark_results(root/role)
    figures=[str(p) for p in root.rglob('*.pdf') if 'history' not in p.parts]
    acceptance={'experiments_complete':all(v.get('complete') is True for v in studies.values()),
        'manuscript_ready':False,'figure_review_required':figures,'model_case_alignment':'redone final-model studies; superseded evidence excluded from active claims',
        'studies':studies,'at':timestamp()}
    write_json(root/'acceptance.json',acceptance)
    return {'complete':acceptance['experiments_complete'],'figure_count':len(figures)}


def _run(root=ROOT,device='auto'):
    from .followup_study import resolve_device
    from .followup_study import acquire_worker_lock
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    lock=root/'worker.lock';acquire_worker_lock(lock)
    state=read(root/'status.json',{'steps':{}})
    state.update(state='running',pid=os.getpid(),started_at=timestamp());state.pop('error',None)
    sessions={};device=resolve_device(device)
    from bindra.runtime.device import describe_device
    write_json(root/'device.json',{'selected':str(device),'description':describe_device(device),'at':timestamp()})
    for role in ('primary','attention'):write_json(root/role/'device.json',read(root/'device.json'))
    def session(role):
        if role not in sessions:sessions[role]=FinalEnsembleSession(root/role/'ensemble.json',feature_root=root/'features',device=device)
        return sessions[role]
    def step(name,operation):
        if state['steps'].get(name,{}).get('state')=='complete':return
        state.update(active_step=name);state['steps'][name]={'state':'running','started_at':timestamp()};write_json(root/'status.json',state)
        for role in ('primary','attention'):write_json(root/role/'status.json',state)
        result=operation()
        if isinstance(result,dict) and result.get('complete') is False:raise RuntimeError(name+' has incomplete required results')
        state['steps'][name].update(state='complete',finished_at=timestamp());write_json(root/'status.json',state)
    try:
        freeze_execution(root)
        write_json(root/'acceleration_policy.json',{'schema':'bindra-final-performance-v1','device':str(device),
            'bf16':device.type=='cuda','fused_AdamW':device.type=='cuda','compiled_generator_MLPs':True,
            'compiler':'Inductor/Triton; prediction and gradient numerical gate before each fit',
            'frozen_encoder_cache':'shared original protein/ligand encoder states; checksum-bound',
            'conditioning_cache':'member-specific, seed-atom-aligned; product-free; profiled batched fusion',
            'ligand_encoding':'profiled batches; compact memory-mapped fingerprint/descriptor cache',
            'graph_cache':'model-independent prevalidated targets; identity checked',
            'length_bucketing':True,'trim_graphs':True,'prepool_residue_tokens':32,'condition_cache_mib':2048,
            'generator':'compact width 128, three layers, four heads; 500 forward steps / 100 reverse steps',
            'selection_and_budget':'unchanged six conditions x three seeds x 100 draws/query',
            'resumption':'optimizer, EMA, CPU/CUDA RNG and immutable manifests',
            'concurrency':'one study GPU worker; no GPU work in dashboard requests','at':timestamp()})
        step('prepare',lambda:prepare(root))
        step('verify',lambda:[verify(session(role),root/role) for role in ('primary','attention')])
        step('features',lambda:case_features(session('attention'),root))
        from .ensemble_cases import run_structures,run_fishing
        step('structures',lambda:run_structures(session('attention'),root/'attention'))
        from .bond_validation import run as bond_controls,analog_edits
        from .bond_control_reaudit import reaudit
        step('bond_controls',lambda:(bond_controls(root/'attention',session=session('attention')),
                                    reaudit(root/'attention',device=str(device),session=session('attention'))))
        from .ensemble_exposure import audit
        step('exposure',lambda:[audit(root/role) for role in ('primary','attention')])
        step('fishing_primary',lambda:run_fishing(session('primary'),root/'primary'))
        step('fishing_attention',lambda:run_fishing(session('attention'),root/'attention'))
        from .focal_case import score
        step('focal',lambda:[score(session(role),root/role) for role in ('primary','attention')])
        from .ensemble_study import cache_features
        step('generator_cache',lambda:cache_features(session('attention'),root/'attention'))
        step('bond_edits',lambda:analog_edits(root/'attention',session=session('attention')))
        from bindra.generation.ensemble_analog import run_study,EnsembleAnalogConfig
        step('generator',lambda:run_study(root/'attention/generator/cohort/analog_pairs.parquet',session('attention'),
            out=root/'attention/generator',shared_root=root/'attention/generator',
            config=EnsembleAnalogConfig(**read(root/'attention/generator/config.json'))))
        from .ensemble_docking import run_docking
        step('docking',lambda:run_docking(root/'attention'))
        step('report',lambda:report(root))
        state.update(state='computations_complete_review_pending',active_step=None,finished_at=timestamp())
    except BaseException as error:
        state.update(state='failed',error=f'{type(error).__name__}: {error}',finished_at=timestamp())
        if state.get('active_step'):state['steps'][state['active_step']].update(state='failed',error=state['error'])
        raise
    finally:
        write_json(root/'status.json',state)
        for role in ('primary','attention'):write_json(root/role/'status.json',state)
        lock.unlink(missing_ok=True)
    return state


def run(root=ROOT,device='auto'):
    with gpu_worker_lease():return _run(root,device)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default=str(ROOT));parser.add_argument('--device',default='auto')
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    print(json.dumps(prepare(args.root) if args.prepare_only else run(args.root,args.device),default=str))
