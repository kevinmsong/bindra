"""Read-only docking telemetry; the optional plan builder never launches experiments."""
from pathlib import Path
import hashlib
import json
import statistics

from .generator_dashboard import read


def build_plan(root):
    """Mirror the frozen docking selection once, outside HTTP requests."""
    import pandas as pd
    from .artifacts import sha256, timestamp, write_json
    from .generator_schedule import resolve_root, required_runs
    root = Path(root)
    gen = resolve_root(root/'generator')
    runs = set(required_runs(gen))
    pairs = pd.read_parquet(root/'generator/cohort/analog_pairs.parquet')
    train = pairs[pairs.partition == 'train']
    seen = set(train.seed_smiles) | set(train.product_smiles)
    cases = read(root/'docking/cases.json', {}).get('cases', [])
    rows = []
    for case in cases:
        gate = read(root/'docking'/case['folder']/'redocking.json', {}).get('gate', {})
        if not gate.get('passed'):
            continue
        sequences = case.get('eligible_query_sequence_sha256', [case['sequence_sha256']])
        for path in sorted(gen.glob('*/seed-*/evaluation/*/samples.parquet')):
            if (path.parents[3].name, int(path.parents[2].name.removeprefix('seed-'))) not in runs:
                continue
            if read(path.with_name('manifest.json'), {}).get('sequence_sha256') not in sequences:
                continue
            samples = pd.read_parquet(path)
            valid = samples[samples.raw_valid & ~samples.seed_copy & ~samples.duplicate].copy()
            valid = valid[~valid.smiles.isin(seen)]
            valid['_hash'] = valid.smiles.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
            for row in valid.sort_values('_hash').head(5).itertuples():
                # Keep path spelling identical to run_docking: it is part of the stem.
                stem = hashlib.sha256(f'{path}|{row.sample_id}'.encode()).hexdigest()[:20]
                rows.append({'folder': case['folder'], 'stem': stem,
                             'arm': path.parents[3].name,
                             'seed': int(path.parents[2].name.removeprefix('seed-'))})
    plan = {'schema': 'bindra-docking-monitor-plan-v1', 'generator_root': str(gen),
            'cases_sha256': sha256(root/'docking/cases.json'), 'created_at': timestamp(),
            'search_seeds': [20261001, 20261002, 20261003], 'compounds': rows,
            'interpretation': 'Planned searches include preparation failures; pose and QC exports are separate counters, not completed or passing assessments.'}
    write_json(root/'dashboard/docking_plan.json', plan)
    return plan


def snapshot(root):
    root = Path(root)
    state = read(root/'status.json', {})
    summary = read(root/'docking/summary.json', {})
    plan = read(root/'dashboard/docking_plan.json', {})
    if plan:
        from .generator_schedule import resolve_root
        cases_path = root/'docking/cases.json'
        cases_hash = hashlib.sha256(cases_path.read_bytes()).hexdigest() if cases_path.exists() else None
        if plan.get('generator_root') != str(resolve_root(root/'generator')) or plan.get('cases_sha256') != cases_hash:
            plan = {}
    cases = read(root/'docking/cases.json', {}).get('cases', [])
    rows = []
    for case in cases:
        folder = root/'docking'/case['folder']
        native = read(folder/'redocking.json', {})
        rmsds = [s['top1_RMSD_A'] for s in native.get('searches', []) if s.get('top1_RMSD_A') is not None]
        planned = [r for r in plan.get('compounds', []) if r['folder'] == case['folder']]
        # Files are live evidence only. Partial exports never become passing QC.
        poses = list(folder.glob('*-seed-*.pdbqt'))
        qc = list(folder.glob('*-seed-*-posebusters.csv'))
        rows.append({'pdb_id': case['pdb_id'], 'ligand': case['component'],
                     'target': case['target'], 'folder': case['folder'],
                     'native_gate': native.get('gate', {}).get('passed'),
                     'native_successes': native.get('gate', {}).get('successful_search_seeds'),
                     'rmsd_min_A': min(rmsds) if rmsds else None,
                     'rmsd_max_A': max(rmsds) if rmsds else None,
                     'eligible_queries': case.get('eligible_kd_query_coverage', 0),
                     'planned_compounds': len(planned),
                     'planned_searches': len(planned)*len(plan.get('search_seeds', [])),
                     'pose_exports': sum(not p.name.startswith('native-') for p in poses),
                     'qc_exports': sum(not p.name.startswith('native-') for p in qc)})
    active = []
    try:
        import psutil
        directory = (root/'docking').resolve()
        worker_pid = state.get('pid')
        children = psutil.Process(worker_pid).children(recursive=True) if worker_pid else []
        for process in children:
            if 'vina' not in process.name().lower():
                continue
            command = process.cmdline()
            if '--out' not in command:
                continue
            output = Path(command[command.index('--out')+1])
            if output.resolve().is_relative_to(directory):
                active.append({'pid': process.pid, 'receptor': output.parent.name,
                               'search': output.stem})
    except (ImportError, OSError, ValueError):
        pass
    except psutil.Error:
        pass
    complete = bool(summary.get('generated_assessment_complete'))
    phase = 'complete' if complete else 'running' if state.get('active_step') == 'docking' and state.get('state') == 'running' else state.get('state') if state.get('state') in ('paused', 'failed') else 'queued'
    generated = summary.get('generated', []) if complete else []
    return {'phase': phase, 'cases': rows, 'active_searches': active,
            'plan_available': bool(plan),
            'planned_compounds': sum(r['planned_compounds'] for r in rows) if plan else None,
            'planned_searches': sum(r['planned_searches'] for r in rows) if plan else None,
            'pose_exports': sum(r['pose_exports'] for r in rows),
            'qc_exports': sum(r['qc_exports'] for r in rows),
            'preparation_failures': sum('failure' in r for r in generated) if complete else None,
            'search_failures': sum('failure' in s for r in generated for s in r.get('searches', [])) if complete else None,
            'generated_assessment_complete': complete,
            'interpretation': 'Pose and QC file counts are progress indicators, not passing results. Preparation/search failures are finalized with the docking report. Docking does not confirm binding.'}


def generator_summary(telemetry):
    """Equal-seed summaries, retaining partial seed counts and strict-Kd recovery."""
    rows = []
    for arm in dict.fromkeys(r['arm'] for r in telemetry['runs']):
        runs = [r for r in telemetry['runs'] if r['arm'] == arm and r['sampled']]
        losses = [r['best_validation_loss'] for r in runs if r['best_validation_loss'] is not None]
        validities, recoveries = [], []
        for run in runs:
            quality = [q for q in telemetry['quality'] if q['arm'] == arm and q['seed'] == run['seed']]
            usable = [q for q in quality if q.get('raw_validity') is not None]
            n = sum(q['n_queries'] for q in usable)
            if n:
                validities.append(sum(q['raw_validity']*q['n_queries'] for q in usable)/n)
            recoveries.extend(q['measured_analog_recovery'] for q in quality
                              if q['stratum'] == 'strict_davis_Kd' and q.get('measured_analog_recovery') is not None)
        rows.append({'arm': arm, 'label': next(r['label'] for r in telemetry['runs'] if r['arm'] == arm),
                     'completed_seeds': len(runs), 'loss_mean': statistics.mean(losses) if losses else None,
                     'loss_sd': statistics.stdev(losses) if len(losses) > 1 else None,
                     'validity': statistics.mean(validities) if validities else None,
                     'strict_kd_recovery': statistics.mean(recoveries) if recoveries else None})
    return rows
