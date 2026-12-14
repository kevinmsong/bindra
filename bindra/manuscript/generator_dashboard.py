"""Read-only generator telemetry shared by both local manuscript dashboards.

Only small metadata exports are read. No models, tensors, sample tables,
GPU operations, or study mutations are involved in a dashboard request.
"""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import json
import math
import statistics

ARMS = ('structured', 'global', 'uniform', 'shuffled', 'seed_only', 'target_shuffled')
SEEDS = (20261001, 20261002, 20261003)
LABELS = {'structured': 'Structured iBAM', 'global': 'Global only',
          'uniform': 'Uniform iBAM', 'shuffled': 'Shuffled iBAM',
          'seed_only': 'Seed only', 'target_shuffled': 'Target shuffled'}


@lru_cache(maxsize=2048)
def _cached(path, modified, size):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read(path, fallback=None):
    try:
        path = Path(path)
        stat = path.stat()
        return _cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return fallback


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _mean(rows, field):
    values = [v for row in rows if (v := number(row.get(field))) is not None]
    return statistics.mean(values) if values else None


def snapshot(root):
    root = Path(root)
    state = read(root/'status.json', {})
    try:
        import psutil
        pid = state.get('pid')
        alive = bool(pid and psutil.pid_exists(pid))
    except (ImportError, ValueError):
        alive = None
    from .generator_schedule import resolve_root
    generator_root=resolve_root(root/'generator')
    revision=read(generator_root/'revision.json',{})
    selection = read(generator_root/'query_selection.json', {})
    expected_queries = selection.get('selected')
    from .generator_schedule import load_schedule
    schedule = load_schedule(generator_root)
    active_request = read(generator_root/'active_run.json', {})
    active_key = (active_request.get('arm'), active_request.get('seed'))
    seed_counts = {arm: sum(row['arm'] == arm for row in schedule['runs']) for arm in ARMS}
    runs, quality, issues = [], [], []
    for request in schedule['runs']:
        arm, seed = request['arm'], request['seed']
        folder = generator_root/arm/f'seed-{seed}'
        progress = read(folder/'progress.json', {})
        document = read(folder/'history.json', {})
        history = document.get('history', [])
        config = document.get('config', {})
        trained = read(folder/'training_complete.json')
        completed = read(folder/'complete.json')
        epoch = progress.get('epoch', len(history))
        phase = 'complete' if completed is not None else 'sampling' if trained is not None else 'training' if progress else 'queued'
        if completed is None and active_key in {(r['arm'], r['seed']) for r in schedule['runs']}:
            if (arm, seed) != active_key and (progress or trained is not None):
                phase = 'deferred'
            elif (arm, seed) == active_key and not progress and trained is None:
                phase = 'initializing'
        if (progress or trained is not None or phase == 'initializing') and completed is None:
            if state.get('state') in ('paused', 'failed'):
                phase = state['state']
            elif alive is False:
                phase = 'worker_not_running'
            elif phase != 'deferred' and trained is None and progress.get('batch', 0) >= progress.get('batches', math.inf):
                phase = 'validation_or_checkpoint' if epoch > len(history) else 'between_epochs'
        valid_history = [row for row in history if number(row.get('validation_loss')) is not None]
        best = min(valid_history, key=lambda row: row['validation_loss']) if valid_history else None
        durations = [row['training_seconds'] for row in history[-5:]
                     if number(row.get('training_seconds')) is not None]
        evaluation = folder/'evaluation'
        evaluation_report = read(folder/'evaluation.json', {})
        reports = evaluation_report.get('queries', [])
        if completed is not None and reports and evaluation_report.get('arm') == arm and evaluation_report.get('seed') == seed:
            # Final reports follow committed per-query exports. Completed runs
            # are immutable: avoid restatting 900 query markers every refresh.
            sampled_queries = len(reports)
            samples = sum(int(row.get('n_samples', 0)) for row in reports)
        else:
            markers = sorted(evaluation.glob('*/complete.json')) if evaluation.exists() else []
            sampled_queries = len(markers)
            samples = sum(int(read(p, {}).get('n_samples', 0)) for p in markers)
        if reports and (evaluation_report.get('arm') != arm or evaluation_report.get('seed') != seed):
            issues.append(f'{arm}/{seed}: evaluation identity mismatch')
            reports = []
        for stratum in ('strict_davis_Kd', 'broader_Kd', 'Ki', 'IC50'):
            part = [row for row in reports if
                    ('strict_davis_Kd' if row.get('primary_strict_kd') and row.get('endpoint') == 'Kd'
                     else 'broader_Kd' if row.get('endpoint') == 'Kd' else row.get('endpoint')) == stratum]
            if not part:
                continue
            quality.append({'arm': arm, 'label': LABELS[arm], 'seed': seed, 'stratum': stratum,
                'evidence_tier': request['evidence_tier'], 'planned_training_seeds': seed_counts[arm],
                'n_queries': len(part), 'n_draws': sum(int(row.get('n_samples', 0)) for row in part),
                'recovery_eligible_queries': sum(number(row.get('measured_analog_recovery')) is not None for row in part),
                **{field: _mean(part, field) for field in ('raw_validity', 'uniqueness',
                    'scaffold_retention_over_all_samples', 'training_novelty', 'pretraining_novelty',
                    'davis_supervision_novelty', 'seed_copy_fraction', 'internal_diversity',
                    'mean_seed_similarity', 'measured_analog_recovery')}})
        initial = number(history[0].get('validation_loss')) if history else None
        runs.append({'arm': arm, 'label': LABELS[arm], 'seed': seed, 'phase': phase,
            'stage': request['stage'], 'evidence_tier': request['evidence_tier'], 'planned_training_seeds': seed_counts[arm],
            'epoch': epoch, 'maximum_epochs': config.get('epochs', progress.get('epochs', 20)),
            'epochs_saved': len(history), 'batch': progress.get('batch'), 'batches': progress.get('batches'),
            'pairs': progress.get('pairs'), 'updated_at': progress.get('updated_at'), 'history': history,
            'latest_training_loss': number(history[-1].get('training_loss')) if history else None,
            'latest_validation_loss': number(history[-1].get('validation_loss')) if history else None,
            'best_validation_loss': number(best['validation_loss']) if best else None,
            'best_epoch': best.get('epoch') if best else None,
            'validation_change_from_epoch1_pct': 100*(initial-best['validation_loss'])/initial if initial and best else None,
            'patience_limit': config.get('patience', 3),
            'epochs_since_best': len(history)-best['epoch'] if best else None,
            'pairs_per_second': number(history[-1].get('pairs_per_second')) if history else None,
            'median_training_seconds': statistics.median(durations) if durations else None,
            'training_timing_scope': 'training pass only; excludes validation, sampling and docking',
            'trained': trained is not None, 'sampled': completed is not None,
            'sampled_queries': sampled_queries, 'samples_exported': samples,
            'quality_evaluated_queries': len(reports),
            'acceleration': read(folder/'acceleration_verification.json', {})})
    active = [row for row in runs if row['phase'] not in ('complete', 'queued', 'deferred')]
    current = next((row for row in active if (row['arm'], row['seed']) == active_key), None)
    current = current or (max(active, key=lambda row: row['updated_at'] or '') if active else next((row for row in reversed(runs) if row['epochs_saved']), runs[0]))
    device = read(root/'device.json', {})
    description = device.get('description', '')
    gpu_name = description.split(' (', 1)[-1].split(',', 1)[0].rstrip(')') if description else None
    return {'schema': 'bindra-generator-monitor-v1', 'checked_at': datetime.now(timezone.utc).isoformat(),
        'worker_state': state.get('state', 'not_started'), 'worker_alive': alive, 'error': state.get('error'),
        'gpu': {'selected': device.get('selected'), 'name': gpu_name}, 'runs': runs, 'active': current,
        'schedule': schedule,
        'generator_root':str(generator_root),'revision':revision,
        'historical_completed_fits':sum((root/'generator'/arm/f'seed-{seed}/complete.json').exists()
            for arm in ARMS for seed in SEEDS) if revision else 0,
        'counts': {'planned_runs': len(runs), 'training_complete': sum(row['trained'] for row in runs),
            'sampling_complete': sum(row['sampled'] for row in runs),
            'samples_exported': sum(row['samples_exported'] for row in runs),
            'quality_evaluated_query_runs': sum(row['quality_evaluated_queries'] for row in runs),
            'planned_queries_per_run': expected_queries,
            'planned_draws': expected_queries*schedule['samples_per_query']*len(runs) if isinstance(expected_queries, int) else None},
        'quality_state': 'available' if quality else 'NOT_EVALUATED', 'quality': quality, 'issues': issues,
        'quality_aggregation': 'Descriptive equal-query means per arm/seed and endpoint stratum; no seed pooling or confidence claims.',
        'loss_definition': 'Atom cross-entropy + 0.5 × bond cross-entropy + 0.1 × size cross-entropy; not DTA MSE.',
        'loss_weights_source': 'Declared manuscript generator defaults; per-run config retained in history.json.',
        'sampling_budget': f"{revision.get('name','Original generator')}. 100 draws per query; {len(runs)} declared arm/seed fits; repair policy none. " + schedule['interpretation'],
        'evidence': 'Held-out validity, novelty, scaffold retention and measured analog recovery establish computational quality. Affinity scores and docking are supporting hypotheses; experimental binding is unconfirmed.'}


def panel_html():
    return Path(__file__).with_name('generator_dashboard.html').read_text(encoding='utf-8')
