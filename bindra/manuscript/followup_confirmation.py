"""Three-seed validation selection before canonical full-pool refits.

Test predictions and metrics are never opened by this module. The selected
single-seed tuning checkpoint is reused and two validation fits are added for
each arm. Original tuning selections and historical models remain immutable.
"""
from __future__ import annotations

import json
import math
import csv
from pathlib import Path
import statistics

from .artifacts import sha256, timestamp, write_json

ARMS = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'C-matched')
SEEDS = (20261001, 20261002, 20261003)


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def policy(root):
    root = Path(root)
    path = root / 'selection_replication_amendment.json'
    value = _read(path)
    if value is None:
        return None
    if (value.get('schema') != 'bindra-three-seed-validation-selection-v1'
            or value.get('original_study_sha256') != sha256(root / 'study.json')
            or value.get('execution_amendment_sha256') != sha256(root / 'execution_amendment.json')):
        raise ValueError('validation confirmation amendment does not match frozen study/scope')
    if (value.get('arms') != list(ARMS) or value.get('seeds') != list(SEEDS)
            or value.get('selection_metric') != 'mean_seed_validation_MSE'
            or value.get('test_based_selection') is not False):
        raise ValueError('validation confirmation must retain all arms, three seeds and validation-only selection')
    return value


def directory(root):
    return Path(root) / 'experiments/davis/warm/validation_confirmation'


def decision(root, *, required=False):
    if policy(root) is None:
        return None
    folder = directory(root)
    result = _read(folder / 'selection.json')
    if result is None:
        if required:
            raise ValueError('three-seed validation confirmation is required before final refits')
        return None
    manifest = _read(folder / 'manifest.json', {})
    if (manifest.get('amendment_sha256') != sha256(Path(root) / 'selection_replication_amendment.json')
            or manifest.get('tuning_selection_sha256') != sha256(Path(root) / 'experiments/davis/warm/selection.json')
            or result.get('manifest_sha256') != sha256(folder / 'manifest.json')
            or result.get('validation_results_sha256') != sha256(folder / 'results.csv')):
        raise ValueError('frozen validation confirmation evidence changed')
    if (result.get('selection_metric') != 'mean_seed_validation_MSE'
            or set(result.get('arms', {})) != set(ARMS)
            or any(tuple(row.get('seeds', [])) != SEEDS for row in result['arms'].values())
            or result.get('test_based_selection') is not False):
        raise ValueError('incomplete or invalid three-seed validation decision')
    with (folder / 'results.csv').open(newline='') as handle:
        rows=[{**row,'seed':int(row['seed']),'best_epoch':int(row['best_epoch'])}
              for row in csv.DictReader(handle)]
    recomputed=summarize(rows)
    if any(result.get(key)!=value for key,value in recomputed.items()):
        raise ValueError('validation decision does not match its frozen scores')
    return result


def summarize(rows):
    """Prespecified mean seed MSE; exact ties do not promote no-FiLM."""
    summaries = {}
    if len(rows) != len(ARMS) * len(SEEDS):
        raise ValueError('confirmation needs all 24 arm/seed validation scores')
    for arm in ARMS:
        part = sorted((row for row in rows if row['arm'] == arm), key=lambda row: row['seed'])
        if tuple(row['seed'] for row in part) != SEEDS:
            raise ValueError('confirmation arm/seed identities missing or duplicated')
        scores = [float(row['validation_mse']) for row in part]
        epochs = [int(row['best_epoch']) for row in part]
        if any(not math.isfinite(x) or x < 0 for x in scores) or any(x < 1 for x in epochs):
            raise ValueError('invalid validation scores or durations')
        summaries[arm] = {'seeds': list(SEEDS), 'mean_validation_mse': statistics.mean(scores),
                          'validation_mse_seed_SD': statistics.stdev(scores),
                          'member_validation_mse': scores, 'member_best_epochs': epochs,
                          'refit_epochs': math.ceil(statistics.median(epochs))}
    minimum = min(row['mean_validation_mse'] for row in summaries.values())
    tied = [arm for arm in ARMS if abs(summaries[arm]['mean_validation_mse'] - minimum) <= 1e-12]
    winner = tied[0]
    return {'selection_metric': 'mean_seed_validation_MSE', 'winner': winner, 'tied_arms': tied,
            'no_film_winner': tied == ['F'], 'arms': summaries, 'test_based_selection': False,
            'uncertainty_note': 'Seed SD is descriptive. A lower mean does not establish statistical superiority.'}


def verify_completed(root):
    result = decision(root, required=True)
    folder = directory(root)
    manifest = _read(folder / 'manifest.json')
    for item in manifest['reused_first_seed']:
        for name, expected in item['artifact_sha256'].items():
            if not Path(name).is_file() or sha256(name) != expected:
                raise ValueError('reused tuning checkpoint/provenance changed')
    records = _read(folder / 'checkpoint_records.json', [])
    if len(records) != len(ARMS) * len(SEEDS):
        raise ValueError('validation checkpoint provenance is incomplete')
    if sha256(folder / 'checkpoint_records.json') != result.get('checkpoint_records_sha256'):
        raise ValueError('frozen validation checkpoint records changed')
    for record in records:
        for name, expected in record['artifact_sha256'].items():
            if not Path(name).is_file() or sha256(name) != expected:
                raise ValueError('validation checkpoint/provenance changed')
    return result


def run(root, store, device):
    root = Path(root)
    if policy(root) is None:
        return None
    if decision(root) is not None:
        return verify_completed(root)
    import pandas as pd
    import torch
    from .followup_study import frames, immutable, require_checkpoint_contract
    from .followup_training import fit, FitConfig, fingerprint
    from .followup_models import FollowupModelConfig
    base = root / 'experiments/davis/warm'
    selected = _read(base / 'selection.json')
    if not selected or set(selected['arms']) != set(ARMS):
        raise ValueError('all eight warm-start tuning arms must finish before confirmation')
    frame, split = frames(root, 'davis', 'warm')
    train, validation = frame[frame.partition == 'train'], frame[frame.partition == 'val']
    if set(train.pair_id) & set(validation.pair_id):
        raise ValueError('confirmation training/validation pair overlap')
    folder = directory(root)
    reused = []
    for arm in ARMS:
        path = Path(selected['arms'][arm]['checkpoint'])
        saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        identity = require_checkpoint_contract(saved, train, validation, split['scale'], store)
        if (identity['model_config']['arm'] != arm or identity['fit_config']['seed'] != SEEDS[0]
                or identity['fit_config']['learning_rate'] != selected['arms'][arm]['learning_rate']
                or identity['model_config']['dropout'] != selected['arms'][arm]['dropout']):
            raise ValueError('selected first-seed tuning checkpoint contract mismatch')
        reused.append({'arm': arm, 'seed': SEEDS[0], 'checkpoint': str(path),
                       'artifact_sha256': {str(p): sha256(p) for p in
                         (path, path.with_name('manifest.json'), path.with_name('complete.json'))}})
        del saved
    immutable(folder / 'manifest.json', {
        'schema': 'bindra-validation-confirmation-v1', 'seeds': list(SEEDS), 'arms': list(ARMS),
        'amendment_sha256': sha256(root / 'selection_replication_amendment.json'),
        'tuning_selection_sha256': sha256(base / 'selection.json'),
        'training_sha256': fingerprint(train), 'validation_sha256': fingerprint(validation),
        'split_manifest_sha256': sha256(root / 'data/davis/warm/manifest.json'),
        'feature_contract': store.manifest, 'reused_first_seed': reused,
        'new_fits': 16, 'test_labels_used': False})
    rows, checkpoints = [], []
    # All no-FiLM replicas finish first; every other arm still gets the same budget.
    for arm in ('F', 'E', 'C-matched', 'G', 'D', 'C', 'A', 'B'):
        choice = selected['arms'][arm]
        for seed in SEEDS:
            if seed == SEEDS[0]:
                checkpoint = Path(choice['checkpoint'])
            else:
                write_json(folder / 'progress.json', {'state': 'running', 'arm': arm, 'seed': seed,
                           'completed_seed_scores': len(rows), 'planned_seed_scores': 24,
                           'new_fits_completed': sum(not row['reused_tuning'] for row in rows),
                           'planned_new_fits': 16, 'at': timestamp()})
                checkpoint = fit(FollowupModelConfig(arm=arm, label_scale=split['scale'], dropout=choice['dropout']),
                                 store, train, validation, folder / arm / f'seed-{seed}',
                                 config=FitConfig(seed=seed, learning_rate=choice['learning_rate']), device=device)
            complete = _read(checkpoint.with_name('complete.json'))
            if complete.get('checkpoint_sha256') != sha256(checkpoint):
                raise ValueError('validation checkpoint checksum mismatch')
            rows.append({'arm': arm, 'seed': seed, 'validation_mse': complete['best_validation_mse'],
                         'best_epoch': complete['best_epoch'], 'reused_tuning': seed == SEEDS[0]})
            checkpoints.append({'arm': arm, 'seed': seed, 'checkpoint': str(checkpoint),
                                'artifact_sha256': {str(p): sha256(p) for p in
                                  (checkpoint, checkpoint.with_name('manifest.json'), checkpoint.with_name('complete.json'))}})
    result = summarize(rows)
    pd.DataFrame(rows).to_csv(folder / 'results.csv', index=False)
    write_json(folder / 'checkpoint_records.json', checkpoints)
    result.update(manifest_sha256=sha256(folder / 'manifest.json'),
                  validation_results_sha256=sha256(folder / 'results.csv'),
                  checkpoint_records_sha256=sha256(folder / 'checkpoint_records.json'), at=timestamp())
    immutable(folder / 'selection.json', result)
    write_json(folder / 'progress.json', {'state': 'complete', 'completed_seed_scores': 24,
               'planned_seed_scores': 24, 'new_fits_completed': 16, 'planned_new_fits': 16,
               'winner': result['winner'], 'no_film_winner': result['no_film_winner'], 'at': timestamp()})
    return result


def ordered_arms(root, dataset, protocol, arms):
    if (Path(root)/'winner_publication_amendment.json').exists():
        from .winner_publication import ordered_arms as winner_order
        return winner_order(root,dataset,protocol,arms)
    result = decision(root)
    values = list(arms)
    if dataset != 'davis' or result is None:
        return values
    if protocol != 'warm' and result['no_film_winner'] and 'F' not in values:
        values.append('F')  # Retain a locally selected G as an additional control.
    preferred = 'F' if result['no_film_winner'] else result['winner']
    return ([preferred] if preferred in values else []) + [arm for arm in values if arm != preferred]


def refit_duration(root, arm, fallback):
    if policy(root) is None:
        return fallback
    return decision(root, required=True)['arms'][arm]['refit_epochs']


def framing_status(root):
    """Version-aware manuscript instructions, never fabricated case results."""
    if (Path(root)/'winner_publication_amendment.json').exists():
        from .winner_publication import framing
        return framing(root)
    active=policy(root) is not None
    selected=decision(root) if active else None
    no_film=bool(selected and selected['no_film_winner'])
    alignment=_read(Path(root)/'case_study_alignment_review.json',{})
    alignment_ok=bool(alignment.get('status')=='passed' and alignment.get('reviewer')
                      and alignment.get('reviewed_at') and alignment.get('notes')
                      and alignment.get('validation_selection_sha256')==sha256(directory(root)/'selection.json')
                      and alignment.get('evidence')) if selected else False
    if alignment_ok:
        for item in alignment['evidence']:
            path=Path(item.get('path',''))
            if not path.is_file() or sha256(path)!=item.get('sha256'):alignment_ok=False;break
    result={'schema':'bindra-conditional-manuscript-framing-v1','validation_confirmation_required':active,
            'state':'pending_three_seed_validation' if active and selected is None else
                    'no_film_selected' if no_film else 'no_film_not_selected' if selected else 'historical_framing',
            'selected_validation_arm':selected['winner'] if selected else None,
            'primary_metric':'Davis DTA MSE; CI and other metrics secondary',
            'test_based_architecture_selection':False,
            'historical_model_preserved':True,'historical_cases_transferred_to_new_model':False,
            'case_study_alignment_required':no_film,'case_study_alignment_complete':alignment_ok if no_film else None,
            'manuscript_plan':'docs/manuscript/NO_FILM_CONDITIONAL_FRAMING.md',
            'next_priorities':[
                'Complete all warm architecture tuning and matched three-seed validation confirmation',
                'Freeze architecture choice and validation-derived full-pool durations before test evaluation',
                'Run selected architecture first in three-seed refits; retain all planned controls',
                'Prioritize the selected no-FiLM architecture in cold-drug/protein comparisons if it wins',
                'Revalidate final-model fishing/attention claims before associating old cases with new checkpoints',
                'Frame independently conditioned historical generation/docking as supporting proof of concept',
                'Complete source verification, consistent tables/figures and final submission review'],
            'conditional_evidence_gaps':([
                'Final no-FiLM ensemble must reproduce frozen official-test predictions and identify all checkpoints',
                'Final no-FiLM fishing and crystal/iBAM/bond-map results require version-specific reassessment',
                'Existing generator conditioning belongs to the historical adapted-encoder ensemble; no automatic transfer',
                'New main architecture diagram must show frozen encoders and the omitted FiLM path'] if no_film else []),
            'at':timestamp()}
    if active:write_json(Path(root)/'framing_status.json',result)
    return result
