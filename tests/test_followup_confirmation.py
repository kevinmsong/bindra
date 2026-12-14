"""Selection needs all three validation seeds and must not consume test scores."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from bindra.manuscript import followup_confirmation as confirm, followup_study as study
from bindra.manuscript import followup_training as training
from bindra.manuscript.artifacts import sha256, write_json


def rows(winner='F'):
    return [{'arm': arm, 'seed': seed, 'validation_mse': (.2 if arm == winner else .3) + i*.001,
             'best_epoch': [10, 20, 30][i], 'reused_tuning': i == 0}
            for arm in confirm.ARMS for i, seed in enumerate(confirm.SEEDS)]


def amend(root):
    write_json(root/'study.json', {'datasets': ['davis']})
    write_json(root/'execution_amendment.json', {
        'schema':'bindra-followup-execution-reduction-v1','original_study_sha256':sha256(root/'study.json'),
        'protocols':['warm','cold_drug','cold_protein'],'ranking':False,'classical':False,
        'explain':False,'deferred_work':['synthetic fixture: extended protocols deferred']})
    write_json(root/'selection_replication_amendment.json', {
        'schema': 'bindra-three-seed-validation-selection-v1',
        'original_study_sha256': sha256(root/'study.json'),
        'execution_amendment_sha256': sha256(root/'execution_amendment.json'),
        'arms': list(confirm.ARMS), 'seeds': list(confirm.SEEDS),
        'selection_metric': 'mean_seed_validation_MSE', 'test_based_selection': False})


def test_all_arms_three_seeds_mean_sd_and_median_duration():
    result = confirm.summarize(rows())
    assert result['winner'] == 'F' and result['no_film_winner']
    assert result['arms']['F']['mean_validation_mse'] == pytest.approx(.201)
    assert result['arms']['F']['validation_mse_seed_SD'] == pytest.approx(.001)
    assert result['arms']['F']['refit_epochs'] == 20
    assert not result['test_based_selection']


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'nan', 'negative', 'zero_epoch'])
def test_missing_duplicated_or_invalid_validation_records_rejected(problem):
    values = rows()
    if problem == 'missing': values.pop()
    if problem == 'duplicate': values[0] = values[1].copy()
    if problem == 'nan': values[0]['validation_mse'] = float('nan')
    if problem == 'negative': values[0]['validation_mse'] = -.1
    if problem == 'zero_epoch': values[0]['best_epoch'] = 0
    with pytest.raises(ValueError): confirm.summarize(values)


def test_exact_ties_do_not_activate_no_film_framing():
    values = rows()
    for row in values:
        if row['arm'] == 'E': row['validation_mse'] = .2 + confirm.SEEDS.index(row['seed'])*.001
    result = confirm.summarize(values)
    assert result['tied_arms'] == ['E', 'F']
    assert not result['no_film_winner']


def test_non_f_winner_does_not_add_f_to_cold_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm, 'decision', lambda root: confirm.summarize(rows(winner='E')))
    assert confirm.ordered_arms(tmp_path,'davis','cold_drug',['E','C-matched','G'])==['E','C-matched','G']


def test_amendment_is_opt_in_and_bound_to_original_study(tmp_path):
    assert confirm.policy(tmp_path) is None
    assert confirm.ordered_arms(tmp_path, 'davis', 'warm', ['E', 'F']) == ['E', 'F']
    assert confirm.refit_duration(tmp_path, 'F', 70) == 70
    amend(tmp_path)
    assert confirm.policy(tmp_path)
    with pytest.raises(ValueError, match='required before final refits'):
        confirm.refit_duration(tmp_path, 'F', 70)
    write_json(tmp_path/'study.json', {'changed': True})
    with pytest.raises(ValueError, match='does not match'):
        confirm.policy(tmp_path)


def fixture(tmp_path, monkeypatch):
    amend(tmp_path)
    base = tmp_path/'experiments/davis/warm'
    data = pd.DataFrame({'pair_id': ['train', 'val', 'TEST_DO_NOT_USE'],
                         'smiles': ['CC', 'CO', 'CN'], 'sequence': ['MA', 'MB', 'MC'],
                         'label': [5., 6., 999.], 'partition': ['train', 'val', 'test']})
    split = {'scale': 'pKd', 'runnable': True}
    write_json(tmp_path/'data/davis/warm/manifest.json', split)
    store = SimpleNamespace(manifest={'schema': 'SYNTHETIC ORIGINAL FROZEN ENCODERS'})
    choices, identities = {}, {}
    for arm in confirm.ARMS:
        folder = base/arm/'tuning/configuration-00'
        folder.mkdir(parents=True)
        checkpoint = folder/'best.pt'
        checkpoint.write_text('SYNTHETIC TUNING CHECKPOINT '+arm)
        identity = {'training_sha256': training.fingerprint(data.iloc[:1]),
                    'validation_sha256': training.fingerprint(data.iloc[1:2]),
                    'scale': 'pKd', 'feature_contract': store.manifest,
                    'fit_config': {'seed': confirm.SEEDS[0], 'learning_rate': .0001, 'fixed_epochs': None},
                    'model_config': {'arm': arm, 'label_scale': 'pKd', 'dropout': .1}}
        identities[str(checkpoint)] = {'identity': identity}
        write_json(folder/'manifest.json', identity)
        write_json(folder/'complete.json', {'checkpoint_sha256': sha256(checkpoint),
                    'best_validation_mse': .2 if arm == 'F' else .3, 'best_epoch': 10})
        choices[arm] = {'checkpoint': str(checkpoint), 'learning_rate': .0001, 'dropout': .1, 'duration': 10}
    write_json(base/'selection.json', {'arms': choices, 'final_arms': list(confirm.ARMS)})
    monkeypatch.setattr(study, 'frames', lambda *args: (data.copy(), split))
    monkeypatch.setattr(torch, 'load', lambda path, **kwargs: identities[str(path)])
    calls = []
    def fake_fit(model, features, train, validation, destination, *, config, device):
        assert list(train.pair_id) == ['train'] and list(validation.pair_id) == ['val']
        assert config.fixed_epochs is None
        assert config.seed in confirm.SEEDS[1:]
        calls.append((model.arm, config.seed))
        destination.mkdir(parents=True)
        path = destination/'best.pt'
        path.write_text('SYNTHETIC VALIDATION '+model.arm+str(config.seed))
        write_json(destination/'manifest.json', {'synthetic': True})
        write_json(destination/'complete.json', {'checkpoint_sha256': sha256(path),
                    'best_validation_mse': .2 if model.arm == 'F' else .3,
                    'best_epoch': 20 if config.seed == confirm.SEEDS[1] else 30})
        return path
    monkeypatch.setattr(training, 'fit', fake_fit)
    return store, calls, identities


def test_run_reuses_eight_tuning_seeds_adds_sixteen_train_val_fits_and_resumes(tmp_path, monkeypatch):
    store, calls, _ = fixture(tmp_path, monkeypatch)
    result = confirm.run(tmp_path, store, 'cpu')
    assert len(calls) == 16 and calls[:2] == [('F', confirm.SEEDS[1]), ('F', confirm.SEEDS[2])]
    assert result['winner'] == 'F'
    assert confirm.refit_duration(tmp_path, 'F', 10) == 20
    assert confirm.run(tmp_path, store, 'cpu') == result
    assert len(calls) == 16
    assert confirm.ordered_arms(tmp_path, 'davis', 'warm', ['E', 'F', 'G']) == ['F', 'E', 'G']
    assert confirm.ordered_arms(tmp_path, 'davis', 'cold_drug', ['E', 'C-matched', 'G']) == ['F', 'E', 'C-matched', 'G']
    from bindra.manuscript.followup_scope import planned_final_fits
    write_json(tmp_path/'experiments/davis/cold_drug/selection.json', {'final_arms': ['F','E','C-matched','G']})
    assert planned_final_fits(('davis',), ('warm','cold_drug','cold_protein'), root=tmp_path) == 45


def test_full_pool_checkpoint_cannot_masquerade_as_validation_replication(tmp_path, monkeypatch):
    store, _, identities = fixture(tmp_path, monkeypatch)
    first = next(iter(identities.values()))['identity']
    first['validation_sha256'] = None
    with pytest.raises(ValueError, match='validation partition mismatch'):
        confirm.run(tmp_path, store, 'cpu')


def test_frozen_confirmation_checkpoint_tampering_rejected_on_resume(tmp_path, monkeypatch):
    store, _, _ = fixture(tmp_path, monkeypatch)
    confirm.run(tmp_path, store, 'cpu')
    (confirm.directory(tmp_path)/'F/seed-20261002/best.pt').write_text('CHANGED')
    with pytest.raises(ValueError, match='checkpoint/provenance changed'):
        confirm.run(tmp_path, store, 'cpu')


def test_editing_winner_without_matching_validation_scores_is_rejected(tmp_path, monkeypatch):
    store, _, _ = fixture(tmp_path, monkeypatch)
    confirm.run(tmp_path, store, 'cpu')
    path = confirm.directory(tmp_path)/'selection.json'
    value = json.loads(path.read_text());value['winner'] = 'E'
    write_json(path, value)
    with pytest.raises(ValueError, match='does not match its frozen scores'):
        confirm.decision(tmp_path)


def test_report_activates_conditional_framing_only_after_validation_and_exports_real_figure(tmp_path, monkeypatch):
    from bindra.manuscript.followup_report import report
    store, _, _ = fixture(tmp_path, monkeypatch)
    before=report(tmp_path)
    assert before['validation_confirmation_required'] and not before['validation_confirmation_complete']
    assert before['manuscript_framing']['state']=='pending_three_seed_validation'
    confirm.run(tmp_path,store,'cpu')
    after=report(tmp_path)
    assert after['validation_confirmation_complete'] and after['validation_selected_arm']=='F'
    assert after['manuscript_framing']['state']=='no_film_selected'
    assert not after['manuscript_framing']['historical_cases_transferred_to_new_model']
    assert after['manuscript_framing']['conditional_evidence_gaps']
    assert after['manuscript_framing']['case_study_alignment_required']
    assert not after['manuscript_framing']['case_study_alignment_complete']
    meta=json.loads((tmp_path/'figures/three_seed_validation_selection.sources.json').read_text())
    assert meta['export_qa']['automatic_checks']=='passed'
    assert meta['export_qa']['minimum_body_font_points']>=8
    assert not after['experiments_complete'] and not after['manuscript_ready']
    evidence=tmp_path/'MODEL_VERSIONS.md';evidence.write_text('SYNTHETIC version-specific review')
    write_json(tmp_path/'case_study_alignment_review.json', {'status':'passed','reviewer':'synthetic fixture',
        'reviewed_at':'2026-10-21','notes':'Synthetic model-alignment review',
        'validation_selection_sha256':sha256(confirm.directory(tmp_path)/'selection.json'),
        'evidence':[{'path':str(evidence),'sha256':sha256(evidence)}]})
    assert confirm.framing_status(tmp_path)['case_study_alignment_complete']
    evidence.write_text('CHANGED UNREVIEWED MODEL CLAIMS')
    assert not confirm.framing_status(tmp_path)['case_study_alignment_complete']
