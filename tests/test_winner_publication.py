"""Every architecture can be BINDRA; unsupported capabilities and stale exports fail."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bindra.manuscript import winner_publication as publication, followup_confirmation as confirmation
from bindra.manuscript.artifacts import sha256, write_json
from bindra.manuscript.protocol import regression_metrics
from test_followup_confirmation import fixture, rows


def amend(root):
    write_json(root/'winner_publication_amendment.json', {
        'schema':'bindra-any-winner-publication-v1','original_study_sha256':sha256(root/'study.json'),
        'selection_amendment_sha256':sha256(root/'selection_replication_amendment.json'),
        'selection_metric':'mean_seed_validation_MSE','test_based_selection':False})


@pytest.mark.parametrize('arm',confirmation.ARMS)
def test_all_arms_receive_actual_capabilities_and_generic_framing(tmp_path,monkeypatch,arm):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    selected=confirmation.summarize(rows(winner=arm))
    monkeypatch.setattr(confirmation,'decision',lambda *args,**kwargs:selected)
    framing=confirmation.framing_status(tmp_path)
    assert framing['state']=='winner_selected' and framing['primary_model_name']=='BINDRA'
    assert framing['selected_validation_arm']==arm
    assert framing['case_study_alignment_required'] and not framing['case_study_alignment_complete']
    cap=framing['selected_capabilities']
    assert cap['cross_attention']==(arm in ('E','F','G'))
    assert cap['iBAM_from_selected_predictor']==cap['cross_attention']
    assert cap['uses_protein']==(arm!='B') and cap['uses_ligand']==(arm!='A')
    assert not framing['historical_cases_transferred_to_new_model']
    cold=confirmation.ordered_arms(tmp_path,'davis','cold_drug',['E','C-matched','G'])
    assert cold[0]==arm and set(cold)=={'E','C-matched','G',arm}


def test_no_winner_is_announced_before_all_validation_seeds_complete(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    result=publication.framing(tmp_path)
    assert result['state']=='pending_three_seed_validation'
    assert result['selected_validation_arm'] is None and result['selected_capabilities'] is None
    assert not publication.verification_status(tmp_path,['warm'])['complete']


def test_policy_cannot_be_rebound_to_different_selection_rules(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    path=tmp_path/'winner_publication_amendment.json'
    value=json.loads(path.read_text());value['test_based_selection']=True;write_json(path,value)
    with pytest.raises(ValueError,match='does not match'):publication.policy(tmp_path)


def test_bf16_agreement_distinguishes_numerical_from_bitwise():
    values=np.array([0.,1.,5.,8.,-8.])
    step=publication.bf16_ulp(values)
    result=publication.agreement(values+step,values)
    assert result['passed'] and not result['bitwise_equal']
    assert publication.agreement(values,values)['bitwise_equal']
    assert not publication.agreement(values+2*step,values)['passed']
    with pytest.raises(ValueError):publication.agreement([np.nan],[1.])


def export_fixture():
    frame=pd.DataFrame({'pair_id':['z','b','a','c'],'label':[5.2,6.1,7.2,8.],
                        'sequence':['AA','AB','AA','AB'],'smiles':['CC','CO','CN','CCC']})
    prediction=frame.label.to_numpy()+np.array([.2,-.1,.3,.05])
    members=prediction[None,:]+np.array([-.02,0,.02])[:,None]
    export=frame[['pair_id','label']].copy()
    for seed,values in zip(confirmation.SEEDS,members):export[f'prediction_seed_{seed}']=values
    export['predicted']=members.mean(0);export['member_SD']=members.std(0,ddof=1);export['scale']='pKd'
    summary={'seeds':list(confirmation.SEEDS),'ensemble_metrics':regression_metrics(frame.label,export.predicted,scale='pKd',threshold=7.)}
    return frame,export,summary


def test_independent_export_recomputation_checks_order_arithmetic_and_metrics():
    frame,export,summary=export_fixture()
    result=publication.verify_export(frame,export,summary,confirmation.SEEDS)
    assert result['prediction_order_verified'] and result['ensemble_arithmetic_verified']
    assert result['direct_error_metrics']['mse']==pytest.approx(summary['ensemble_metrics']['mse'])


@pytest.mark.parametrize('change',['order','labels','scale','mean','sd','metrics','seed'])
def test_bad_final_artifacts_fail_closed(change):
    frame,export,summary=export_fixture()
    if change=='order':export=export.iloc[::-1]
    if change=='labels':export.loc[0,'label']+=.1
    if change=='scale':export.loc[0,'scale']='pKi'
    if change=='mean':export.loc[0,'predicted']+=.1
    if change=='sd':export.loc[0,'member_SD']+=.1
    if change=='metrics':summary['ensemble_metrics']['mse']+=.1
    if change=='seed':summary['seeds']=[1,2,3]
    with pytest.raises(ValueError):publication.verify_export(frame,export,summary,confirmation.SEEDS)


@pytest.mark.parametrize('arm',confirmation.ARMS)
def test_selected_diagram_exports_real_modules_and_readable_geometry(tmp_path,monkeypatch,arm):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    # These are synthetic layout fixtures, never experimental evidence.
    selected=confirmation.summarize(rows(winner=arm))
    write_json(confirmation.directory(tmp_path)/'selection.json',selected)
    publication.render_architecture(tmp_path,selected)
    contract=json.loads((tmp_path/'selected_architecture_contract.json').read_text())
    assert contract['model_config']['arm']==arm
    assert contract['cross_attention']==(arm in ('E','F','G'))
    assert contract['trainable_parameters']>0
    meta=json.loads((tmp_path/'figures/bindra_selected_architecture.sources.json').read_text())
    assert meta['export_qa']['automatic_checks']=='passed'
    assert meta['export_qa']['minimum_body_font_points']>=8
    assert not meta['export_qa']['overlapping_text']


def test_main_draft_for_pooled_winner_does_not_invent_ibams_or_test_scores(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    selected=confirmation.summarize(rows(winner='C-matched'))
    write_json(confirmation.directory(tmp_path)/'selection.json',selected)
    monkeypatch.setattr(confirmation,'decision',lambda *args,**kwargs:selected)
    publication.write_manuscript(tmp_path)
    text=(tmp_path/'BINDRA_MANUSCRIPT_DRAFT.md').read_text()
    assert 'NOT EVALUATED' in text
    assert 'no protein-ligand cross-attention' in text
    assert 'internal arm `C-matched`' in text
    assert '0.19841 test MSE' in text and 'historical' in text.lower()
    retained=publication.read(tmp_path/'retained_models.json')
    assert retained['roles']['BINDRA']['arm']=='C-matched'
    assert retained['roles']['BINDRA-iBAM']['capabilities']['cross_attention']
    assert not retained['same_ensemble_for_both_roles']
    assert not retained['roles']['BINDRA-iBAM']['all_final_members_available']
    cases=publication.read(tmp_path/'case_study_model_roles.json')
    assert cases['historical_artifacts_preserved_in_place']
    assert not cases['historical_model_can_be_relabelled_as_new_model']
    assert 'FAK1-P4N (6YOJ)' in cases['retained_attention_case_coverage']
    assert (tmp_path/'retained_attention_results.csv').is_file()
    assert (tmp_path/'figures/bindra_ibam_architecture.pdf').is_file()


def test_stale_verifier_or_modified_sources_invalidate_completed_audit(tmp_path):
    source=tmp_path/'frozen.parquet';source.write_text('SYNTHETIC SOURCE')
    path=tmp_path/'complete.json'
    write_json(path,{'complete':True,'verifier_sha256':sha256(publication.__file__),
                     'artifact_sha256':{str(source):sha256(source)}})
    assert publication._evidence_current(path)
    source.write_text('CHANGED')
    assert not publication._evidence_current(path)


def test_distinct_attention_winner_is_not_dropped_from_cold_comparisons(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);amend(tmp_path)
    values=rows(winner='C-matched')
    for row in values:
        if row['arm']=='F':row['validation_mse']=.25
    selected=confirmation.summarize(values)
    monkeypatch.setattr(confirmation,'decision',lambda *a,**k:selected)
    assert publication.retained_roles(selected)=={'BINDRA':'C-matched','BINDRA-iBAM':'F'}
    assert publication.ordered_arms(tmp_path,'davis','cold_drug',['E','C-matched','G'])==['C-matched','F','E','G']
    pending=publication.verification_status(tmp_path,['warm'])['pending']
    assert 'attention_validation' in pending and 'attention_warm' in pending


def audit_fixture(root,monkeypatch,*,winner='C-matched'):
    """Tiny real serialized provenance; mock only expensive neural inference."""
    from types import SimpleNamespace
    import torch
    from test_followup_confirmation import amend as confirmation_amend
    from bindra.manuscript import followup_training as training,followup_study as study
    confirmation_amend(root);amend(root)
    frame=pd.DataFrame({'pair_id':['tr','v1','v2','t1'],'smiles':['CC','CO','CN','CCC'],
        'sequence':['AA','AB','AC','AD'],'label':[5.,6.,7.,999.],
        'partition':['train','val','val','test'],'full_train':[True,True,True,False]})
    split={'scale':'pKd','runnable':True};write_json(root/'data/davis/warm/manifest.json',split)
    store=SimpleNamespace(manifest={'schema':'SYNTHETIC FROZEN FEATURES'})
    folder=confirmation.directory(root);base=folder.parent
    write_json(base/'selection.json',{'arms':{a:{'dropout':.1} for a in confirmation.ARMS}})
    values=rows(winner=winner)
    if winner not in ('E','F','G'):
        for row in values:
            if row['arm']=='F':row['validation_mse']=.25+confirmation.SEEDS.index(row['seed'])*.001
    records=[]
    for row in values:
        checkpoint=folder/row['arm']/f"seed-{row['seed']}"/'best.pt';checkpoint.parent.mkdir(parents=True)
        identity={'training_sha256':training.fingerprint(frame[frame.partition=='train']),
                  'validation_sha256':training.fingerprint(frame[frame.partition=='val']),
                  'scale':'pKd','feature_contract':store.manifest,
                  'model_config':{'arm':row['arm'],'label_scale':'pKd'},
                  'fit_config':{'seed':row['seed'],'fixed_epochs':None,'ranking_weight':0}}
        torch.save({'identity':identity,'best':row['validation_mse'],'epoch':row['best_epoch'],
                    'history':[{'validation_mse':row['validation_mse']+.1},{'validation_mse':row['validation_mse']}]},checkpoint)
        write_json(checkpoint.with_name('manifest.json'),identity)
        write_json(checkpoint.with_name('complete.json'),{'checkpoint_sha256':sha256(checkpoint),
                   'best_validation_mse':row['validation_mse'],'best_epoch':row['best_epoch']})
        records.append({'arm':row['arm'],'seed':row['seed'],'checkpoint':str(checkpoint),
                        'artifact_sha256':{str(p):sha256(p) for p in (checkpoint,checkpoint.with_name('manifest.json'),checkpoint.with_name('complete.json'))}})
    pd.DataFrame(values).to_csv(folder/'results.csv',index=False)
    write_json(folder/'manifest.json',{'amendment_sha256':sha256(root/'selection_replication_amendment.json'),
         'tuning_selection_sha256':sha256(base/'selection.json'),'reused_first_seed':[]})
    write_json(folder/'checkpoint_records.json',records)
    selected=confirmation.summarize(values)
    selected.update(manifest_sha256=sha256(folder/'manifest.json'),validation_results_sha256=sha256(folder/'results.csv'),
                    checkpoint_records_sha256=sha256(folder/'checkpoint_records.json'))
    write_json(folder/'selection.json',selected)
    monkeypatch.setattr(study,'frames',lambda *a:(frame.copy(),split))
    calls=[]
    def load(path,device):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        return SimpleNamespace(identity=saved['identity']),saved
    def predict(model,store,part,**kwargs):
        assert set(part.partition)=={'val'},'validation verification must never predict test rows'
        identity=model.identity;arm=identity['model_config']['arm'];seed=identity['fit_config']['seed']
        calls.append((arm,seed,tuple(part.pair_id)))
        score=selected['arms'][arm]['member_validation_mse'][confirmation.SEEDS.index(seed)]
        return part.label.to_numpy()+np.sqrt(score)
    monkeypatch.setattr(training,'load_predictor',load);monkeypatch.setattr(training,'predict',predict)
    return store,selected,records,calls


@pytest.mark.parametrize('winner,expected',[('C-matched',['C-matched','F']),('F',['F'])])
def test_serial_audit_checks_both_retained_roles_and_deduplicates_shared_ensemble(tmp_path,monkeypatch,winner,expected):
    store,selected,records,calls=audit_fixture(tmp_path,monkeypatch,winner=winner)
    result=publication.audit_retained(tmp_path,store,'cpu')
    assert result['complete'] and result['audited_architectures']==expected
    assert len(calls)==4*len(expected) # three members, plus one reversed-order check
    assert publication.verification_status(tmp_path,[])['complete']
    # A matching audit is resumable and does not repeat inference.
    publication.audit_retained(tmp_path,store,'cpu')
    assert len(calls)==4*len(expected)


def test_checkpoint_history_disagreement_fails_before_any_fresh_inference(tmp_path,monkeypatch):
    import torch
    store,selected,records,calls=audit_fixture(tmp_path,monkeypatch)
    checkpoint=Path(records[0]['checkpoint']);saved=torch.load(checkpoint,weights_only=False)
    saved['history'][0]['validation_mse']=.001;torch.save(saved,checkpoint)
    # Bind the deliberately inconsistent file so the numerical provenance test,
    # rather than the earlier checksum guard, must detect this corruption.
    records[0]['artifact_sha256'][str(checkpoint)]=sha256(checkpoint)
    folder=confirmation.directory(tmp_path);write_json(folder/'checkpoint_records.json',records)
    selected['checkpoint_records_sha256']=sha256(folder/'checkpoint_records.json');write_json(folder/'selection.json',selected)
    with pytest.raises(ValueError,match='checkpoint/history evidence'):
        publication.audit_retained(tmp_path,store,'cpu')
    assert not calls


def test_attention_selection_uses_prespecified_tie_order():
    selected=confirmation.summarize(rows(winner='C'))
    selected['arms']['F']['mean_validation_mse']=selected['arms']['E']['mean_validation_mse']-5e-13
    assert publication.retained_roles(selected)['BINDRA-iBAM']=='E'


def test_post_refit_audit_rechecks_actual_member_predictions_and_frozen_metrics(tmp_path,monkeypatch):
    import torch
    from bindra.manuscript import followup_training as training,followup_study as study
    store,selected,records,calls=audit_fixture(tmp_path,monkeypatch,winner='F')
    frame,split=study.frames(tmp_path,'davis','warm')
    frame.loc[len(frame)]=['t2','CCCC','AE',5.2,'test',False]
    monkeypatch.setattr(study,'frames',lambda *a:(frame.copy(),split))
    base=tmp_path/'experiments/davis/warm/F';members=[]
    for i,seed in enumerate(confirmation.SEEDS):
        source=next(row for row in records if row['arm']=='F' and row['seed']==seed)
        saved=torch.load(source['checkpoint'],weights_only=False)
        identity=saved['identity'];identity['training_sha256']=training.fingerprint(frame[frame.full_train])
        identity['validation_sha256']=None;identity['fit_config']['fixed_epochs']=selected['arms']['F']['refit_epochs']
        checkpoint=base/f'seed-{seed}'/'best.pt';checkpoint.parent.mkdir(parents=True)
        torch.save(saved,checkpoint);write_json(checkpoint.with_name('manifest.json'),identity)
        write_json(checkpoint.with_name('complete.json'),{'checkpoint_sha256':sha256(checkpoint)})
        members.append(frame[frame.partition=='test'].label.to_numpy()+.1*i)
    test=frame[frame.partition=='test'];export=test[['pair_id','label']].copy();values=np.array(members)
    for seed,predictions in zip(confirmation.SEEDS,values):export[f'prediction_seed_{seed}']=predictions
    export['predicted']=values.mean(0);export['member_SD']=values.std(0,ddof=1);export['scale']='pKd'
    destination=base/'ensemble_predictions.parquet';export.to_parquet(destination,index=False)
    write_json(base/'summary.json',{'seeds':list(confirmation.SEEDS),
         'test_predictions_sha256':sha256(destination),
         'ensemble_metrics':regression_metrics(test.label,export.predicted,scale='pKd',threshold=7.)})
    def predict(model,store,part,**kwargs):
        assert set(part.partition)=={'test'}
        return part.label.to_numpy()+.1*confirmation.SEEDS.index(model.identity['fit_config']['seed'])
    monkeypatch.setattr(training,'predict',predict)
    result=publication.audit_retained(tmp_path,store,'cpu',protocol='warm')
    report=result['reports']['F']
    assert result['complete'] and report['prediction_order_verified']
    assert report['ensemble_arithmetic_verified'] and all(row['bitwise_equal'] for row in report['member_checks'])
    # A changed frozen table cannot use its old complete marker or old summary.
    export.loc[export.index[0],'predicted']+=.5;export.to_parquet(destination,index=False)
    with pytest.raises(ValueError,match='checksum mismatch'):
        publication.audit_retained(tmp_path,store,'cpu',protocol='warm')


def test_preserved_historical_case_cannot_silently_change(tmp_path,monkeypatch):
    store,selected,records,calls=audit_fixture(tmp_path,monkeypatch)
    evidence=tmp_path/'historical-ibam.npz';evidence.write_bytes(b'SYNTHETIC HISTORICAL NUMERIC MAP')
    inventory=tmp_path/'historical_case_preservation.json'
    write_json(inventory,{'artifact_sha256':{str(evidence):sha256(evidence)}})
    policy_path=tmp_path/'winner_publication_amendment.json';value=publication.read(policy_path)
    value['historical_case_preservation']={'path':str(inventory),'sha256':sha256(inventory)};write_json(policy_path,value)
    evidence.write_bytes(b'CHANGED MAP')
    with pytest.raises(ValueError,match='retained historical case evidence changed'):
        publication.audit_retained(tmp_path,store,'cpu')
    assert not calls
