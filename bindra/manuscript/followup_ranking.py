"""Separate, matched-batch Davis ranking study, selected without test labels."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json,sha256,timestamp


def run(root,store,device='cuda:0'):
    from bindra.manuscript.followup_study import frames,read,immutable,_metrics
    from bindra.manuscript.followup_models import FollowupModelConfig
    from bindra.manuscript.followup_training import FitConfig,fit,load_predictor,predict,SEEDS
    root=Path(root);out=root/'ranking';frame,manifest=frames(root,'davis','warm')
    if manifest.get('scale')!='pKd' or manifest.get('dataset','davis')!='davis':raise ValueError('ranking study requires Davis pKd labels')
    if 'endpoint' in frame and not frame.endpoint.eq('Kd').all():raise ValueError('ranking study requires Kd observations')
    choices=read(root/'experiments/davis/warm/selection.json')['arms']
    columns=['pair_id','smiles','sequence','label','partition','full_train']+(['at_detection_limit'] if 'at_detection_limit' in frame else [])
    identity={'schema':'bindra-followup-ranking-v1','scale':manifest['scale'],'protocol':manifest,'seeds':list(SEEDS),
        'frame_sha256':hashlib.sha256(frame[columns].sort_values('pair_id').to_csv(index=False,float_format='%.17g').encode()).hexdigest(),
        'architecture_choices':choices,'feature_contract':store.manifest,
        'source_sha256':{str(path):sha256(path) for path in (Path(__file__),Path('bindra/manuscript/followup_training.py'),Path('bindra/manuscript/followup_models.py'))}}
    immutable(out/'manifest.json',identity)
    if (out/'complete.json').exists():
        previous=read(out/'complete.json')
        for name,digest in previous['artifact_sha256'].items():
            if not (out/name).is_file() or sha256(out/name)!=digest:raise ValueError(f'frozen ranking artifact changed: {name}')
        return previous
    arm=min(('E','F','G'),key=lambda name:(choices[name]['validation_mse'],name));base=choices[arm]
    model_config=FollowupModelConfig(arm=arm,label_scale='pKd',dropout=base['dropout'])
    training=frame[frame.partition=='train'];validation=frame[frame.partition=='val'];trials=[]
    for weight in (0.,.05,.10,.20):
        destination=out/f'weight-{weight:g}'/'selection'
        config=FitConfig(learning_rate=base['learning_rate'],ranking_weight=weight,ranking_grouped=True)
        checkpoint=fit(model_config,store,training,validation,destination,config=config,device=device)
        model,_=load_predictor(checkpoint,device);profile=read(destination/'memory_profile.json')
        values=predict(model,store,validation,device=device,batch_size=profile['physical_batch'])
        metrics=_metrics(validation,values,'pKd');del model
        valid=~validation.at_detection_limit.to_numpy(bool) if 'at_detection_limit' in validation else np.ones(len(validation),bool)
        ranking_metrics=_metrics(validation.loc[valid],values[valid],'pKd') if valid.any() else None
        complete=read(destination/'complete.json')
        trials.append({'weight':weight,'validation_mse':metrics['mse'],
            'validation_within_target_CI':ranking_metrics['within_target']['macro_CI'] if ranking_metrics else None,
            'CI_eligible_validation_n':int(valid.sum()),'duration':complete['best_epoch']})
    baseline=trials[0]
    candidates=[t for t in trials[1:] if t['validation_mse']<baseline['validation_mse']
        and t['validation_within_target_CI'] is not None and baseline['validation_within_target_CI'] is not None
        and t['validation_within_target_CI']>=baseline['validation_within_target_CI']]
    selected=min(candidates,key=lambda row:(row['validation_mse'],row['weight'])) if candidates else baseline
    selection={'arm':arm,'selected_weight':selected['weight'],'rule':'lower validation MSE and no degradation in within-target CI versus matched grouped lambda0',
        'ranking_pairs':'same exact construct; gap>0.5pKd; exclude either detection-limit label; no unrelated-target pairs',
        'validation_CI_scope':'within-target comparisons among non-detection-limit observations; validation MSE retains all official labels',
        'all_attempts':trials,'architecture_selection':base,'test_labels_used':False}
    immutable(out/'selection.json',selection);pd.DataFrame(trials).to_csv(out/'validation_trials.csv',index=False)
    test=frame[frame.partition=='test'];results={}
    for trial in [baseline]+([selected] if selected['weight'] else []):
        predictions=[]
        for seed in SEEDS:
            folder=out/f"weight-{trial['weight']:g}"/f'seed-{seed}'
            config=FitConfig(seed=seed,learning_rate=base['learning_rate'],ranking_weight=trial['weight'],ranking_grouped=True,fixed_epochs=trial['duration'])
            checkpoint=fit(model_config,store,frame[frame.full_train],None,folder,config=config,device=device)
            model,_=load_predictor(checkpoint,device)
            values=predict(model,store,test,device=device,batch_size=read(folder/'memory_profile.json')['physical_batch']);del model
            export=test[['pair_id','label','smiles','sequence']].copy();export['predicted']=values;export.to_parquet(folder/'test_predictions.parquet',index=False)
            write_json(folder/'metrics.json',{'checkpoint_sha256':sha256(checkpoint),**_metrics(test,values,'pKd')});predictions.append(values)
        mean=np.mean(predictions,axis=0);export=test[['pair_id','label','smiles','sequence']].copy();export['predicted']=mean
        for seed,values in zip(SEEDS,predictions):export[f'prediction_seed_{seed}']=values
        export.to_parquet(out/f"weight-{trial['weight']:g}"/'ensemble_predictions.parquet',index=False)
        results[str(trial['weight'])]=_metrics(test,mean,'pKd')
    completed={'state':'complete','selected_weight':selected['weight'],'test_results':results,'test_outcome_selection':False,
        'interpretation':'independent ranking-loss diagnostic; architecture-ablation losses remain regression only',
        'artifact_sha256':{str(path.relative_to(out)):sha256(path) for path in sorted(out.rglob('*'))
            if path.is_file() and path.name in ('best.pt','test_predictions.parquet','ensemble_predictions.parquet','selection.json','validation_trials.csv','metrics.json','manifest.json')},'at':timestamp()}
    write_json(out/'complete.json',completed);return completed
