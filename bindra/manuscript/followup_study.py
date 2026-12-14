"""Queued, immutable follow-up study; existing generator GPU work has priority."""
from pathlib import Path
from dataclasses import asdict,replace
import argparse,hashlib,importlib.metadata,json,os,platform,time,traceback
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json as artifact_json,timestamp

DEFAULT_ROOT=Path('runs/manuscript/20261018/architecture-generalization')
PREDECESSOR=Path('runs/manuscript/20261017/ensemble-case-studies')
DATASETS=('davis','kiba','bindingdb')
PROTOCOLS=('warm','cold_drug','cold_protein','cold_both','scaffold')
STAGES=('audit','prepare','pilot','confirm','train','evaluate','explain','report')


def write_json(path,value):
    def plain(item):
        if isinstance(item,np.ndarray):return item.tolist()
        if isinstance(item,dict):return {key:plain(v) for key,v in item.items()}
        if isinstance(item,(list,tuple)):return [plain(v) for v in item]
        return item
    artifact_json(path,plain(value))


def read(path,default=None):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def immutable(path,value):
    path=Path(path);value=json.loads(json.dumps(value))
    if path.exists() and read(path)!=value:raise ValueError(f'follow-up identity changed: {path}; use a new study')
    if not path.exists():write_json(path,value)
    return value


def freeze(root):
    from bindra.manuscript.followup_training import SEEDS,TUNING
    from bindra.manuscript.followup_features import PRETRAIN
    from bindra.ensemble import freeze_ensemble
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    original=freeze_ensemble(PREDECESSOR/'ensemble.json')
    return immutable(root/'study.json',{'schema':'bindra-architecture-generalization-v1','project':'BINDRA',
        'name':'Binding INference Design Retrieval and Attention','datasets':list(DATASETS),'bindingdb_endpoint':'Kd',
        'protocols':list(PROTOCOLS),'seeds':list(SEEDS),'tuning':TUNING,'primary_selection_metric':'validation_MSE',
        'davis_warm_arms':['A','B','C','D','E','F','G','C-matched'],'confirmation':['E','C-matched','validation-selected F/G'],
        'encoders':'original pretrained ESM-C600M and five-epoch LiGhT; both frozen',
        'ligand_checkpoint':str(PRETRAIN),'ligand_checkpoint_sha256':sha256(PRETRAIN),
        'predecessor':str(PREDECESSOR),'historical_ensemble_sha256':original['sha256'],
        'external_DTA_models_run':False,'classical_models':['ridge','random_forest'],
        'primary_ensemble':'uniform mean of three predictions; seed metrics reported separately',
        'gpu_dependency':'predecessor generator/sampling/docking/report complete and worker exited',
        'ranking_weights':[0.,.05,.10,.20],'ranking_scope':'separate Davis experiment; exclude detection-limit comparisons',
        'calibration_coverage':.9,'architecture_adaptation':'LoRA and encoder fine-tuning deferred',
        'canonical_warm':'official test and indexing; fold0 validation, folds1-4 pilottrain; fullpool fixed-duration refit',
        'noncanonical_fractions':{'train':.7,'val':.1,'cal':.1,'test':.1}})


def audit(root):
    """Read-only baseline arithmetic, source identity, and documented reproduction."""
    from bindra.ensemble import freeze_ensemble
    from bindra.manuscript.protocol import load_benchmark,regression_metrics
    from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig,ARMS
    from bindra.manuscript.followup_features import PRETRAIN
    import torch
    root=Path(root);original=freeze_ensemble(PREDECESSOR/'ensemble.json');benchmark=load_benchmark('davis')
    frozen=pd.read_parquet(PREDECESSOR/'verification/ensemble_test_predictions.parquet')
    members=[]
    expected_labels=benchmark.frame.set_index('pair_id').loc[np.sort(benchmark.test),'label'].to_numpy()
    for member in original['members']:
        if sha256(member['predictions'])!=member['predictions_sha256']:raise ValueError('original member prediction checksum changed')
        predictions=pd.read_parquet(member['predictions']).sort_values('pair_id')
        if not np.array_equal(predictions.pair_id.to_numpy(),np.sort(benchmark.test)):raise ValueError('original member prediction ordering changed')
        if not np.array_equal(predictions.label.to_numpy(),expected_labels):raise ValueError('original member labels differ from official Davis ground truth')
        members.append(predictions.predicted.to_numpy())
    if len(frozen)!=5010 or not np.array_equal(frozen.pair_id.to_numpy(),np.sort(benchmark.test)):raise ValueError('Davis frozen test indexing mismatch')
    if not np.array_equal(frozen.label.to_numpy(),expected_labels):raise ValueError('original ensemble labels differ from official Davis ground truth')
    if not np.array_equal(np.mean(members,axis=0),frozen.predicted.to_numpy()):raise ValueError('original ensemble arithmetic changed')
    metric=regression_metrics(frozen.label,frozen.predicted,scale='pKd',threshold=7.)
    if not np.isclose(metric['mse'],.19841386274130873,rtol=0,atol=1e-12):raise ValueError('historical reference MSE mismatch')
    reproduction=read(PREDECESSOR/'verification/complete.json')
    if reproduction['ensemble_sha256']!=original['sha256'] or not all(m['passed'] for m in reproduction['members']):raise ValueError('fresh-inference reproduction gate not verified')
    pretraining=torch.load(PRETRAIN,map_location='cpu',weights_only=False,mmap=True)
    epochs=int(pretraining.get('epoch',0));del pretraining
    if epochs!=5:raise ValueError(f'expected five-epoch LiGhT pretraining, found {epochs}')
    counts={}
    for arm in ARMS:
        with torch.random.fork_rng(devices=[]):model=FollowupModel(FollowupModelConfig(arm=arm))
        counts[arm]={'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'total_parameters':sum(p.numel() for p in model.parameters())}
    environment={'python':platform.python_version()}
    for name in ('torch','numpy','pandas','scikit-learn','rdkit'):
        try:environment[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:environment[name]='not installed'
    result={'historical_ensemble_sha256':original['sha256'],'frozen_prediction_sha256':sha256(PREDECESSOR/'verification/ensemble_test_predictions.parquet'),
        'verified_pairs':len(frozen),'metrics':metric,'fresh_inference_reproduction':reproduction['members'],
        'reproduction_note':'existing independently rerun inference within one BF16 output ULP, not bitwise; original predictions remain authoritative',
        'ligand_pretraining_epochs':epochs,'upstream_shapes':{'protein':1152,'ligand_tokens':96,'ligand_graph':288},
        'followup_trainable_parameters':counts,'historical_trainable_per_member':19434269,
        'encoder_output_mappings':'residue masks/positions and bond/atom token mappings verified by focused tests; no encoder substitution',
        'new_GPU_profile':'pending predecessor completion','environment':environment,'at':timestamp()}
    write_json(root/'audit/complete.json',result);return result


def predecessor_gate(predecessor=PREDECESSOR):
    import psutil
    predecessor=Path(predecessor);state=read(predecessor/'status.json',{})
    needed=('verify','prepare','structures','exposure','fishing','cache','generator','docking','report')
    incomplete=[name for name in needed if state.get('steps',{}).get(name,{}).get('state')!='complete']
    from bindra.manuscript.generator_schedule import completion
    fits=completion(predecessor/'generator')
    dock=read(predecessor/'docking/summary.json',{})
    alive=psutil.pid_exists(state.get('pid',0))
    passed=state.get('state')=='complete' and not incomplete and fits['complete'] and dock.get('generated_assessment_complete') is True and not alive
    return {'passed':passed,'predecessor_state':state.get('state'),'active_step':state.get('active_step'),
        'incomplete_steps':incomplete,'completed_generator_fits':fits['completed_fits'],'planned_generator_fits':fits['planned_fits'],'generated_docking_complete':dock.get('generated_assessment_complete',False),
        'worker_alive':alive,'error':state.get('error'),'checked_at':timestamp()}


def require_gpu_gate(root,*,wait=False):
    while True:
        gate=predecessor_gate();write_json(Path(root)/'dependency.json',gate)
        if gate['passed']:return gate
        if not wait:raise RuntimeError('follow-up GPU work deferred until current ensemble study completes')
        status=read(Path(root)/'status.json',{});status.update(state='waiting_for_predecessor',active_stage='dependency',dependency=gate)
        write_json(Path(root)/'status.json',status)
        time.sleep(15)


def acquire_worker_lock(path):
    """Recover a dead worker's lock without ever replacing a live worker."""
    import psutil
    path=Path(path)
    try:descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        try:previous=int(path.read_text().strip())
        except (ValueError,OSError):raise RuntimeError('unreadable follow-up worker lock; inspect before resuming') from None
        if previous<=0 or psutil.pid_exists(previous):raise RuntimeError(f'follow-up worker already exists: {previous}')
        path.unlink()
        descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)


def frames(root,dataset,protocol):
    folder=Path(root)/'data'/dataset;frame=pd.read_parquet(folder/'pairs.parquet')
    manifest=read(folder/protocol/'manifest.json')
    from bindra.manuscript.followup_data import _frame_hash
    if manifest.get('source_frame_sha256') and _frame_hash(frame)!=manifest['source_frame_sha256']:raise ValueError('frozen source frame changed')
    for name,key in (('assignments','assignments_sha256'),('exclusions','exclusions_sha256')):
        if manifest.get(key) and sha256(folder/protocol/(name+'.parquet'))!=manifest[key]:raise ValueError(f'frozen split {name} changed')
    assignment=pd.read_parquet(folder/protocol/'assignments.parquet')
    if frame.pair_id.duplicated().any() or assignment.pair_id.duplicated().any():raise ValueError('duplicate source/assignment IDs')
    exclusions=pd.read_parquet(folder/protocol/'exclusions.parquet')
    if len(exclusions):
        if exclusions.pair_id.duplicated().any() or set(exclusions.pair_id)&set(assignment.pair_id):raise ValueError('invalid excluded pair assignment')
        excluded=exclusions.copy();excluded['partition']='quarantine';excluded['full_train']=False
        assignment=pd.concat([assignment,excluded],ignore_index=True)
    if set(assignment.pair_id)!=set(frame.pair_id):raise ValueError('source/partition/exclusion IDs do not form an exhaustive assignment')
    joined=frame.merge(assignment,on='pair_id',how='left',validate='one_to_one',suffixes=('','_assignment'))
    if joined.partition.isna().any():raise ValueError('missing follow-up pair assignment')
    return joined,manifest


def pilot(root,dataset,protocol,store,device):
    from bindra.manuscript.followup_training import fit,FitConfig,TUNING
    from bindra.manuscript.followup_models import FollowupModelConfig
    frame,manifest=frames(root,dataset,protocol);out=Path(root)/'experiments'/dataset/protocol
    if not manifest['runnable']:
        write_json(out/'not_evaluated.json',{'reason':'empty or invalid split partitions','manifest':manifest});return None
    arms=('A','B','C','D','E','F','G','C-matched') if dataset=='davis' and protocol=='warm' else ('E','C-matched','F','G')
    from .followup_confirmation import ordered_arms
    # A validation-selected main model must be represented in cold comparisons.
    if protocol!='warm':arms=tuple(ordered_arms(root,dataset,protocol,arms))
    records=[]
    for arm in arms:
        for index,configuration in enumerate(TUNING):
            destination=out/arm/'tuning'/f'configuration-{index:02}'
            model_config=FollowupModelConfig(arm=arm,label_scale=manifest['scale'],dropout=configuration['dropout'])
            fit_config=FitConfig(learning_rate=configuration['learning_rate'])
            checkpoint=fit(model_config,store,frame[frame.partition=='train'],frame[frame.partition=='val'],destination,config=fit_config,device=device)
            complete=read(destination/'complete.json');records.append({'arm':arm,'configuration':index,**configuration,
                'validation_mse':complete['best_validation_mse'],'duration':complete['best_epoch'],'checkpoint':str(checkpoint)})
    choices={arm:min((row for row in records if row['arm']==arm),key=lambda row:(row['validation_mse'],row['configuration'])) for arm in arms}
    alternative=min(('F','G'),key=lambda arm:(choices[arm]['validation_mse'],arm))
    selection={'selection':'validation MSE only; no test labels','arms':choices,'alternative':alternative,
        'final_arms':list(arms) if dataset=='davis' and protocol=='warm' else ['E','C-matched',alternative],
        'protocol_manifest_sha256':sha256(Path(root)/'data'/dataset/protocol/'manifest.json')}
    if dataset=='davis' and protocol!='warm':
        selection['final_arms']=ordered_arms(root,dataset,protocol,selection['final_arms'])
    immutable(out/'selection.json',selection);pd.DataFrame(records).to_csv(out/'tuning_results.csv',index=False)
    return selection


def train(root,dataset,protocol,store,device):
    from bindra.manuscript.followup_training import fit,FitConfig,SEEDS
    from bindra.manuscript.followup_models import FollowupModelConfig
    frame,manifest=frames(root,dataset,protocol);out=Path(root)/'experiments'/dataset/protocol
    choice=read(out/'selection.json')
    if choice is None:return None
    official=dataset in ('davis','kiba') and protocol=='warm'
    from .followup_confirmation import policy,verify_completed,ordered_arms,refit_duration
    if dataset=='davis' and policy(root) is not None:verify_completed(root)
    for arm in ordered_arms(root,dataset,protocol,choice['final_arms']):
        selected=choice['arms'][arm]
        training=frame[frame.full_train] if official else frame[frame.partition=='train']
        for seed in SEEDS:
            duration=refit_duration(root,arm,selected['duration']) if dataset=='davis' and official else selected['duration']
            fit_config=FitConfig(seed=seed,learning_rate=selected['learning_rate'],fixed_epochs=duration if official else None)
            model_config=FollowupModelConfig(arm=arm,label_scale=manifest['scale'],dropout=selected['dropout'])
            fit(model_config,store,training,None if official else frame[frame.partition=='val'],out/arm/f'seed-{seed}',config=fit_config,device=device)
    return choice


def _metrics(frame,predictions,scale):
    from bindra.manuscript.protocol import regression_metrics
    result=regression_metrics(frame.label.to_numpy(),predictions,scale=scale,threshold=7. if scale=='pKd' else 12.1)
    target=[]
    for sequence,group in frame.assign(_prediction=predictions).groupby('sequence'):
        if len(group)>1 and group.label.nunique()>1:
            value=regression_metrics(group.label,group._prediction,scale=scale)
            target.append({'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),'n':len(group),
                'CI':value['concordance_index'],'Spearman':value.get('spearman')})
    result['within_target']={'n_targets':len(target),'macro_CI':float(np.mean([x['CI'] for x in target])) if target else None,
        'per_target':target}
    return result


def require_checkpoint_contract(saved,training,validation,scale,store):
    """Bind prediction/calibration eligibility to actual saved fit provenance."""
    from bindra.manuscript.followup_training import fingerprint
    identity=saved.get('identity',{})
    if identity.get('training_sha256')!=fingerprint(training):raise ValueError('checkpoint training partition mismatch')
    expected=fingerprint(validation) if validation is not None else None
    if identity.get('validation_sha256')!=expected:raise ValueError('checkpoint validation partition mismatch')
    if identity.get('scale')!=scale or identity.get('model_config',{}).get('label_scale')!=scale:raise ValueError('checkpoint label scale mismatch')
    if identity.get('feature_contract')!=store.manifest:raise ValueError('checkpoint feature/cache contract mismatch')
    if validation is not None and identity.get('fit_config',{}).get('fixed_epochs') is not None:
        raise ValueError('full-pool/fixed-duration checkpoint is calibration ineligible')
    return identity


def evaluate(root,dataset,protocol,store,device):
    from bindra.manuscript.followup_training import load_predictor,predict,SEEDS
    from bindra.manuscript.followup_uncertainty import disagreement_error_summary,risk_coverage_curve
    from bindra.manuscript.report import paired_intervals
    from .followup_confirmation import policy,verify_completed
    if dataset=='davis' and policy(root) is not None:verify_completed(root)
    frame,manifest=frames(root,dataset,protocol);out=Path(root)/'experiments'/dataset/protocol
    selected=read(out/'selection.json')
    if selected is None:return None
    if (out/'complete.json').exists():
        frozen=read(out/'complete.json')
        for name,key in (('results.csv','results_sha256'),('selection.json','selection_sha256'),('paired_contrasts.json','paired_contrasts_sha256')):
            if frozen.get(key) and sha256(out/name)!=frozen[key]:raise ValueError(f'frozen research {name} changed')
        for arm in selected['final_arms']:
            if frozen.get('summary_sha256',{}).get(arm) and sha256(out/arm/'summary.json')!=frozen['summary_sha256'][arm]:raise ValueError('frozen research summary changed')
            summary=read(out/arm/'summary.json')
            if sha256(out/arm/'ensemble_predictions.parquet')!=summary['test_predictions_sha256']:raise ValueError('frozen research predictions changed')
            for seed in SEEDS:
                metrics=read(out/arm/f'seed-{seed}/metrics.json')
                if sha256(out/arm/f'seed-{seed}/best.pt')!=metrics['checkpoint_sha256']:raise ValueError('frozen research member changed')
        return pd.read_csv(out/'results.csv').to_dict('records')
    test=frame[frame.partition=='test'].copy();rows=[];ensemble_predictions={}
    for arm in selected['final_arms']:
        predictions=[];member_metrics=[];member_paths=[]
        for seed in SEEDS:
            checkpoint=out/arm/f'seed-{seed}/best.pt';model,saved=load_predictor(checkpoint,device)
            canonical=dataset in ('davis','kiba') and protocol=='warm'
            contract=require_checkpoint_contract(saved,frame[frame.full_train] if canonical else frame[frame.partition=='train'],
                None if canonical else frame[frame.partition=='val'],manifest['scale'],store)
            if contract['model_config']['arm']!=arm or contract['fit_config']['seed']!=seed:raise ValueError('checkpoint arm/seed mismatch')
            started=time.perf_counter()
            values=predict(model,store,test,device=device,batch_size=read(checkpoint.with_name('memory_profile.json'))['physical_batch'])
            inference_seconds=time.perf_counter()-started
            predictions.append(values)
            metrics=_metrics(test,values,manifest['scale']);member_metrics.append(metrics)
            destination=checkpoint.with_name('test_predictions.parquet')
            export=test[['pair_id','smiles','sequence','label']].copy();export['predicted']=values;export['scale']=manifest['scale'];export.to_parquet(destination,index=False)
            fitting=read(checkpoint.with_name('complete.json'),{})
            write_json(checkpoint.with_name('metrics.json'),{**metrics,'checkpoint_sha256':sha256(checkpoint),
                'performance':{'full_test_inference_seconds':inference_seconds,'inference_pairs_per_second':len(test)/max(inference_seconds,1e-9),
                    'timing_scope':'end-to-end cached input loading, transfers and prediction; excludes encoder-cache creation',
                    **{key:fitting.get(key) for key in ('training_seconds','epochs_completed','trainable_parameters','memory_profile','acceleration')}}});member_paths.append(str(checkpoint))
            del model
        values=np.asarray(predictions).mean(0);spread=np.asarray(predictions).std(0,ddof=1);ensemble_predictions[arm]=values
        export=test[['pair_id','smiles','sequence','label']].copy();export['predicted']=values;export['member_SD']=spread
        for index,seed in enumerate(SEEDS):export[f'prediction_seed_{seed}']=predictions[index]
        export['scale']=manifest['scale'];export.to_parquet(out/arm/'ensemble_predictions.parquet',index=False)
        metric=_metrics(test,values,manifest['scale'])
        intervals=paired_intervals(test,values)
        uncertainty={'disagreement':disagreement_error_summary(values,test.label.to_numpy(),spread),
            'risk_coverage':risk_coverage_curve(values,test.label.to_numpy(),spread,prediction_pair_ids=tuple(test.pair_id.astype(str)))}
        # The calibration helper separately enforces normalized-pair isolation.
        calibration=_calibrate(frame,manifest,out/arm,store,device,member_paths)
        summary={'ensemble_metrics':metric,'member_metrics':member_metrics,'seeds':list(SEEDS),
            'sampling_intervals':intervals,'uncertainty':uncertainty,'calibration':calibration,'test_predictions_sha256':sha256(out/arm/'ensemble_predictions.parquet'),
            'seed_SD':{name:float(np.std([m[name] for m in member_metrics],ddof=1)) for name in ('mse','mae','concordance_index')},
            'test_exposure':'historical benchmark; not a historically untouched dataset' if dataset=='davis' else 'locked follow-up split; upstream and cross-dataset exposure audited separately'}
        write_json(out/arm/'summary.json',summary)
        rows.append({'dataset':dataset,'protocol':protocol,'arm':arm,'scale':manifest['scale'],'n_test':len(test),
            **{key:metric.get(key) for key in ('mse','rmse','mae','concordance_index','pearson','spearman','rm2_deepdta','rm2_conventional','average_precision','trapezoidal_pr_auc')},
            'within_target_macro_CI':metric['within_target']['macro_CI'],'three_seed_prediction_ensemble':True})
    comparisons={}
    if 'C-matched' in ensemble_predictions:
        for arm,values in ensemble_predictions.items():
            if arm!='C-matched':comparisons[f'{arm}_vs_C-matched']=paired_intervals(test,values,ensemble_predictions['C-matched'])
    write_json(out/'paired_contrasts.json',comparisons)
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    write_json(out/'complete.json',{'arms':selected['final_arms'],'test_rows':len(test),'results_sha256':sha256(out/'results.csv'),
        'selection_sha256':sha256(out/'selection.json'),'paired_contrasts_sha256':sha256(out/'paired_contrasts.json'),
        'summary_sha256':{arm:sha256(out/arm/'summary.json') for arm in selected['final_arms']},'at':timestamp()})
    return rows


def _calibrate(frame,manifest,out,store,device,member_paths):
    if not manifest.get('calibration_eligible'):return {'state':'NOT EVALUATED','reason':'official full-pool refit has no independent calibration/validation predictions'}
    from bindra.manuscript import followup_uncertainty as uq
    from bindra.manuscript.followup_training import load_predictor,predict
    def records(part):
        return uq.PartitionRecords(tuple(part.pair_id.astype(str)),tuple(hashlib.sha256((str(a)+'|'+str(b)).encode()).hexdigest() for a,b in zip(part.leakage_key,part.sequence)))
    subsets={name:frame[frame.partition==name].copy() for name in ('train','val','cal','test')}
    if not all(len(part) for part in subsets.values()):return {'state':'NOT EVALUATED','reason':'empty independent partition'}
    matrices={name:[] for name in ('val','cal','test')}
    for checkpoint in member_paths:
        model,saved=load_predictor(checkpoint,device)
        require_checkpoint_contract(saved,subsets['train'],subsets['val'],manifest['scale'],store)
        for name in matrices:
            values=predict(model,store,subsets[name],device=device,batch_size=read(Path(checkpoint).with_name('memory_profile.json'))['physical_batch'])
            matrices[name].append(values)
        del model
    try:
        identity=uq.ModelProvenance.from_training(str(out),manifest['scale'],records(subsets['train']))
        r={name:records(part) for name,part in subsets.items()};members=tuple(sha256(path) for path in member_paths)
        weighted=uq.fit_simplex_weights(np.asarray(matrices['val']).T,subsets['val'].label.to_numpy(),
            member_ids=members,prediction_pair_ids=r['val'].pair_ids,validation=r['val'],training=r['train'],test=r['test'],provenance=identity,calibration=r['cal'])
        cal_predictions=np.asarray(matrices['cal']).mean(0)
        intervals=uq.fit_split_conformal(cal_predictions,subsets['cal'].label.to_numpy(),prediction_pair_ids=r['cal'].pair_ids,
            calibration=r['cal'],training=r['train'],test=r['test'],provenance=identity,validation=r['val'],coverage=.9)
        test_mean=np.asarray(matrices['test']).mean(0)
        evaluated=uq.evaluate_conformal(intervals,test_mean,subsets['test'].label.to_numpy(),prediction_pair_ids=r['test'].pair_ids,test=r['test'],label_scale=manifest['scale'])
        weighted_values=weighted.apply(np.asarray(matrices['test']).T,member_ids=members,prediction_pair_ids=r['test'].pair_ids,label_scale=manifest['scale'])
        result={'state':'complete','validation_weights':asdict(weighted),'weighted_test_metrics':_metrics(subsets['test'],weighted_values,manifest['scale']),
            'uniform_ensemble_90pct_conformal':intervals.to_dict(),'test_coverage':evaluated}
    except ValueError as error:
        # Official aliases/replicates may make a nominal split unsuitable; no fallback calibration.
        result={'state':'NOT EVALUATED','reason':str(error)}
    write_json(out/'calibration.json',result);return result


def evaluate_classical(root,dataset,protocol):
    """Score frozen classical outputs separately from hyperparameter selection."""
    from bindra.manuscript.report import paired_intervals
    frame,manifest=frames(root,dataset,protocol);out=Path(root)/'classical'/dataset/protocol
    authoritative=read(out/'complete.json',{})
    if not authoritative.get('artifact_sha256'):raise ValueError('classical completed provenance missing')
    for name,digest in authoritative['artifact_sha256'].items():
        if not (out/name).is_file() or sha256(out/name)!=digest:raise ValueError(f'frozen classical artifact changed: {name}')
    sources={name:sha256(out/name) for name in ('complete.json','predictions.parquet','random_forest_ensemble_predictions.parquet')}
    previous=read(out/'evaluation.json')
    if previous:
        if previous['source_sha256']!=sources:raise ValueError('classical evaluation source changed')
        if sha256(out/'results.csv')!=previous['results_sha256']:raise ValueError('frozen classical results changed')
        return previous
    predictions=pd.read_parquet(out/'predictions.parquet');rf=pd.read_parquet(out/'random_forest_ensemble_predictions.parquet')
    test=frame[frame.partition=='test'].copy();ids=tuple(test.pair_id.astype(str));rows=[];summaries={}
    def aligned(part):
        if part.pair_id.duplicated().any() or not set(ids).issubset(set(part.pair_id.astype(str))):raise ValueError('classical prediction identity mismatch')
        indexed=part.assign(pair_id=part.pair_id.astype(str)).set_index('pair_id').loc[list(ids)]
        if not indexed.partition.eq('test').all() or indexed.supervised_training_row.any():raise ValueError('classical test predictions include supervised/non-test rows')
        if not np.array_equal(indexed.label.to_numpy(),test.label.to_numpy()):raise ValueError('classical prediction labels changed')
        if not (indexed.label_scale==manifest['scale']).all():raise ValueError('classical prediction scale mismatch')
        return indexed.prediction.to_numpy()
    for name,part in [('ridge',predictions[predictions.method=='ridge']),('random_forest',rf)]:
        values=aligned(part);metric=_metrics(test,values,manifest['scale'])
        groups=list(predictions[predictions.method==name].groupby('seed',dropna=False))
        if name=='ridge' and len(groups)!=1:raise ValueError('ridge requires one deterministic fit')
        if name=='random_forest':
            from bindra.manuscript.followup_training import SEEDS
            if {int(seed) for seed,_ in groups}!=set(SEEDS):raise ValueError('random forest requires exactly three declared seeds')
            members=np.asarray([aligned(group) for _,group in groups])
            if not np.allclose(values,members.mean(0),atol=1e-12,rtol=1e-12):raise ValueError('random forest ensemble arithmetic mismatch')
            indexed=rf.assign(pair_id=rf.pair_id.astype(str)).set_index('pair_id').loc[list(ids)]
            if not np.allclose(indexed.member_disagreement,members.std(0,ddof=1),atol=1e-12,rtol=1e-12):raise ValueError('random forest disagreement mismatch')
        seed_metrics=[_metrics(test,aligned(group),manifest['scale']) for _,group in groups]
        summaries[name]={'metrics':metric,'individual_models':seed_metrics,'sampling_intervals':paired_intervals(test,values),
            'deterministic_fit':name=='ridge','seed_SD':{key:float(np.std([row[key] for row in seed_metrics],ddof=1)) if len(seed_metrics)>1 else None for key in ('mse','concordance_index')}}
        rows.append({'dataset':dataset,'protocol':protocol,'arm':name,'scale':manifest['scale'],'n_test':len(test),
            **{key:metric.get(key) for key in ('mse','rmse','mae','concordance_index','pearson','spearman','rm2_deepdta','average_precision','trapezoidal_pr_auc')},
            'three_seed_prediction_ensemble':name=='random_forest'})
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    result={'source_sha256':sources,'results_sha256':sha256(out/'results.csv'),'summaries':summaries,'at':timestamp()}
    write_json(out/'evaluation.json',result);return result


def resolve_device(requested='auto'):
    """Select by physical GPU capability/memory; CUDA ordinals can change."""
    import torch
    from bindra.runtime.device import DeviceRequirement,select_device
    selected=select_device(DeviceRequirement(min_memory_gib=12)) if requested is None or str(requested)=='auto' else torch.device(requested)
    if selected.type=='cuda':
        properties=torch.cuda.get_device_properties(selected)
        if properties.total_memory<12*1024**3:
            raise ValueError(f'{selected} is {properties.name} with less than 12 GiB; use --device auto')
        torch.cuda.set_device(selected)
    return selected


def run(root=DEFAULT_ROOT,stage='all',*,device='auto',wait=False):
    from bindra.manuscript.followup_data import prepare_dataset
    from bindra.manuscript.followup_features import prepare as features,FrozenFeatureStore
    from bindra.manuscript.pipeline import archive_source
    root=Path(root);freeze(root)
    from bindra.manuscript.followup_scope import effective_datasets,effective_execution
    datasets=effective_datasets(root)
    execution=effective_execution(root)
    from bindra.manuscript.followup_resume import install as install_resume_compatibility
    install_resume_compatibility(root)
    from bindra.manuscript.followup_compiler import install as install_compiler_runtime
    install_compiler_runtime(root)
    from bindra.manuscript.followup_performance import install as install_performance,make_store
    install_performance(root)
    lock=root/'worker.lock';acquire_worker_lock(lock)
    state={'state':'running','pid':os.getpid(),'stage_requested':stage,'started_at':timestamp(),
           'datasets':list(datasets),'execution_scope':execution,'steps':read(root/'status.json',{}).get('steps',{})}
    state['controller_implementation_sha256']={str(path):sha256(path) for path in
        (Path(__file__),Path(__file__).with_name('followup_confirmation.py'),
         Path(__file__).with_name('followup_report.py'),Path(__file__).with_name('followup_scope.py'))}
    state['controller_implementation_sha256'][str(Path(__file__).with_name('winner_publication.py'))]=sha256(Path(__file__).with_name('winner_publication.py'))
    def step(key,operation):
        state.update(state='running',active_stage=key);state['steps'][key]={'state':'running','started_at':timestamp()};write_json(root/'status.json',state)
        result=operation()
        if isinstance(result,dict) and result.get('complete') is False:raise RuntimeError(f'{key} has incomplete required computations; see exported exclusions/failures')
        state['steps'][key].update(state='complete',finished_at=timestamp());write_json(root/'status.json',state);return result
    try:
        state['source_archive']=archive_source(root);write_json(root/'status.json',state)
        if stage in ('all','audit'):step('audit',lambda:audit(root))
        if stage in ('all','prepare'):
            for dataset in datasets:step(f'prepare/{dataset}',lambda dataset=dataset:prepare_dataset(dataset,root/'data'))
        if stage not in ('audit','prepare','report'):
            require_gpu_gate(root,wait=wait)
            requested=device;device=resolve_device(requested)
            from bindra.runtime.device import describe_device
            write_json(root/'device.json',{'requested':str(requested),'selected':str(device),
                'description':describe_device(device),'CUDA_DEVICE_ORDER':os.environ.get('CUDA_DEVICE_ORDER'),
                'selection':'automatic physical capability/memory selection' if requested is None or str(requested)=='auto' else 'explicit device validated for memory',
                'at':timestamp()})
            if stage!='explain' and len(datasets)>1:
                from bindra.manuscript.followup_similarity import audit_cross_dataset_proteins
                cross=step('cross_dataset_exposure',lambda:audit_cross_dataset_proteins(root/'data'))
                if cross.get('state')!='complete':raise RuntimeError('cross-dataset protein audit incomplete; see explicit comparison gaps')
            for dataset in datasets if stage!='explain' else ():
                frame=pd.read_parquet(root/'data'/dataset/'pairs.parquet')
                step(f'features/{dataset}',lambda:features(frame,root/'features'/dataset,device=device))
                store=make_store(root,root/'features'/dataset,frame,device)
                from bindra.manuscript.followup_similarity import audit_dataset
                step(f'similarities/{dataset}',lambda:audit_dataset(root/'data'/dataset))
                for protocol in execution['protocols']:
                    if stage=='confirm' and (dataset,protocol)!=('davis','warm'):continue
                    if not read(root/'data'/dataset/protocol/'manifest.json')['runnable']:
                        step(f'not_evaluated/{dataset}/{protocol}',lambda:write_json(root/'experiments'/dataset/protocol/'not_evaluated.json',{'reason':'empty required split partitions; thresholds unchanged'}))
                        continue
                    if stage in ('all','pilot'):step(f'pilot/{dataset}/{protocol}',lambda:pilot(root,dataset,protocol,store,device))
                    if dataset=='davis' and protocol=='warm' and stage in ('all','confirm','train'):
                        from .followup_confirmation import policy,run as confirm
                        if policy(root) is not None:
                            step('confirm/davis/warm',lambda:confirm(root,store,device))
                        from .winner_publication import policy as winner_policy,audit_retained as winner_audit
                        if winner_policy(root) is not None:
                            step('verify_selection/davis/warm',lambda:winner_audit(root,store,device))
                            from .followup_report import report
                            report(root)
                    if stage in ('all','train'):
                        step(f'train/{dataset}/{protocol}',lambda:train(root,dataset,protocol,store,device))
                        if dataset=='davis' and protocol=='warm' and execution['ranking']:
                            from bindra.manuscript.followup_ranking import run as ranking
                            step('ranking/davis',lambda:ranking(root,store,device))
                    if stage in ('all','evaluate'):
                        step(f'evaluate/{dataset}/{protocol}',lambda:evaluate(root,dataset,protocol,store,device))
                        if dataset=='davis':
                            from .winner_publication import policy as winner_policy,audit_retained as winner_audit
                            if winner_policy(root) is not None:
                                step(f'verify_predictions/davis/{protocol}',lambda:winner_audit(root,store,device,protocol=protocol))
                    if stage in ('all','evaluate') and execution['classical']:
                        from bindra.manuscript.followup_classical import run_classical
                        data,_=frames(root,dataset,protocol)
                        assignment=data[['pair_id','partition','full_train']].copy()
                        step(f'classical/{dataset}/{protocol}',lambda:run_classical(frame,assignment,root/'classical'/dataset/protocol,
                            scale=read(root/'data'/dataset/protocol/'manifest.json')['scale'],canonical_full_refit=dataset!='bindingdb' and protocol=='warm'))
                        step(f'classical_evaluate/{dataset}/{protocol}',lambda:evaluate_classical(root,dataset,protocol))
                    from bindra.manuscript.followup_report import report
                    report(root)
            if stage in ('all','explain') and execution['explain']:
                from bindra.manuscript.followup_explanation_study import run as explanations
                step('explain',lambda:explanations(root,device=device))
        if stage in ('all','report'):
            from bindra.manuscript.followup_report import report
            step('report',lambda:report(root))
        state.update(state='complete' if stage=='all' else 'stage_complete',active_stage=None,finished_at=timestamp())
        state['source_archive']=archive_source(root)
    except BaseException as error:
        state.update(state='failed',error=f'{type(error).__name__}: {error}',finished_at=timestamp());raise
    finally:
        write_json(root/'status.json',state);lock.unlink(missing_ok=True)
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default=str(DEFAULT_ROOT));parser.add_argument('--stage',choices=('all',*STAGES),default='all')
    parser.add_argument('--device',default='auto',help='auto selects the capable large GPU; explicit CUDA ordinals are memory-checked');parser.add_argument('--wait-for-current',action='store_true');args=parser.parse_args(argv)
    print(json.dumps(run(args.out,args.stage,device=args.device,wait=args.wait_for_current),default=str))


if __name__=='__main__':main()
