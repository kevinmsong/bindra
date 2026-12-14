"""Read-only presentation data for the Davis dashboard; no model or GPU calls."""
from __future__ import annotations
import json
import math
import re
import statistics
from pathlib import Path


def read(path, default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return default


def finite(value):
    return isinstance(value,(int,float)) and math.isfinite(value)


def quantile(values,p):
    values=sorted(values);x=(len(values)-1)*p;i=int(x);j=min(i+1,len(values)-1)
    return values[i]+(values[j]-values[i])*(x-i)


def seed_rows(directory,seeds,target,current_path,read_json=read):
    rows=[]
    for index,seed in enumerate(seeds,1):
        folder=directory/f'seed-{seed}';pulse=read_json(folder/'progress.json',{}) or {}
        history=(read_json(folder/'history.json',{}) or {}).get('history',[])
        metrics=read_json(folder/'metrics.json')
        trained=(folder/'complete.json').exists()
        scored=metrics is not None and (folder/'test_predictions.parquet').exists()
        active=current_path is not None and str((folder/'history.json').resolve())==str(Path(current_path).resolve())
        status='Scored' if scored else ('Training complete; test pending' if trained else ('Active' if active else ('Interrupted' if history or pulse else 'Queued')))
        rows.append({'seed':seed,'index':index,'status':status,'active':active,'trained':trained,
            'scored':scored,'completed_epochs':len(history),'target_epochs':target,
            'training_mse':history[-1].get('training_mse') if history else None,
            'test_metrics':metrics,'epoch':pulse.get('epoch'),
            'phase':pulse.get('phase'),'checkpoint_sha256':(metrics or {}).get('checkpoint_sha256')})
    return rows


def metric_summary(rows):
    """Only summarize a complete declared seed set; never select the best seed."""
    if not rows or not all(r['scored'] for r in rows):return None
    result={}
    for key in ('mse','rmse','mae','concordance_index','pearson','spearman','rm2_deepdta','average_precision'):
        values=[r['test_metrics'].get(key) for r in rows]
        result[key]={'mean':statistics.mean(values),'sd':statistics.stdev(values) if len(values)>1 else None} if all(finite(v) for v in values) else None
    return result


def literature_milestones(literature,baseline,optimized):
    """Descriptive test-score gaps only; never a significance or SOTA claim."""
    names=('DeepDTA','GraphDTA (GIN)','MGraphDTA','DeepDTAGen','NHGNN-DTA','CurvFlow-DTA','HGTDP-DTA')
    records={r['name']:r for r in literature}
    result=[]
    for name in names:
        row=records.get(name)
        if not row or not finite(row.get('mse')):continue
        gaps={}
        for phase,summary in (('initial',baseline),('optimized',optimized)):
            value=(summary or {}).get('mse') or {}
            gaps[phase+'_mse_gap']=value['mean']-row['mse'] if finite(value.get('mean')) else None
        group=row.get('comparison_group','protocol_unverified')
        qualification=('Different split / unverified protocol' if group.startswith('different_') or group=='protocol_unverified' else
            'Additional affinity graph / predicted contacts' if group=='affinity_graph_and_predicted_contacts' else
            'Additional structural inputs' if group=='additional_structure_related_inputs' else
            'Fold files verified; selection differs' if group=='official_fold_files_verified_selection_qualified' else
            'Fixed folds claimed; pair hashes unverified')
        result.append({**row,**gaps,'qualification':qualification})
    return result


def optimization_curves(directory):
    curves=[]
    for phase,pattern in (('Screening','screening/candidate-*/fold-*/history.json'),
                          ('Confirmation','confirmation/candidate-*/fold-*/history.json'),
                          ('Optimized seed','final/seed-*/history.json')):
        for path in sorted(directory.glob(pattern)):
            data=read(path,{}) or {};rows=data.get('history',[])
            if not rows:continue
            final=phase=='Optimized seed'
            candidate=path.parent.name if final else path.parent.parent.name
            fold=None if final else int(path.parent.name.split('-')[-1])+1
            curves.append({'path':str(path),'label':f'{phase} · {candidate}'+(f' · fold {fold}' if fold else ''),
                'final':final,'seed':int(candidate.split('-')[-1]) if final else None,
                'configuration':candidate,'fold':fold,'config':data.get('config',{}),
                'history':[{'epoch':r['epoch']+1,'training_mse':r.get('training_mse'),
                    'validation_mse':r.get('validation_mse')} for r in rows]})
    return curves


def candidate_rows(directory,screens,confirmed,promotion,selection,active,state,fold_ids=(0,1,2,3,4)):
    """Read frozen settings and validation outcomes; never rank by test scores."""
    specs=(read(directory/'candidates.json',{}) or {}).get('candidates',[])
    screened={r['candidate']['id']:r for r in screens}
    confirmed={r['candidate']['id']:r for r in confirmed}
    promoted={r['id'] for r in promotion.get('candidates',[])}
    ranked=sorted((r for r in screens if r.get('state')=='complete' and finite(r.get('validation_mse'))),
        key=lambda r:(r['validation_mse'],r['candidate']['id']))
    ranks={r['candidate']['id']:i for i,r in enumerate(ranked,1)}
    winner=(selection or {}).get('selected',{}).get('candidate',{}).get('id')
    rows=[]
    for spec in specs:
        identity=spec['id'];screen=screened.get(identity,{})
        screen_histories=sorted((directory/'screening'/identity).glob('fold-*/history.json'))
        screen_history=screen_histories[0] if screen_histories else None
        history=(read(screen_history,{}) or {}).get('history',[]) if screen_history else []
        valid=[r for r in history if finite(r.get('validation_mse'))]
        best=min(valid,key=lambda r:r['validation_mse']) if valid else None
        folds=sum((directory/'confirmation'/identity/f'fold-{fold}'/'complete.json').exists() for fold in fold_ids)
        confirmation=confirmed.get(identity,{})
        values=confirmation.get('fold_mse',[])
        mean=statistics.mean(values) if len(values)==len(fold_ids) and tuple(confirmation.get('fold_ids',fold_ids))==tuple(fold_ids) and all(finite(v) for v in values) else None
        is_active=bool(active and active.get('candidate')==identity and state in ('running','paused','pausing'))
        status=('Selected' if identity==winner else 'Confirmed' if mean is not None else 'Confirming' if folds else
            'Promoted' if identity in promoted else 'Memory excluded' if screen.get('state')=='excluded_memory' else
            'Screened' if screen.get('state')=='complete' else 'Queued')
        if is_active and mean is None:status=('Paused' if state in ('paused','pausing') else active.get('phase','running').replace('_',' ').title())
        rows.append({'id':identity,'architecture':spec['architecture'],'config':spec['config'],
            'status':status,'active':is_active,'screen_rank':ranks.get(identity),
            'screening_validation_mse':screen.get('validation_mse'),'screening_epochs':screen.get('epochs'),
            'screening_state':screen.get('state'),
            'screening_best_epoch':best['epoch']+1 if best else None,
            'screening_curve_path':str(screen_history) if screen_history else None,
            'confirmation_folds':folds,'confirmation_fold_total':len(fold_ids),'confirmation_mean_mse':mean,'promoted':identity in promoted,
            'exclusion_reason':screen.get('reason')})
    return rows


def timing(current,seeds):
    pulse=(current or {}).get('telemetry') or {};history=(current or {}).get('history') or []
    times=[]
    if current and current.get('path'):
        saved=read(Path(current['path']),{}) or {}
        times=[r['seconds'] for r in saved.get('history',[])[-10:] if finite(r.get('seconds')) and r['seconds']>0]
    completed=int(pulse.get('completed_epoch',len(history)));target=pulse.get('epoch_cap')
    processed=pulse.get('pairs_processed',0);total=pulse.get('pairs_total',0)
    fraction=min(1.,max(0.,processed/total)) if total else 0.
    phase=pulse.get('phase')
    if phase in ('epoch_complete','complete'):fraction=0.
    if pulse.get('process_alive') is False or phase in ('paused','discontinued'):fraction=0.
    remaining=max(0.,target-completed-fraction) if target else None
    median=statistics.median(times) if times else None
    ready=len(times)>=3
    result={'observed_epochs':len(times),'median_epoch_seconds':median,
        'current_seed_remaining_seconds':remaining*median if ready and remaining is not None else None,
        'current_seed_range_seconds':[remaining*quantile(times,.1),remaining*quantile(times,.9)] if ready and remaining is not None else None,
        'all_baseline_training_remaining_seconds':None,
        'note':'Training-work estimate from up to 10 saved epochs; excludes future setup, checkpoint I/O, test scoring and pauses. Optimization time is not estimated.'}
    if ready and current and current.get('final') and current.get('model')=='bindra' and target:
        epochs=sum(max(0,target-r['completed_epochs']) for r in seeds if not r['trained'])-fraction
        result['all_baseline_training_remaining_seconds']=max(0,epochs)*median
    elapsed=pulse.get('epoch_elapsed_seconds')
    result['current_epoch_pairs_per_second']=processed/elapsed if elapsed and processed else None
    return result


def details(root,snapshot):
    root=Path(root)
    from bindra.manuscript.protocol import benchmark_seeds,baseline_benchmark_seeds,screening_candidate_ids,confirmation_candidate_count,confirmation_fold_ids,study_amendments
    seeds=benchmark_seeds(root);policy=study_amendments(root)
    base=root/'davis/matched/bindra';selection=read(base/'selection.json')
    current=snapshot.get('current');path=(current or {}).get('path')
    initial_seeds=baseline_benchmark_seeds(root)
    baseline=seed_rows(base,initial_seeds,(selection or {}).get('final_epochs'),path)
    optimized=root/'davis/optimization';optimized_selection=read(optimized/'selection.json')
    optimized_seeds=seed_rows(optimized/'final',seeds,(optimized_selection or {}).get('final_epochs'),path)
    if snapshot.get('state')!='running':
        for row in baseline+optimized_seeds:
            if row['active'] and not row['trained']:row['status']='Paused' if snapshot.get('state') in ('paused','pausing') else 'Stopped'
    plan=read(root/'davis_optimization_plan.json',{}) or {}
    specs=(read(optimized/'candidates.json',{}) or {}).get('candidates',[])
    eligible=screening_candidate_ids(root,specs)
    screening_total=len(eligible) if specs else plan.get('candidate_count',0)
    screens=(read(optimized/'screening_results.json',{}) or {}).get('records',[])
    confirmed=(read(optimized/'confirmation_results.json',{}) or {}).get('records',[])
    promotion=read(optimized/'promotion.json',{}) or {}
    confirmation_limit=confirmation_candidate_count(root,plan.get('confirmation',{}).get('promote',8))
    fold_ids=confirmation_fold_ids(root,plan.get('confirmation',{}).get('folds',(0,1,2,3,4)))
    original_promoted=promotion.get('candidates',[])
    scheduled_promoted=original_promoted[:confirmation_limit]
    confirmation_skipped=[r['id'] for r in original_promoted[confirmation_limit:]]
    promotion_count=len(scheduled_promoted) if original_promoted else confirmation_limit
    confirmation_complete=sum((optimized/'confirmation'/c['id']/f'fold-{f}'/'complete.json').exists() for c in scheduled_promoted for f in fold_ids)
    active=snapshot.get('optimization') if snapshot.get('active_step')=='davis_optimization' else None
    rows=candidate_rows(optimized,screens,confirmed,{'candidates':scheduled_promoted},optimized_selection,active,snapshot.get('state'),fold_ids)
    for row in rows:
        row['screening_eligible']=row['id'] in eligible
        if not row['screening_eligible']:row['status']='Skipped by request'
        row['confirmation_skipped']=row['id'] in confirmation_skipped
        if row['confirmation_skipped']:row['status']='Confirmation skipped'
    initial_complete=all(r['scored'] for r in baseline)
    initial_trained=all(r['trained'] for r in baseline)
    handoff=(f'Final {len(seeds)}-seed evaluation is complete.' if all(r['scored'] for r in optimized_seeds) else
        f'Candidate locked; {len(seeds)} final refits and official-test evaluations follow automatically.' if optimized_selection else
        f'Optimization is underway: screening, then {len(fold_ids)}-fold confirmation. Selection uses validation MSE.' if snapshot.get('active_step')=='davis_optimization' else
        'Initial baseline exported. Optimization is the next scheduled stage.' if initial_complete else
        'Baseline training is complete. Export official-test results, then start optimization automatically.' if initial_trained else
        f"Finish the {len(initial_seeds)}-seed baseline and export its official-test results, then start the {screening_total}-candidate screen automatically.")
    cutoff=policy.get('optimization',{}).get('screening_stop_after_candidate')
    if cutoff and active and active.get('phase')=='screening':
        handoff=f'Finish screening through {cutoff} inclusive ({screening_total} candidates), then confirm the top {promotion_count} with {len(fold_ids)} validation folds each.'
    elif active and active.get('phase')=='confirmation':
        handoff=f'Confirm the top {promotion_count} screening candidates across {len(fold_ids)} folds ({promotion_count*len(fold_ids)} fits), then select by mean validation MSE and evaluate {len(seeds)} final seeds.'
    requested=policy.get('optimization',{}).get('selected_candidate_id')
    if requested and not all(r['scored'] for r in optimized_seeds):
        handoff=f'{requested} was selected explicitly by the user. Retain its completed validation results, derive training duration from those folds, and run {len(seeds)} final refits/test evaluations. Other confirmation candidates are skipped.'
    stages=[
        {'id':'validation','name':'Initial cross-validation','done':snapshot['completed_tuning_trials'],
         'total':snapshot['total_tuning_trials'],'state':'complete' if snapshot['completed_tuning_trials']==snapshot['total_tuning_trials'] else 'active'},
        {'id':'baseline','name':f'Initial benchmark ({len(initial_seeds)} seed'+('s)' if len(initial_seeds)>1 else ')'),'done':sum(r['scored'] for r in baseline),'total':len(initial_seeds),
         'state':'complete' if all(r['scored'] for r in baseline) else ('active' if selection else 'queued')},
        {'id':'optimization','name':'Validation-only optimization','done':len(screens),
         'total':screening_total,'state':'complete' if optimized_selection or (optimized/'complete.json').exists() else ('active' if snapshot.get('active_step')=='davis_optimization' else 'queued')},
        {'id':'optimized','name':f'Final {len(seeds)}-seed benchmark','done':sum(r['scored'] for r in optimized_seeds),'total':len(seeds),
         'state':'complete' if all(r['scored'] for r in optimized_seeds) else ('active' if optimized_selection else 'queued')},
    ]
    configs=[]
    for c in snapshot['configurations']:
        matching=[t for t in snapshot['trials'] if t['configuration']==c['configuration']]
        scores=[t['best_validation_mse'] for t in matching if t['complete']]
        durations=[t['best_epoch'] for t in matching if t['complete']]
        configs.append({**c,'config':matching[0]['config'] if matching else {},
            'fold_sd':statistics.stdev(scores) if len(scores)==5 else None,
            'median_best_epoch':statistics.median(durations) if len(durations)==5 else None,
            'selected':bool(selection and selection['selected'].get('configuration_id')==c['configuration'])})
    configs.sort(key=lambda c:(c['mean_validation_mse'] is None,c['mean_validation_mse'] or 0,c['configuration']))
    runtime=read(base/'runtime.json',{}) or {};architecture=read(root/'benchmark_architecture.json',{}) or {}
    gpu=re.sub(r', [\d.]+ of [\d.]+ GiB free','',str(runtime.get('device','Not recorded')))
    literature=[]
    for entry in (read(root/'literature_registry.json',{}) or {}).get('models',[]):
        name=entry.get('name','')
        if name not in ('DeepDTA','WideDTA','MGraphDTA','NHGNN-DTA','DeepDTAGen','SSM-DTA','HCAF-DTA','HGTDP-DTA','CurvFlow-DTA') and not (name.startswith('GraphDTA') and 'GIN' in name) and not (name.startswith('DeepDTA (') and 'canonical' in name):continue
        metrics=entry.get('davis') or {}
        if not finite(metrics.get('mse')):continue
        literature.append({'name':name,'year':entry.get('year'),'mse':metrics.get('mse'),'ci':metrics.get('ci'),
            'source':entry.get('source'),'publication_status':entry.get('publication_status','Unverified'),
            'comparison_group':entry.get('comparison_group','unverified'),'split_note':entry.get('split_note'),
            'selection_policy':entry.get('selection_policy')})
    literature.sort(key=lambda r:(r['year'] or 0,r['name']))
    baseline_summary=metric_summary(baseline);optimized_summary=metric_summary(optimized_seeds)
    return {'dashboard':{
        'selection':selection,'seed_rows':baseline,'optimized_seed_rows':optimized_seeds,
        'test_summary':baseline_summary,'optimized_test_summary':optimized_summary,
        'stages':stages,'configuration_rows':configs,'dispositions':policy.get('discontinued_configurations',[]),
        'timing':timing(current,baseline),'handoff':{'message':handoff,
            'skipped_initial_seeds':policy.get('skipped_initial_benchmark_seeds',[]),
            'automatic':snapshot.get('state')=='running'},
        'hardware':{'device':gpu,'precision':runtime.get('precision'),'trainable_parameters':architecture.get('trainable_parameters'),
                    'architecture':architecture.get('profile'),'shape':architecture.get('shape')},
        'optimization':{'plan':plan,'frozen':(optimized/'candidates.json').exists(),
            'screening_total':screening_total,'skipped_candidates':[c['id'] for c in specs if c['id'] not in eligible],
            'screened':len(screens),'excluded_memory':sum(r.get('state')=='excluded_memory' for r in screens),
            'confirmation_candidate_count':promotion_count,'confirmation_skipped_candidates':confirmation_skipped,
            'confirmed_candidates':sum(r['candidate']['id'] in {c['id'] for c in scheduled_promoted} for r in confirmed),'confirmation_folds_done':confirmation_complete,
            'confirmation_fold_ids':list(fold_ids),'confirmation_folds_total':promotion_count*len(fold_ids),'selection':optimized_selection,
            'requested_candidate_id':requested,'active':active,'candidates':rows,'tested_candidates':[r for r in rows if r['screening_state'] in ('complete','excluded_memory')],
            'curves':optimization_curves(optimized),
            'effective_test_policy':policy.get('optimization',{}).get('test_policy',plan.get('test_policy'))},
        'exports':{'live_snapshot':'/progress.json'},
        'literature':literature,'literature_milestones':literature_milestones(literature,baseline_summary,optimized_summary),
        'scope':{'dataset':'Davis','training_pairs':25046,'test_pairs':5010,'endpoint':'pKd',
                 'selection_metric':f'Mean {len(fold_ids)}-fold validation MSE for optimization; original selection uses five folds','seeds':list(seeds),'baseline_seeds':list(initial_seeds)},
    }}
