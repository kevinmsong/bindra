"""Davis-only, validation-selected optimization with a frozen search policy.

The initial validation-selected model is tested on the declared baseline seeds first. The search
space is frozen BEFORE those test results exist. Neither their predictions nor
metrics are read by search generation, promotion, or model selection. Subsequent
test evaluation is a declared second benchmark evaluation, not an untouched test.
"""
from __future__ import annotations
import gc
import json
import math
from pathlib import Path
import numpy as np
import torch
from bindra.manuscript.artifacts import write_json,sha256,timestamp
from bindra.manuscript.protocol import benchmark_datasets,benchmark_seeds,baseline_benchmark_seeds,screening_candidate_ids,confirmation_candidate_count,confirmation_fold_ids,study_amendments,load_benchmark,SEEDS

DEFAULT_PLAN = {
    'schema':'davis-validation-optimization-v1', 'dataset':'davis', 'search_seed':20261015,
    'candidate_count':36, 'hyperparameter_candidates':24,
    'screening':{'fold':0,'max_epochs':60,'patience':12},
    'confirmation':{'promote':8,'folds':[0,1,2,3,4],'max_epochs':200,'patience':25},
    'architectures':['deeper192','wider256','deeper256','pool4_192','ffn4_192'],
    'space':{'lr_multiplier':[.25,.5,.75,1.,1.5,2.], 'dropout':[.05,.1,.15,.2,.3],
             'protein_lr_multiplier':[.02,.05,.1,.2], 'optimizer':['adam','adamw'],
             'weight_decay':[0.,1e-5,1e-4,1e-3], 'lr_schedule':['constant','cosine_warmup']},
    'initialization':'fresh supervised weights; same audited 5-epoch ligand refit and ESM-C final-block initialization',
    'promotion':'lowest screening validation MSE; fixed fold, tie by candidate ID',
    'selection':'lowest mean of five best validation MSEs; initial-grid winner retained as control',
    'final_duration':'ceil(median best validation epoch), never chosen on test',
    'test_policy':'initial five-seed baseline, then independent five-seed optimized evaluation; no test-based selection',
    'prior_test_exposure':'Davis is not historically untouched; both benchmark phases disclosed',
}


def plan_for(root):
    path=Path(root)/'davis_optimization_plan.json'
    plan=json.loads(path.read_text())
    if plan.get('dataset')!='davis' or plan.get('schema')!=DEFAULT_PLAN['schema']:
        raise ValueError('unsupported optimization plan')
    if plan['candidate_count']<2 or not 1<plan['hyperparameter_candidates']<=plan['candidate_count']:
        raise ValueError('invalid search budget')
    if plan['confirmation']['folds']!=[0,1,2,3,4]:raise ValueError('confirmation requires all five official training folds')
    return plan


def candidate_specs(selected,plan):
    """Only the CV-selected configuration enters generation; no test argument."""
    rng=np.random.default_rng(plan['search_seed']);space=plan['space'];anchor=selected['config']
    candidates=[{'id':'candidate-000','architecture':'wider192','config':dict(anchor)}]
    seen={json.dumps(candidates[0],sort_keys=True)};attempts=0
    while len(candidates)<plan['candidate_count']:
        attempts+=1
        if attempts>10000:raise ValueError('search space cannot supply the requested unique candidates')
        index=len(candidates)
        architecture='wider192' if index<plan['hyperparameter_candidates'] else plan['architectures'][(index-plan['hyperparameter_candidates'])%len(plan['architectures'])]
        pick=lambda key:space[key][int(rng.integers(len(space[key])))]
        config={'learning_rate':float(np.clip(anchor['learning_rate']*pick('lr_multiplier'),1e-5,1e-3)),
                'dropout':float(pick('dropout')),'protein_lr_multiplier':float(pick('protein_lr_multiplier')),
                'optimizer':pick('optimizer'),'weight_decay':float(pick('weight_decay')),
                'lr_schedule':pick('lr_schedule'),'schedule_epochs':200,'warmup_epochs':5}
        key=json.dumps({'architecture':architecture,'config':config},sort_keys=True)
        if key in seen:continue
        seen.add(key);candidates.append({'id':f'candidate-{index:03d}','architecture':architecture,'config':config})
    return candidates


def freeze_candidates(root,selected):
    root=Path(root);plan=plan_for(root)
    payload={'plan_sha256':sha256(root/'davis_optimization_plan.json'),
             'anchor_configuration':selected['config'], 'candidates':candidate_specs(selected,plan),
             'official_test_used':False}
    path=root/'davis/optimization/candidates.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if any(previous.get(k)!=v for k,v in payload.items()):raise ValueError('optimization search is frozen; refusing a changed plan or anchor')
        return previous
    # A new search cannot be quietly installed after first-stage test release.
    if list((root/'davis/matched/bindra').glob('seed-*/metrics.json')):
        raise ValueError('freeze the optimization search before baseline test metrics are released')
    write_json(path,dict(payload,frozen_at=timestamp()))
    return json.loads(path.read_text())


def rank_candidates(records,limit):
    valid=[r for r in records if r.get('state')=='complete' and np.isfinite(r['validation_mse'])]
    return sorted(valid,key=lambda r:(r['validation_mse'],r['candidate']['id']))[:limit]


def select_champion(records,fold_ids=(0,1,2,3,4),candidate_id=None):
    for record in records:
        if len(record['fold_mse'])!=len(fold_ids) or len(record['durations'])!=len(fold_ids) or not np.isfinite(record['fold_mse']).all():
            raise ValueError(f'champion selection requires {len(fold_ids)} finite validation fold scores')
        if tuple(record.get('fold_ids',fold_ids))!=tuple(fold_ids):
            raise ValueError('champion candidates must use the same declared validation folds')
        if record.get('test_used_for_selection'):raise ValueError('test-driven candidate is ineligible')
    if candidate_id is not None:
        chosen=[r for r in records if r['candidate']['id']==candidate_id]
        if len(chosen)!=1:raise ValueError('user-selected candidate must have complete eligible confirmation results')
        return chosen[0]
    return min(records,key=lambda r:(float(np.mean(r['fold_mse'])),r['candidate']['id']))


def run(root):
    from bindra.manuscript import benchmark_training as training
    from bindra.encoders.protein_last import UpstreamWindowCache
    from bindra.manuscript.memory_profile import profile_training_batch
    from bindra.runtime.device import select_device,DeviceRequirement
    root=Path(root);benchmark_datasets(root);plan=plan_for(root)
    baseline=root/'davis/matched/bindra';selection=json.loads((baseline/'selection.json').read_text())
    frozen=freeze_candidates(root,selection['selected'])
    eligible=screening_candidate_ids(root,frozen['candidates'])
    skipped=[c['id'] for c in frozen['candidates'] if c['id'] not in eligible]
    scope={'eligible_candidate_ids':list(eligible),'skipped_candidate_ids':skipped,
        'frozen_candidates_sha256':sha256(root/'davis/optimization/candidates.json'),
        'reason':'explicit user screening cutoff' if skipped else 'full frozen screening budget'}
    scope_path=root/'davis/optimization/screening_scope.json'
    if scope_path.exists() and json.loads(scope_path.read_text())!=scope and (scope_path.parent/'promotion.json').exists():
        raise ValueError('screening scope cannot change after promotion is frozen')
    write_json(scope_path,scope)
    if any(not (baseline/f'seed-{s}/metrics.json').exists() for s in baseline_benchmark_seeds(root)):
        raise ValueError('the declared initial benchmark must finish before optimization')
    benchmark=load_benchmark('davis');device=select_device(DeviceRequirement(min_memory_gib=12))
    torch.cuda.set_device(device);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    inputs=training.EntityInputs(benchmark,'bindra')
    inputs.upstream_windows=UpstreamWindowCache(root/'protein_upstream')
    ligand=root/'pretrain-cold_drug-broad-ligand/refit-all-eligible/last.pt'
    protein=root/'protein_upstream/last_block_initial.pt';out=root/'davis/optimization'
    status_path=root/'optimization_status.json';gated=set()

    def fit_trial(candidate,path,train,val,epochs,patience,phase,seed=SEEDS[0],final=False):
        write_json(status_path,{'state':'running','phase':phase,'candidate':candidate['id'],
            'architecture':candidate['architecture'],'active_trial':str(path),'updated_at':timestamp()})
        architecture=candidate['architecture']
        if architecture not in gated:
            profile_training_batch(benchmark,inputs,device,root,architecture=architecture,
                protein_last_initial=protein,ligand_pretraining=ligand)
            gated.add(architecture)
        return training.fit(benchmark,'bindra',inputs,train,val,config=candidate['config'],seed=seed,
            out=path,device=device,max_epochs=epochs,patience=patience,batch_size=64,final=final,
            ligand_pretraining=ligand,protein_last_initial=protein,architecture=architecture)

    screens=[];screen=plan['screening'];train,val=benchmark.inner(screen['fold'])
    for candidate in frozen['candidates']:
        if candidate['id'] not in eligible:continue
        path=out/'screening'/candidate['id']/f"fold-{screen['fold']}"
        result_path=path.parent/'screening_result.json'
        if result_path.exists():
            record=json.loads(result_path.read_text())
            if record['candidate']!=candidate:raise ValueError('screening candidate changed on resume')
            screens.append(record);continue
        record={'candidate':candidate}
        try:
            history=fit_trial(candidate,path,train,val,screen['max_epochs'],screen['patience'],'screening')
            best=min(history,key=lambda h:h['validation_mse'])
            record.update(state='complete',validation_mse=best['validation_mse'],epochs=len(history))
        except torch.cuda.OutOfMemoryError as exc:
            # A failed larger architecture is recorded, never silently down-sized.
            record.update(state='excluded_memory',reason=str(exc));gc.collect();torch.cuda.empty_cache()
        write_json(result_path,record)
        screens.append(record);write_json(out/'screening_results.json',{'records':screens,'test_used':False,**scope})
    write_json(out/'screening_results.json',{'records':screens,'test_used':False,**scope})
    promoted=[r['candidate'] for r in rank_candidates(screens,plan['confirmation']['promote'])]
    promotion_path=out/'promotion.json'
    promotion={'candidates':promoted,'test_used':False,'screening_sha256':sha256(out/'screening_results.json')}
    if promotion_path.exists() and json.loads(promotion_path.read_text())!=promotion:raise ValueError('promotion changed on resume')
    write_json(promotion_path,promotion)
    confirm_count=confirmation_candidate_count(root,plan['confirmation']['promote'])
    fold_ids=confirmation_fold_ids(root,plan['confirmation']['folds'])
    confirmation_candidates=promoted[:confirm_count]
    confirmation_scope={'candidate_ids':[c['id'] for c in confirmation_candidates],
        'fold_ids':list(fold_ids),
        'skipped_candidate_ids':[c['id'] for c in promoted[confirm_count:]],
        'promotion_sha256':sha256(promotion_path),'selection_metric':'screening validation MSE',
        'test_used':False}
    confirmation_scope_path=out/'confirmation_scope.json'
    if confirmation_scope_path.exists() and json.loads(confirmation_scope_path.read_text())!=confirmation_scope and (out/'selection.json').exists():
        raise ValueError('confirmation scope cannot change after optimized selection')
    write_json(confirmation_scope_path,confirmation_scope)
    original={'candidate':{'id':'initial-grid-winner','architecture':'wider192','config':selection['selected']['config']},
              'fold_mse':[selection['selected']['fold_mse'][f] for f in fold_ids],
              'durations':[selection['selected']['durations'][f] for f in fold_ids],
              'fold_ids':list(fold_ids),'test_used_for_selection':False,
              'control_source':'original validation results restricted to the same declared confirmation folds'}
    confirmed=[original];confirm=plan['confirmation']
    for candidate in confirmation_candidates:
        scores=[];durations=[]
        for fold in fold_ids:
            train,val=benchmark.inner(fold);path=out/'confirmation'/candidate['id']/f'fold-{fold}'
            # Fresh confirmation fits; screening checkpoints are not warm starts.
            history=fit_trial(candidate,path,train,val,confirm['max_epochs'],confirm['patience'],'confirmation')
            best=min(history,key=lambda h:h['validation_mse']);scores.append(best['validation_mse']);durations.append(best['epoch']+1)
        confirmed.append({'candidate':candidate,'fold_mse':scores,'durations':durations,'fold_ids':list(fold_ids),'test_used_for_selection':False})
        write_json(out/'confirmation_results.json',{'records':confirmed,'test_used':False})
    requested=study_amendments(root).get('optimization',{}).get('selected_candidate_id')
    winner=select_champion(confirmed,fold_ids=fold_ids,candidate_id=requested);duration=math.ceil(float(np.median(winner['durations'])))
    final_selection={'selected':winner,'all_confirmed':confirmed,'final_epochs':duration,
                     'final_seeds':benchmark_seeds(root),'test_used_for_selection':False,
                     'confirmation_candidate_ids':confirmation_scope['candidate_ids'],
                     'confirmation_fold_ids':list(fold_ids),'selection_metric':f'mean {len(fold_ids)}-fold validation MSE',
                     'selected_by':'explicit user choice' if requested is not None else 'lowest mean validation MSE',
                     'duration_selected_by':'ceil median best epoch on the declared validation folds',
                     'initial_benchmark_test_exposure_disclosed':True,'search_frozen_sha256':sha256(out/'candidates.json')}
    destination=out/'selection.json'
    if destination.exists() and json.loads(destination.read_text())!=json.loads(json.dumps(final_selection)):
        raise ValueError('refusing to change the locked optimized selection')
    write_json(destination,final_selection)
    for seed in benchmark_seeds(root):
        candidate=winner['candidate'];path=out/'final'/f'seed-{seed}'
        fit_trial(candidate,path,benchmark.train,None,duration,confirm['patience'],'final_evaluation',seed,True)
        training.score_final(benchmark,'bindra',inputs,path,candidate['config'],device,64,
            protein_last_initial=protein,architecture=candidate['architecture'])
    write_json(out/'complete.json',{'completed_at':timestamp(),'seeds':benchmark_seeds(root),
        'selection_sha256':sha256(destination),'candidate_plan_sha256':sha256(out/'candidates.json'),
        'test_used_for_selection':False})
    write_json(status_path,{'state':'complete','phase':'complete','updated_at':timestamp()})
    return out
