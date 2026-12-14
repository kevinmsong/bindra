"""Guard test exclusion, frozen searches, five seeds and staged optimization."""
import copy
import json
import numpy as np
import pytest
import torch
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.protocol import benchmark_datasets,benchmark_seeds,baseline_benchmark_seeds,confirmation_fold_ids,benchmark_stages
from bindra.manuscript import benchmark_training as training
from bindra.manuscript import davis_optimization as opt


def selected():
    return {'config':{'learning_rate':1e-4,'dropout':.1},'fold_mse':[.3]*5,'durations':[2]*5,'mean_validation_mse':.3}


def test_davis_scope_excludes_kiba_before_loading_any_dataset(tmp_path,monkeypatch):
    monkeypatch.setattr(training,'load_benchmark',lambda *a:pytest.fail('excluded data was loaded'))
    assert benchmark_datasets(tmp_path)==('davis',)
    assert len(benchmark_seeds(tmp_path))==5
    assert benchmark_stages(tmp_path)==('davis_bindra',)
    with pytest.raises(ValueError,match='excluded'):training.run_model('kiba','bindra',out=tmp_path)
    write_json(tmp_path/'execution_amendments.json',{'benchmark_seeds':[1,2,3,4,4]})
    with pytest.raises(ValueError,match='five distinct'):benchmark_seeds(tmp_path)


def test_search_is_reproducible_and_cannot_change_after_freezing(tmp_path):
    write_json(tmp_path/'davis_optimization_plan.json',opt.DEFAULT_PLAN)
    before=torch.get_rng_state().clone();a=opt.freeze_candidates(tmp_path,selected())
    assert len(a['candidates'])==36 and torch.equal(before,torch.get_rng_state())
    assert opt.freeze_candidates(tmp_path,selected())==a
    write_json(tmp_path/'davis/matched/bindra/seed-20261001/metrics.json',{'mse':999})
    assert opt.freeze_candidates(tmp_path,selected())==a
    changed=selected();changed['config']['learning_rate']=.001
    with pytest.raises(ValueError,match='frozen'):opt.freeze_candidates(tmp_path,changed)
    altered=copy.deepcopy(opt.DEFAULT_PLAN);altered['space']['dropout']=[.4]
    write_json(tmp_path/'davis_optimization_plan.json',altered)
    with pytest.raises(ValueError,match='frozen'):opt.freeze_candidates(tmp_path,selected())


def test_search_cannot_be_added_after_test_release(tmp_path):
    write_json(tmp_path/'davis_optimization_plan.json',opt.DEFAULT_PLAN)
    write_json(tmp_path/'davis/matched/bindra/seed-20261001/metrics.json',{'mse':.1})
    with pytest.raises(ValueError,match='before baseline'):opt.freeze_candidates(tmp_path,selected())


def test_promotion_and_champion_use_validation_only():
    records=[{'candidate':{'id':str(i)},'state':'complete','validation_mse':x,'test_mse':-x}
             for i,x in enumerate([.4,.1,.3])]
    assert [r['candidate']['id'] for r in opt.rank_candidates(records,2)]==['1','2']
    confirmed=[{'candidate':{'id':str(i)},'fold_mse':[x]*5,'durations':[2]*5,'test_mse':-x}
               for i,x in enumerate([.4,.1,.3])]
    assert opt.select_champion(confirmed)['candidate']['id']=='1'
    confirmed[0]['test_used_for_selection']=True
    with pytest.raises(ValueError,match='test-driven'):opt.select_champion(confirmed)


def test_cosine_warmup_resume_preserves_optimizer_and_predictions(tmp_path,monkeypatch):
    from test_manuscript_training import fixture
    monkeypatch.setattr(training,'build_model',lambda *a:torch.nn.Sequential(torch.nn.Linear(1,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1)))
    b,x=fixture();kwargs={'config':{'learning_rate':.01,'dropout':.2,'optimizer':'adamw','weight_decay':1e-3,
        'lr_schedule':'cosine_warmup','schedule_epochs':4,'warmup_epochs':1},'seed':19,'device':torch.device('cpu'),'batch_size':3}
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'full',max_epochs=3,**kwargs)
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'resume',max_epochs=1,**kwargs)
    (tmp_path/'resume/complete.json').unlink()
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path/'resume',max_epochs=3,**kwargs)
    a=torch.load(tmp_path/'full/last.pt',weights_only=False);z=torch.load(tmp_path/'resume/last.pt',weights_only=False)
    assert all(torch.equal(a['model'][k],z['model'][k]) for k in a['model'])
    assert a['optimizer']['param_groups'][0]['lr']==z['optimizer']['param_groups'][0]['lr']


@pytest.mark.parametrize('fold_count',[3,5])
@pytest.mark.parametrize('confirmation_count',[5,8])
@pytest.mark.parametrize('screen_count',[20,36])
@pytest.mark.parametrize('baseline_count',[1,5])
def test_staged_workflow_never_trains_on_test_and_finishes_five_seeds(tmp_path,monkeypatch,baseline_count,screen_count,confirmation_count,fold_count,final_seed_count=5):
    from test_manuscript_training import fixture
    from bindra.encoders import protein_last
    from bindra.manuscript import memory_profile
    from bindra.runtime import device as devices
    b,x=fixture();b.frame.loc[b.test,'label']=[-99999,99999]
    policy={'baseline_benchmark_seeds':list(benchmark_seeds(tmp_path))[:baseline_count]}
    if final_seed_count==3:policy['benchmark_seeds']=list(benchmark_seeds(tmp_path))[:3]
    if screen_count==20:policy['optimization']={'screening_stop_after_candidate':'candidate-019'}
    policy.setdefault('optimization',{})['confirmation_candidate_count']=confirmation_count
    if confirmation_count==1:policy['optimization']['selected_candidate_id']='candidate-000'
    policy['optimization']['confirmation_folds']=list(range(fold_count))
    write_json(tmp_path/'execution_amendments.json',policy)
    write_json(tmp_path/'davis_optimization_plan.json',opt.DEFAULT_PLAN)
    control=selected()
    if fold_count==3:
        control['fold_mse']=[.3,.3,.3,.001,.001]
        control['durations']=[2,4,6,99,99]
    if confirmation_count==1:control['fold_mse']=[.1]*5
    write_json(tmp_path/'davis/matched/bindra/selection.json',{'selected':control})
    opt.freeze_candidates(tmp_path,selected())
    frozen_bytes=(tmp_path/'davis/optimization/candidates.json').read_bytes()
    for seed in baseline_benchmark_seeds(tmp_path):
        write_json(tmp_path/f'davis/matched/bindra/seed-{seed}/metrics.json',{'mse':float(seed)})
    monkeypatch.setattr(opt,'load_benchmark',lambda dataset:b)
    monkeypatch.setattr(devices,'select_device',lambda *a:torch.device('cpu'))
    monkeypatch.setattr(torch.cuda,'set_device',lambda *a:None)
    monkeypatch.setattr(training,'EntityInputs',lambda *a:x)
    monkeypatch.setattr(protein_last,'UpstreamWindowCache',lambda *a:None)
    monkeypatch.setattr(memory_profile,'profile_training_batch',lambda *a,**k:{'passed':True})
    fits=[];scored=[]
    def fake_fit(benchmark,name,inputs,train,val,**kwargs):
        assert not set(train)&set(b.test)
        assert val is None or not set(val)&set(b.test)
        fits.append((list(train),None if val is None else list(val),kwargs))
        return [{'epoch':1,'validation_mse':.2 if val is not None else None}]
    def fake_score(benchmark,name,inputs,path,config,device,batch,**kwargs):
        scored.append(path.name);write_json(path/'metrics.json',{'mse':.2})
    monkeypatch.setattr(training,'fit',fake_fit);monkeypatch.setattr(training,'score_final',fake_score)
    out=opt.run(tmp_path)
    assert len(fits)==screen_count+confirmation_count*fold_count+final_seed_count
    assert len(scored)==final_seed_count and len(set(scored))==final_seed_count
    assert len([r for r in fits if r[1] is None])==final_seed_count
    assert (tmp_path/'davis/optimization/candidates.json').read_bytes()==frozen_bytes
    scope=json.loads((out/'screening_scope.json').read_text())
    assert len(scope['eligible_candidate_ids'])==screen_count
    assert len(scope['skipped_candidate_ids'])==36-screen_count
    assert all(int(r[2]['out'].parts[-2].split('-')[-1])<screen_count for r in fits if 'screening' in r[2]['out'].parts)
    confirmation_scope=json.loads((out/'confirmation_scope.json').read_text())
    assert len(confirmation_scope['candidate_ids'])==confirmation_count
    assert len(confirmation_scope['skipped_candidate_ids'])==8-confirmation_count
    confirmation_ids={r[2]['out'].parts[-2] for r in fits if 'confirmation' in r[2]['out'].parts}
    assert confirmation_ids==set(confirmation_scope['candidate_ids'])
    assert confirmation_scope['fold_ids']==list(range(fold_count))
    final_selection=json.loads((out/'selection.json').read_text())
    assert all(len(c['fold_mse'])==fold_count and c['fold_ids']==list(range(fold_count)) for c in final_selection['all_confirmed'])
    if fold_count==3:
        original=final_selection['all_confirmed'][0]
        assert original['fold_mse']==([.1] if confirmation_count==1 else [.3])*3 and original['durations']==[2,4,6]
        assert final_selection['selected']['candidate']['id']!='initial-grid-winner'
        assert all(int(r[2]['out'].name.split('-')[-1])<3 for r in fits if 'confirmation' in r[2]['out'].parts)
    assert not json.loads((out/'selection.json').read_text())['test_used_for_selection']
    if confirmation_count==1:
        assert final_selection['selected_by']=='explicit user choice'
        assert final_selection['selected']['candidate']['id']=='candidate-000'
        assert final_selection['final_epochs']==2
    # A resume does not change the frozen promotion or selection.
    opt.run(tmp_path)
    assert json.loads((out/'complete.json').read_text())['seeds']==list(benchmark_seeds(tmp_path))
    if confirmation_count==5:
        policy['optimization']['confirmation_candidate_count']=4
        write_json(tmp_path/'execution_amendments.json',policy)
        with pytest.raises(ValueError,match='after optimized selection'):opt.run(tmp_path)
        policy['optimization']['confirmation_candidate_count']=5
        write_json(tmp_path/'execution_amendments.json',policy)
    if screen_count==20:
        policy['optimization']['screening_stop_after_candidate']='candidate-018'
        write_json(tmp_path/'execution_amendments.json',policy)
        with pytest.raises(ValueError,match='after promotion'):opt.run(tmp_path)


def test_broad_driver_never_schedules_kiba_or_deferred_experiments(tmp_path,monkeypatch):
    from bindra.manuscript import broad,pipeline
    from scripts import training_progress
    write_json(tmp_path/'execution_amendments.json',{'datasets':['davis'],'optimization':{'enabled':True}})
    write_json(tmp_path/'status.json',{'steps':{k:{'state':'complete'} for k in
        ['broad_corpus','protein_upstream_cache','broad_ligand_pretraining']}})
    calls=[]
    monkeypatch.setattr(pipeline,'_command',lambda root,name,args:calls.append((name,args)))
    monkeypatch.setattr(pipeline,'source_snapshot',lambda:{})
    monkeypatch.setattr(pipeline,'archive_source',lambda root:{})
    monkeypatch.setattr(training_progress,'ensure_monitor',lambda root:None)
    broad.run(tmp_path)
    assert [c[0] for c in calls]==['davis_bindra','davis_optimization','davis_report']
    assert not (tmp_path/'worker.lock').exists()


@pytest.mark.parametrize('architecture',['deeper192','wider256','deeper256','pool4_192','ffn4_192'])
def test_new_architectures_preserve_pretrained_ligand_shape_and_dta_gradients(architecture):
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.encoders.ligand_kpgt import KPGTConfig
    torch.set_num_threads(2)
    original=training.BenchmarkBindra(architecture='wider192')
    model=training.BenchmarkBindra(architecture=architecture,dropout=0.)
    model.backbone.ligand_encoder.module.load_state_dict(original.backbone.ligand_encoder.module.state_dict(),strict=True)
    builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
    graph=builder.collate([builder.featurize('CCO')])
    y=model((torch.randn(1,5,1152),torch.ones(1,5,dtype=torch.bool),graph))
    assert y.shape==(1,) and torch.isfinite(y).all()
    (y-6).square().mean().backward()
    assert any(p.grad is not None and bool((p.grad!=0).any()) for p in model.score.parameters())
    assert all(p.grad is None for p in model.backbone.heads.parameters())


@pytest.mark.parametrize('baseline_count',[1,5])
@pytest.mark.parametrize('configuration_ids',[[1,2,3,4,5,6],[1,2,3,4,6],[1,2,3,4]])
def test_initial_search_is_frozen_before_first_of_five_test_evaluations(tmp_path,monkeypatch,configuration_ids,baseline_count):
    from test_manuscript_training import fixture
    b,x=fixture();initial=tmp_path/'ligand.pt';initial.write_bytes(b'fixed initialization')
    write_json(tmp_path/'benchmark_architecture.json',{'profile':'wider192'})
    write_json(tmp_path/'execution_amendments.json',{'optimization':{'enabled':True},'initial_configuration_ids':configuration_ids,
        'baseline_benchmark_seeds':list(benchmark_seeds(tmp_path))[:baseline_count]})
    write_json(tmp_path/'davis_optimization_plan.json',opt.DEFAULT_PLAN)
    monkeypatch.setattr(training,'load_benchmark',lambda name:b)
    monkeypatch.setattr(training,'EntityInputs',lambda *args:x)
    calls=[];scores=[]
    def fake_fit(*args,**kwargs):
        calls.append(kwargs)
        return [{'epoch':0,'validation_mse':kwargs['config']['dropout']+kwargs['config']['learning_rate']}]
    def fake_score(*args,**kwargs):
        assert (tmp_path/'davis/optimization/candidates.json').exists()
        assert len([k for k in calls if not k.get('final')])==len(configuration_ids)*5
        scores.append(args[3])
    monkeypatch.setattr(training,'fit',fake_fit);monkeypatch.setattr(training,'score_final',fake_score)
    training.run_model('davis','bindra',out=tmp_path,device='cpu',ligand_pretraining=initial)
    assert len(scores)==baseline_count and len({p.name for p in scores})==baseline_count
    chosen=json.loads((tmp_path/'davis/matched/bindra/selection.json').read_text())
    assert [c['configuration_id'] for c in chosen['all_configurations']]==configuration_ids
    assert chosen['final_seeds']==list(baseline_benchmark_seeds(tmp_path))
    assert [k['config'] for k in calls if not k.get('final')]==[training.TUNING[i-1] for i in configuration_ids for _ in range(5)]


def test_baseline_seed_amendment_preserves_five_optimized_seeds(tmp_path):
    write_json(tmp_path/'execution_amendments.json',{'baseline_benchmark_seeds':[20261001]})
    assert baseline_benchmark_seeds(tmp_path)==(20261001,)
    assert len(benchmark_seeds(tmp_path))==5
    write_json(tmp_path/'execution_amendments.json',{'baseline_benchmark_seeds':[999]})
    with pytest.raises(ValueError,match='belong'):baseline_benchmark_seeds(tmp_path)


def test_three_confirmation_folds_are_fixed_and_cannot_be_score_selected(tmp_path):
    write_json(tmp_path/'execution_amendments.json',{'optimization':{'confirmation_folds':[0,1,2]}})
    assert confirmation_fold_ids(tmp_path)==(0,1,2)
    write_json(tmp_path/'execution_amendments.json',{'optimization':{'confirmation_folds':[0,2,4]}})
    with pytest.raises(ValueError,match='first three'):confirmation_fold_ids(tmp_path)
    records=[{'candidate':{'id':'a'},'fold_mse':[.2]*3,'durations':[2]*3,'fold_ids':[0,1,3]}]
    with pytest.raises(ValueError,match='same declared'):opt.select_champion(records,fold_ids=(0,1,2))


def test_user_choice_skips_other_confirmations_and_does_not_select_control(tmp_path,monkeypatch):
    test_staged_workflow_never_trains_on_test_and_finishes_five_seeds(tmp_path,monkeypatch,
        baseline_count=1,screen_count=20,confirmation_count=1,fold_count=3)


def test_three_seed_final_evaluation_never_starts_fourth_or_fifth_seed(tmp_path,monkeypatch):
    test_staged_workflow_never_trains_on_test_and_finishes_five_seeds(tmp_path,monkeypatch,
        baseline_count=1,screen_count=20,confirmation_count=1,fold_count=3,final_seed_count=3)
    selection=json.loads((tmp_path/'davis/optimization/selection.json').read_text())
    assert selection['final_seeds']==[20261001,20261002,20261003]
    assert not (tmp_path/'davis/optimization/final/seed-20261004').exists()


def test_user_choice_must_have_complete_eligible_results():
    records=[{'candidate':{'id':identity},'fold_mse':[score]*3,'durations':[2]*3,'fold_ids':[0,1,2]}
        for identity,score in [('initial-grid-winner',.1),('candidate-000',.2)]]
    assert opt.select_champion(records,fold_ids=(0,1,2))['candidate']['id']=='initial-grid-winner'
    assert opt.select_champion(records,fold_ids=(0,1,2),candidate_id='candidate-000')['candidate']['id']=='candidate-000'
    with pytest.raises(ValueError,match='complete eligible'):opt.select_champion(records,fold_ids=(0,1,2),candidate_id='candidate-999')


def test_frozen_test_results_cannot_be_overwritten_by_changed_weights(tmp_path,monkeypatch):
    from test_manuscript_training import fixture
    b,x=fixture();b.manifest['classification_threshold']=7.
    b.frame['pair_id']=np.arange(12);b.frame['drug_index']=0;b.frame['target_index']=0;b.frame['at_detection_limit']=False
    monkeypatch.setattr(training,'build_model',lambda *a,**k:torch.nn.Linear(1,1))
    config={'learning_rate':.01,'dropout':.1};device=torch.device('cpu')
    training.fit(b,'fixture',x,b.train,None,config=config,seed=17,out=tmp_path,device=device,max_epochs=1,final=True)
    first=training.score_final(b,'fixture',x,tmp_path,config,device,3,architecture='compact160')
    assert training.score_final(b,'fixture',x,tmp_path,config,device,3,architecture='compact160')==first
    saved=torch.load(tmp_path/'last.pt',weights_only=False);saved['model']['bias']+=1
    torch.save(saved,tmp_path/'last.pt')
    with pytest.raises(ValueError,match='overwrite frozen'):
        training.score_final(b,'fixture',x,tmp_path,config,device,3,architecture='compact160')
