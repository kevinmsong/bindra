"""Validation-selected cached-feature training; no test labels enter fit()."""
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib,json,math,random,time
import numpy as np
import pandas as pd
import torch
from bindra.manuscript.artifacts import write_json,sha256,timestamp
from bindra.encoders.protein_last import atomic_torch_save

SEEDS=(20261001,20261002,20261003)
TUNING=tuple({'learning_rate':lr,'dropout':p} for lr in (1e-4,3e-4,1e-3) for p in (.1,.2))
KIND='bindra-followup-regressor-v1'


@dataclass(frozen=True)
class FitConfig:
    seed:int=SEEDS[0]
    learning_rate:float=3e-4
    weight_decay:float=.01
    effective_batch:int=128
    physical_batch:int=32
    max_epochs:int=200
    patience:int=15
    fixed_epochs:int|None=None
    ranking_weight:float=0.
    ranking_grouped:bool=False
    ranking_margin:float=.5
    compile_segments:bool=True


def fingerprint(frame):
    values=frame[['pair_id','smiles','sequence','label']].sort_values('pair_id').to_csv(index=False,float_format='%.17g')
    return hashlib.sha256(values.encode()).hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state(device='cpu'):
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
        'cuda':torch.cuda.get_rng_state_all() if torch.device(device).type=='cuda' else []}


def restore_rng(value):
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch'])
    if value['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all(value['cuda'])


def chunks(frame,batch_size,seed=None,*,grouped=False):
    """Deterministic length buckets, or within-target ranking minibatches."""
    rng=np.random.default_rng(seed)
    if grouped:
        groups=[]
        for _,part in frame.groupby('sequence',sort=True):
            ids=part.index.to_numpy().copy()
            if seed is not None:rng.shuffle(ids)
            groups.extend(ids[start:start+batch_size] for start in range(0,len(ids),batch_size))
        if seed is not None:rng.shuffle(groups)
        return groups
    order=frame.index.to_numpy().copy()
    if seed is not None:rng.shuffle(order)
    output=[]
    for start in range(0,len(order),batch_size*32):
        block=order[start:start+batch_size*32]
        block=sorted(block,key=lambda index:(len(frame.at[index,'sequence']),len(frame.at[index,'smiles'])))
        output.extend(np.array(block[offset:offset+batch_size]) for offset in range(0,len(block),batch_size))
    if seed is not None:rng.shuffle(output)
    return output


def predict(model,store,frame,*,device='cpu',batch_size=32):
    device=torch.device(device);model.eval();records=[]
    with torch.inference_mode():
        for ids in chunks(frame,batch_size):
            part=frame.loc[ids]
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                values=model(store.batch(part,device),validate_inputs=False).values.float()
            records.extend(zip(part.pair_id.astype(str),values.cpu().tolist()))
    lookup=dict(records)
    if len(lookup)!=len(frame):raise ValueError('prediction pair ordering/uniqueness mismatch')
    return np.array([lookup[str(key)] for key in frame.pair_id],float)


def profile(model,store,frame,device,maximum=32):
    """Largest inputs; no optimizer updates and RNG restored after profiling."""
    device=torch.device(device)
    if device.type!='cuda':return {'physical_batch':min(maximum,8),'device':str(device),'peak_memory_bytes':None}
    selected=frame.assign(_complexity=frame.sequence.str.len()*frame.smiles.str.len()).sort_values('_complexity',ascending=False)
    memory_limit=int(torch.cuda.get_device_properties(device).total_memory*.90)
    for size in sorted(set([maximum,16,8,4,2,1]),reverse=True):
        if size>maximum:continue
        try:
            with torch.random.fork_rng(devices=[device.index or 0]):
                torch.cuda.reset_peak_memory_stats(device);model.train();model.zero_grad(set_to_none=True)
                batch=store.batch(selected.head(size),device)
                with torch.autocast('cuda',dtype=torch.bfloat16):values=model(batch).values
                values.float().square().mean().backward();torch.cuda.synchronize(device)
                peak=torch.cuda.max_memory_allocated(device)
            if peak>memory_limit:raise torch.OutOfMemoryError('profile exceeded 90% GPU budget')
            model.zero_grad(set_to_none=True)
            return {'physical_batch':size,'device':str(device),'peak_memory_bytes':peak,'memory_limit_bytes':memory_limit}
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    raise RuntimeError('full input does not fit even at batch1; do not truncate or silently exclude it')


def _compile(model,example,out,device):
    """Compile only deterministic score MLP; verify forward/backward before use."""
    result={'backend':'inductor/Triton','enabled':False,'reason':'CPU or disabled'}
    if device.type!='cuda':return result
    # The ablation module exposes its actual score sequential; never compile dropout.
    head=getattr(model,'score',None)
    if not isinstance(head,torch.nn.Sequential):return {**result,'reason':'score interface not eligible'}
    eligible=[(index,module) for index,module in enumerate(head) if isinstance(module,torch.nn.Linear)]
    if not eligible:return {**result,'reason':'no deterministic score linear'}
    originals={};checks=[]
    try:
        for index,module in eligible:
            original=module.forward;compiled=torch.compile(original,backend='inductor',fullgraph=True,dynamic=True)
            x=torch.randn(4,module.in_features,device=device,requires_grad=True)
            eager=original(x);grad=torch.autograd.grad(eager.sum(),x)[0]
            actual=compiled(x);new_grad=torch.autograd.grad(actual.sum(),x)[0]
            torch.testing.assert_close(actual,eager,atol=1e-4,rtol=1e-4)
            torch.testing.assert_close(new_grad,grad,atol=1e-4,rtol=1e-4)
            originals[index]=original;module.forward=compiled;checks.append(index)
        result={'backend':'inductor/Triton','enabled':True,'validated_score_layers':checks,'prediction_atol':1e-4,'gradient_atol':1e-4}
    except Exception as error:
        for index,original in originals.items():head[index].forward=original
        result={'backend':'inductor/Triton','enabled':False,'reason':f'{type(error).__name__}: {error}'}
    write_json(Path(out)/'acceleration.json',result);return result


def fit(model_config,store,train,validation,out,*,config=FitConfig(),device='cpu'):
    from bindra.manuscript.followup_models import FollowupModel
    out=Path(out);out.mkdir(parents=True,exist_ok=True);device=torch.device(device)
    train=train.sort_values('pair_id',kind='stable').reset_index(drop=True)
    if validation is not None:validation=validation.sort_values('pair_id',kind='stable').reset_index(drop=True)
    if not len(train) or (validation is not None and not len(validation)):raise ValueError('empty training/validation partition')
    if train.pair_id.duplicated().any():raise ValueError('duplicate training pair IDs')
    if validation is not None and set(train.pair_id)&set(validation.pair_id):raise ValueError('training/validation pair overlap')
    if config.fixed_epochs is not None and validation is not None:raise ValueError('fixed-duration refit cannot select using validation labels')
    if config.fixed_epochs is None and validation is None:raise ValueError('validation required for model selection')
    seed_all(config.seed);model=FollowupModel(model_config).to(device)
    identity={'kind':KIND,'model_config':asdict(model_config),'fit_config':asdict(config),
        'training_sha256':fingerprint(train),'validation_sha256':fingerprint(validation) if validation is not None else None,
        'feature_contract':store.manifest,'scale':model_config.label_scale,
        'implementation_sha256':{str(path):sha256(path) for path in (Path(__file__),
            Path('bindra/manuscript/followup_models.py'),Path('bindra/fusion/adapters.py'),Path('bindra/fusion/cross_attention.py'))}}
    identity=json.loads(json.dumps(identity))
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('resume manifest/config/data mismatch')
    if not manifest.exists():write_json(manifest,identity)
    complete=out/'complete.json'
    if complete.exists():
        checkpoint=out/'best.pt'
        if sha256(checkpoint)!=json.loads(complete.read_text())['checkpoint_sha256']:raise ValueError('completed fit checkpoint changed')
        return checkpoint
    memory=profile(model,store,train,device,config.physical_batch);write_json(out/'memory_profile.json',memory)
    physical=memory['physical_batch']
    acceleration=_compile(model,None,out,device) if config.compile_segments else {'enabled':False,'reason':'disabled'}
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=config.learning_rate,weight_decay=config.weight_decay,fused=device.type=='cuda')
    mean=float(train.label.mean());sd=max(float(train.label.std(ddof=0)),1e-6)
    # Keep the model's declared pKd/KIBA_score output in raw benchmark units.
    # Training-only centering initializes the intercept; scaling applies to loss.
    with torch.no_grad():model.score[-1].bias.fill_(mean)
    start=0;best=float('inf');best_epoch=0;patience=0;history=[];last=out/'last.pt'
    if last.exists():
        saved=torch.load(last,map_location=device,weights_only=False)
        if saved['identity']!=identity:raise ValueError('checkpoint identity mismatch')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['epoch'];best=saved['best'];best_epoch=saved['best_epoch'];patience=saved['patience'];history=saved['history']
        restore_rng(saved['rng'])
    duration=config.fixed_epochs or config.max_epochs
    for epoch in range(start,duration):
        if config.fixed_epochs is None and patience>=config.patience:break
        model.train();order=chunks(train,physical,config.seed+epoch,grouped=config.ranking_grouped)
        optimizer.zero_grad(set_to_none=True);accumulated=0;total=0.;count=0;t0=time.perf_counter();loss_buffer=[]
        for batch_index,ids in enumerate(order,1):
            part=train.loc[ids];target=torch.tensor(part.label.to_numpy(),device=device,dtype=torch.float32)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                prediction=model(store.batch(part,device),validate_inputs=False).values.float()
                loss=(((prediction-target)/sd)**2).mean()
                if config.ranking_weight:
                    if not config.ranking_grouped:raise ValueError('ranking study requires a matched grouped lambda0 control')
                    same=torch.tensor(part.sequence.to_numpy()[:,None]==part.sequence.to_numpy()[None,:],device=device)
                    difference=target[:,None]-target[None,:]
                    eligible=same&(difference.abs()>config.ranking_margin)&torch.triu(torch.ones_like(same),diagonal=1)
                    if 'at_detection_limit' in part:
                        good=torch.tensor(~part.at_detection_limit.to_numpy(bool),device=device);eligible&=good[:,None]&good[None,:]
                    if eligible.any():loss=loss+config.ranking_weight/(sd*sd)*torch.nn.functional.softplus(-difference.sign()[eligible]*(prediction[:,None]-prediction[None,:])[eligible]).mean()
            (loss*len(part)/config.effective_batch).backward();accumulated+=len(part)
            if accumulated>=config.effective_batch or batch_index==len(order):
                for parameter in parameters:
                    if parameter.grad is not None:parameter.grad.mul_(config.effective_batch/accumulated)
                torch.nn.utils.clip_grad_norm_(parameters,5.);optimizer.step();optimizer.zero_grad(set_to_none=True);accumulated=0
            # Transfer telemetry once per twenty minibatches, avoiding a CUDA
            # synchronization on every optimization step.
            loss_buffer.append(loss.detach()*len(part));count+=len(part)
            if batch_index%20==0 or batch_index==len(order):
                total+=float(torch.stack(loss_buffer).sum());loss_buffer=[]
                elapsed=max(time.perf_counter()-t0,1e-9)
                write_json(out/'progress.json',{'state':'training','epoch':epoch+1,'epochs':duration,'batch':batch_index,
                    'batches':len(order),'patience':patience,'patience_limit':config.patience,'best_validation_mse':best if validation is not None and math.isfinite(best) else None,
                    'physical_batch':physical,'effective_batch_target':config.effective_batch,'pairs_processed':count,
                    'pairs_per_second':count/elapsed,'training_normalized_loss':total/count,'at':timestamp()})
        if validation is not None:
            prediction=predict(model,store,validation,device=device,batch_size=physical)
            mse=float(np.mean((prediction-validation.label.to_numpy())**2))
        else:mse=None
        improved=validation is None or mse<best
        if improved:best=mse if mse is not None else total/count;best_epoch=epoch+1;patience=0
        else:patience+=1
        elapsed=time.perf_counter()-t0
        history.append({'epoch':epoch+1,'training_normalized_loss':total/count,'validation_mse':mse,'seconds':elapsed,'pairs_per_second':count/elapsed})
        payload={'kind':KIND,'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'epoch':epoch+1,'best':best,'best_epoch':best_epoch,'patience':patience,'history':history,'rng':rng_state(device),
            'normalization':{'mean':mean,'sd':sd,'fit_partition':'train','output_scale':'raw','application':'bias initialization and residual-loss scaling only'},'acceleration':acceleration}
        atomic_torch_save(payload,last)
        if improved:atomic_torch_save(payload,out/'best.pt')
        write_json(out/'history.json',{'history':history})
    write_json(complete,{'checkpoint_sha256':sha256(out/'best.pt'),'best_epoch':best_epoch,'best_validation_mse':best if validation is not None else None,
        'epochs_completed':len(history),'training_seconds':sum(row['seconds'] for row in history),
        'trainable_parameters':sum(parameter.numel() for parameter in parameters),'memory_profile':memory,'acceleration':acceleration,
        'selection':'validation MSE' if validation is not None else 'fixed validation-derived duration; no selection labels','seed':config.seed,'at':timestamp()})
    write_json(out/'progress.json',{'state':'complete','epochs_completed':len(history),'best_epoch':best_epoch,
        'best_validation_mse':best if validation is not None else None,'at':timestamp()})
    return out/'best.pt'


def load_predictor(checkpoint,device='cpu'):
    from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved['kind']!=KIND:raise ValueError('not a research regressor checkpoint')
    model=FollowupModel(FollowupModelConfig(**saved['identity']['model_config'])).to(device)
    model.load_state_dict(saved['model'],strict=True);model.eval()
    return model,saved
