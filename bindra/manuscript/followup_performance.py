"""Versioned, numerically gated performance execution around immutable fits."""
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import torch

_active = None


def pack_legacy_chunks(parts, physical, effective=128):
    """Merge adjacent microbatches without crossing legacy optimizer boundaries."""
    group, size = [], 0
    groups = []
    for i, part in enumerate(parts):
        group.append(part)
        size += len(part)
        if size >= effective or i == len(parts)-1:
            groups.append(group)
            group, size = [], 0
    result = []
    for group in groups:
        pending, size = [], 0
        for part in group:
            if size and size+len(part) > physical:
                result.append(np.concatenate(pending))
                pending, size = [], 0
            pending.append(part)
            size += len(part)
        if pending:
            result.append(np.concatenate(pending))
    return result


def policy(root):
    path = Path(root)/'performance_policy.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value.get('schema') != 'bindra-followup-performance-v1':
        raise ValueError('unknown performance execution policy')
    if value['physical_batch_max'] not in (32,64,128) or value['legacy_microbatch'] != 32:
        raise ValueError('unsupported batching policy')
    if value.get('original_study_sha256'):
        from .artifacts import sha256
        if sha256(Path(root)/'study.json') != value['original_study_sha256']:
            raise ValueError('performance policy belongs to a different frozen study')
        if sha256(value['pilot_result']) != value['pilot_result_sha256']:
            raise ValueError('performance pilot result changed')
    return value


def make_store(root, directory, frame, device):
    from .followup_features import FrozenFeatureStore
    selected = policy(root)
    if selected is None:
        return FrozenFeatureStore(directory)
    from .performance_features import ResidentFeatureStore
    from .artifacts import write_json,timestamp
    store = ResidentFeatureStore(directory, protein_limit=selected['protein_cache_limit'],
        resident_budget_bytes=selected['resident_budget_bytes'], backend=selected['feature_backend'])
    info = store.prepare_resident(frame,device) if selected['feature_backend']=='resident' else {'backend':selected['feature_backend']}
    write_json(Path(root)/'performance_cache.json', {**info,'at':timestamp(),
        'feature_contract':store.manifest,'policy':selected})
    return store


def _profile(model,store,frame,device,maximum=32):
    """Profile 128/64/32 and fallback sizes on unchanged, full training inputs."""
    device=torch.device(device)
    if device.type!='cuda':
        return {'physical_batch':min(maximum,8),'device':str(device),'peak_memory_bytes':None}
    selected=frame.assign(_complexity=frame.sequence.str.len()*frame.smiles.str.len()).sort_values('_complexity',ascending=False)
    limit=int(torch.cuda.get_device_properties(device).total_memory*.85)
    failures=[]
    for size in [n for n in (128,64,32,16,8,4,2,1) if n<=maximum]:
        batch=values=None
        try:
            with torch.random.fork_rng(devices=[device.index or 0]):
                torch.cuda.reset_peak_memory_stats(device)
                model.train();model.zero_grad(set_to_none=True)
                batch=store.batch(selected.head(size),device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    values=model(batch,validate_inputs=False).values
                values.float().square().mean().backward()
                torch.cuda.synchronize(device)
                peak=torch.cuda.max_memory_allocated(device)
                if peak>limit:
                    raise torch.OutOfMemoryError('profile exceeded 85% memory budget')
            model.zero_grad(set_to_none=True)
            return {'physical_batch':size,'device':str(device),'peak_memory_bytes':peak,
                    'memory_limit_bytes':limit,'fallbacks':failures}
        except torch.OutOfMemoryError as error:
            failures.append({'batch':size,'reason':str(error)})
            batch=values=None
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    raise RuntimeError('full inputs do not fit; no input truncation permitted')


def install(root):
    global _active
    from . import followup_training as training
    from .artifacts import write_json,sha256
    selected=policy(root)
    if selected is None or getattr(training.fit,'_bindra_performance',False):
        return
    torch.set_num_threads(selected.get('cpu_threads',4))
    original_fit,original_chunks,original_compile=training.fit,training.chunks,training._compile
    def chunks(frame,batch_size,seed=None,*,grouped=False):
        if _active and seed is not None and not grouped and batch_size>32:
            parts=original_chunks(frame,32,seed,grouped=False)
            return pack_legacy_chunks(parts,batch_size,_active['effective_batch'])
        return original_chunks(frame,batch_size,seed,grouped=grouped)
    def compile(model,example,out,device):
        result=original_compile(model,example,out,device)
        if _active and _active['extended_compile'] and device.type=='cuda':
            from .performance_segments import enable_segments
            with torch.random.fork_rng(devices=[device.index or 0]):
                records,_=enable_segments(model,device=device)
            result={**result,'extended_segments':records,'dropout_compiled':False}
            write_json(Path(out)/'acceleration.json',result)
        return result
    def fit(model_config,store,train,validation,out,*,config=None,device='cpu'):
        global _active
        config=config or training.FitConfig()
        out=Path(out)
        previous=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').exists() else None
        # Existing runs retain their physical batch and original numerical path.
        physical=previous['fit_config']['physical_batch'] if previous else selected['physical_batch_max']
        config=replace(config,physical_batch=physical)
        if (out/'complete.json').exists():
            return original_fit(model_config,store,train,validation,out,config=config,device=device)
        runtime={'schema':'bindra-followup-runtime-v1','policy_sha256':sha256(Path(root)/'performance_policy.json'),
                 'physical_batch_max':physical,'effective_batch':config.effective_batch,
                 'legacy_microbatch':32,'extended_compile':bool(selected['extended_compile'] and (previous is None or physical>32)),
                 'pair_order_and_optimizer_groups_preserved':True,
                 'numerical_disclosure':'Larger GEMMs/dropout calls may change floating-point and stochastic trajectories. Effective update groups, optimizer, labels, model architecture and selection budget are retained.',
                 'source_sha256':{name:sha256(Path(__file__).with_name(name)) for name in
                                  ('followup_performance.py','performance_features.py','performance_segments.py')}}
        path=out/'runtime_execution.json'
        if path.exists():
            recorded=json.loads(path.read_text())
            for key,value in runtime.items():
                if recorded.get(key)!=value:
                    raise ValueError('performance runtime identity changed; do not silently resume')
            runtime=recorded
        else:
            last=out/'last.pt'
            boundary=torch.load(last,map_location='cpu',weights_only=False,mmap=True)['epoch'] if last.exists() else 0
            runtime.update(start_completed_epoch=boundary,
                initial_checkpoint_sha256=sha256(last) if last.exists() else None)
        write_json(path,runtime)
        _active=runtime
        try:
            return original_fit(model_config,store,train,validation,out,config=config,device=device)
        finally:
            _active=None
    fit._bindra_performance=True
    training.fit=fit
    training.chunks=chunks
    training.profile=_profile
    training._compile=compile
