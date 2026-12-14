"""Measured acceleration policies; no architecture, split or sampling changes."""
from __future__ import annotations
from pathlib import Path
from dataclasses import fields,is_dataclass
from concurrent.futures import ThreadPoolExecutor
import json
import functools
import torch

def tensor_bytes(value):
    if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
    if is_dataclass(value):return sum(tensor_bytes(getattr(value,f.name)) for f in fields(value))
    if isinstance(value,dict):return sum(tensor_bytes(v) for v in value.values())
    return 0

def runtime_policy(out):
    for parent in (Path(out),*Path(out).parents):
        path=parent/'acceleration_policy.json'
        if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    return {'compiled_segments':False,'fused_adam':False}

def configure_acceleration(out,device):
    policy=runtime_policy(out) if out is not None else {'compiled_segments':False,'fused_adam':False}
    if device.type=='cuda':
        torch.cuda.set_device(device)
        if policy.get('compiled_segments'):enable_segment_compilation()
    return policy

def restore_optimizer_backend(optimizer,policy,device):
    if device.type=='cuda' and policy.get('fused_adam'):
        for group in optimizer.param_groups:group.update(fused=True,foreach=False)
        for state in optimizer.state.values():
            if 'step' in state:state['step']=state['step'].to(device)

_compiled=False
_compile_status={}

def guarded_compile(function,name):
    """Compiler-only failures fall back once; numerical/data errors still propagate."""
    from torch._dynamo.exc import BackendCompilerFailed,Unsupported,FailOnRecompileLimitHit
    compiled=torch.compile(function,backend='inductor',dynamic=True,fullgraph=True)
    status={'enabled':True,'fallback_reason':None};_compile_status[name]=status
    @functools.wraps(function)
    def run(*args,**kwargs):
        if status['enabled']:
            try:return compiled(*args,**kwargs)
            except (BackendCompilerFailed,Unsupported,FailOnRecompileLimitHit) as exc:
                status.update(enabled=False,fallback_reason=f'{type(exc).__name__}: {exc}')
                print(f'Acceleration fallback for {name}: {status["fallback_reason"]}',flush=True)
        return function(*args,**kwargs)
    return run

def compilation_status():return {k:dict(v) for k,v in _compile_status.items()}

def enable_segment_compilation():
    """Compile deterministic graph reductions; stochastic layers keep eager RNG."""
    global _compiled
    if _compiled:return True
    from bindra.encoders import ligand,kpgt_light
    # Shared MLPs need training and inference specializations for several widths.
    import torch._dynamo.config as dynamo_config
    dynamo_config.recompile_limit=max(dynamo_config.recompile_limit,32)
    kpgt_light.segment_softmax=guarded_compile(ligand.segment_softmax,'segment_softmax')
    kpgt_light.segment_sum=guarded_compile(ligand.segment_sum,'segment_sum')
    # MLP has no stochastic layers; eager dropout calls keep their RNG stream.
    kpgt_light.MLP.forward=guarded_compile(kpgt_light.MLP.forward,'MLP.forward')
    _compiled=True
    return True

class LossAccumulator:
    """Batch losses transfer at telemetry intervals; retain Python summation order."""
    def __init__(self,device):self.values=[];self.counts=[];self._total=0.;self.device=device
    def add(self,loss,count):self.values.append(loss.detach());self.counts.append(count)
    def total(self):
        if self.values:
            values=torch.stack(self.values).float().cpu().tolist()
            for value,count in zip(values,self.counts):self._total+=float(value)*count
            self.values.clear();self.counts.clear()
        return self._total

def prefetched_batches(inputs,chunks):
    """One CPU batch ahead; no random draws or learned representations cached."""
    from bindra.manuscript.benchmark_training import EntityInputs
    if not isinstance(inputs,EntityInputs) or not inputs.model_name.startswith('bindra'):
        for chunk in chunks:yield chunk,None
        return
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='bindra-collation') as executor:
        iterator=iter(chunks);chunk=next(iterator,None)
        future=executor.submit(inputs.prepare,chunk) if chunk is not None else None
        while future is not None:
            prepared=future.result();next_chunk=next(iterator,None)
            future=executor.submit(inputs.prepare,next_chunk) if next_chunk is not None else None
            yield chunk,prepared
            chunk=next_chunk
