"""GPU numerical and RNG gates on disposable training-only inputs."""
from __future__ import annotations
import copy,json
from pathlib import Path
import numpy as np
import torch
from bindra.manuscript.artifacts import write_json,timestamp
from bindra.manuscript.protocol import load_benchmark
from bindra.manuscript.benchmark_training import EntityInputs,build_model
from bindra.manuscript.speed import enable_segment_compilation
from bindra.runtime.device import select_device,DeviceRequirement

def main():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    device=select_device(DeviceRequirement(min_memory_gib=12));torch.cuda.set_device(device)
    root=Path('runs/manuscript/20261012');b=load_benchmark('davis');inputs=EntityInputs(b,'bindra');inputs.cache_on_device(device)
    ck=torch.load(root/'davis/matched/bindra/tuning-1/fold-1/last.pt',map_location=device,weights_only=False)
    model=build_model('bindra',.3).to(device);model.load_state_dict(ck['model']);model.eval()
    ids=b.inner(1)[0][:8];batch=inputs.batch(ids,device)
    def forward_grad():
        model.zero_grad(set_to_none=True);out=model(batch);out.square().mean().backward()
        return out.detach().clone(),{k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
    ref,grad=forward_grad();enable_segment_compilation();candidate,new_grad=forward_grad()
    output_diff=float((ref-candidate).abs().max())
    norm=torch.sqrt(sum(g.square().sum() for g in grad.values()))
    grad_relative=float(torch.sqrt(sum((grad[k]-new_grad[k]).square().sum() for k in grad))/norm.clamp_min(1e-8))
    torch_cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state(device).clone()
    forward_grad()
    unchanged_rng=torch.equal(torch_cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state(device))
    # Compare actual checkpoint Adam moments and the same gradients for one update.
    eager=copy.deepcopy(model);fused=copy.deepcopy(model)
    opt_a=torch.optim.Adam([p for p in eager.parameters() if p.requires_grad],lr=.0001,fused=False)
    opt_b=torch.optim.Adam([p for p in fused.parameters() if p.requires_grad],lr=.0001,fused=True)
    opt_a.load_state_dict(copy.deepcopy(ck['optimizer']));opt_b.load_state_dict(copy.deepcopy(ck['optimizer']))
    for group in opt_a.param_groups:group.update(fused=False,foreach=False)
    for group in opt_b.param_groups:group.update(fused=True,foreach=False)
    for state in opt_b.state.values():
        if 'step' in state:state['step']=state['step'].to(device)
    for name,p in eager.named_parameters():
        if name in grad:p.grad=grad[name].clone()
    for name,p in fused.named_parameters():
        if name in grad:p.grad=grad[name].clone()
    opt_a.step();opt_b.step()
    update_diff=max(float((a-b).detach().abs().max()) for a,b in zip(eager.parameters(),fused.parameters()))
    # AdamW used by companion/pretraining has a separate decoupled decay path.
    a=torch.nn.Parameter(torch.linspace(-1,1,128,device=device));z=torch.nn.Parameter(a.detach().clone())
    adamw_a=torch.optim.AdamW([a],lr=.0003,weight_decay=.01,fused=False,foreach=False)
    adamw_b=torch.optim.AdamW([z],lr=.0003,weight_decay=.01,fused=True)
    for _ in range(4):
        a.grad=torch.cos(a.detach());z.grad=a.grad.clone();adamw_a.step();adamw_b.step()
    adamw_diff=float((a-z).detach().abs().max())
    result={'timestamp':timestamp(),'fp32_prediction_max_absolute_difference':output_diff,
        'fp32_gradient_global_relative_l2_difference':grad_relative,'deterministic_compiled_operations_preserve_rng':unchanged_rng,
        'fused_adam_loaded_checkpoint_max_parameter_difference':update_diff,
        'fused_adamw_max_parameter_difference':adamw_diff,
        'criteria':{'prediction_atol':1e-4,'gradient_global_relative_l2':1e-3,'adam_parameter_atol':2e-6,'rng_unchanged':True},
        'passed':output_diff<=1e-4 and grad_relative<=1e-3 and update_diff<=2e-6 and adamw_diff<=2e-6 and unchanged_rng,
        'scope':'Eight official-training-pool pairs; fp32 numerical gate, disposable models; no test data'}
    write_json(root/'speed_diagnostics'/'gpu_equivalence.json',result);print(json.dumps(result),flush=True)
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
