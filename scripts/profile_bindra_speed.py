"""Disposable GPU speed/equivalence experiments; never write affinity checkpoints."""
from __future__ import annotations
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from bindra.manuscript.artifacts import write_json,timestamp
from bindra.manuscript.protocol import load_benchmark
from bindra.manuscript.benchmark_training import EntityInputs,build_model
from bindra.runtime.device import select_device,DeviceRequirement

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='baseline')
    parser.add_argument('--compile',action='store_true');parser.add_argument('--fused',action='store_true')
    parser.add_argument('--steps',type=int,default=25);parser.add_argument('--trace',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    root=Path('runs/manuscript/20261012');out=root/'speed_diagnostics'/args.tag;out.mkdir(parents=True,exist_ok=True)
    device=select_device(DeviceRequirement(min_memory_gib=12));benchmark=load_benchmark('davis')
    torch.cuda.set_device(device)
    inputs=EntityInputs(benchmark,'bindra');inputs.cache_on_device(device)
    train,val=benchmark.inner(1);chunks=inputs.batches(train,64,seed=20261061)
    model=build_model('bindra',.3).to(device)
    checkpoint=torch.load(root/'davis/matched/bindra/tuning-1/fold-1/last.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model']);original=copy.deepcopy(model.state_dict())
    batch=inputs.batch(chunks[0],device)
    model.eval();model.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):ref=model(batch)
    ref.float().square().mean().backward()
    gradients={k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None};ref=ref.detach().float()
    reference_norm=float(torch.sqrt(sum(g.float().square().sum() for g in gradients.values())))
    start=time.perf_counter();compiled=None
    if args.compile:
        from bindra.manuscript.speed import enable_segment_compilation
        compiled=enable_segment_compilation()
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):candidate=model(batch)
    candidate.float().square().mean().backward();torch.cuda.synchronize(device)
    differences=[float((p.grad-gradients[k]).abs().max()) for k,p in model.named_parameters() if k in gradients]
    relative_l2=[float(torch.linalg.vector_norm((p.grad-gradients[k]).float())/torch.linalg.vector_norm(gradients[k].float()).clamp_min(1e-8)) for k,p in model.named_parameters() if k in gradients]
    output_diff=float((candidate.detach().float()-ref).abs().max());grad_diff=max(differences);grad_relative=max(relative_l2)
    global_gradient_relative=float(torch.sqrt(sum((p.grad-gradients[k]).float().square().sum()
        for k,p in model.named_parameters() if k in gradients)))/max(reference_norm,1e-8)
    compile_warmup=time.perf_counter()-start
    model.load_state_dict(original);model.train();optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0001,fused=args.fused)
    def step(chunk):
        batch=inputs.batch(chunk,device);targets=torch.tensor(benchmark.frame.iloc[chunk].label.to_numpy(),dtype=torch.float32,device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(batch).float();loss=(prediction-targets).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
    for i in range(4):step(chunks[i])
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    times=[]
    for repeat in range(3):
        before=time.perf_counter()
        for i in range(args.steps):step(chunks[i])
        torch.cuda.synchronize(device);times.append((time.perf_counter()-before)/args.steps)
    if args.trace:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
            for chunk in chunks[:3]:step(chunk)
        prof.export_chrome_trace(str(out/'trace.json'))
        (out/'operators.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=25),encoding='utf-8')
    result={'timestamp':timestamp(),'tag':args.tag,'compiled_segments':bool(compiled),'fused_adam':args.fused,
        'seconds_per_step_repeats':times,'median_seconds_per_step':float(np.median(times)),
        'peak_allocated_GiB':torch.cuda.max_memory_allocated(device)/1024**3,
        'compile_warmup_seconds':compile_warmup,'max_prediction_absolute_difference':output_diff,
        'max_gradient_absolute_difference':grad_diff,'max_gradient_relative_l2_difference':grad_relative,
        'global_gradient_relative_l2_difference':global_gradient_relative,
        'scope':'first training batches; excludes validation/checkpointing; disposable model and optimizer',
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name(device)}
    write_json(out/'result.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
