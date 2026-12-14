"""Bounded training-only acceleration pilot; never scores validation/test labels."""
import argparse
import copy
from dataclasses import fields
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from bindra.manuscript.artifacts import write_json,sha256,timestamp
from bindra.manuscript.followup_study import frames
from bindra.manuscript.followup_features import FrozenFeatureStore
from bindra.manuscript.performance_features import ResidentFeatureStore
from bindra.manuscript.performance_segments import enable_segments,restore_segments
from bindra.manuscript.followup_performance import pack_legacy_chunks,_profile
from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig
from bindra.manuscript.followup_training import chunks


def groups(parts):
    result=[];pending=[];size=0
    for part in parts:
        pending.append(part);size+=len(part)
        if size>=128:
            result.append(pending);pending=[];size=0
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='runs/manuscript/20261018/architecture-generalization')
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args()
    import psutil
    for process in psutil.process_iter(['name','cmdline']):
        command=' '.join(process.info['cmdline'] or [])
        if process.pid!=__import__('os').getpid() and ' -m bindra.manuscript.followup_study ' in command:
            raise RuntimeError('pause the study worker before this GPU pilot')
    root=Path(args.root);out=root/'speed_diagnostics/resident-v1';out.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device);torch.cuda.set_device(device)
    torch._dynamo.config.recompile_limit=64
    frame,_=frames(root,'davis','warm')
    train=frame[frame.partition=='train'].sort_values('pair_id',kind='stable').reset_index(drop=True)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    model=FollowupModel(FollowupModelConfig(**saved['identity']['model_config'])).to(device)
    model.load_state_dict(saved['model']);initial=copy.deepcopy(model.state_dict())
    baseline=FrozenFeatureStore(root/'features/davis')
    ram=FrozenFeatureStore(root/'features/davis',protein_limit=512)
    resident=ResidentFeatureStore(root/'features/davis')
    residency=resident.prepare_resident(frame,device)
    write_json(out/'residency.json',residency)
    legacy=chunks(train,32,20261001)
    selected=groups(legacy)[:8]
    whole=np.concatenate([p for p in selected[0]])
    def gradient(store,physical):
        model.eval();model.zero_grad(set_to_none=True)
        values=[]
        for ids in pack_legacy_chunks(selected[0],physical):
            part=train.loc[ids]
            y=torch.tensor(part.label.to_numpy(),device=device,dtype=torch.float32)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(store.batch(part,device),validate_inputs=False).values.float()
                loss=(p-y).square().sum()/len(whole)
            loss.backward();values.append(p.detach())
        prediction=torch.cat(values)
        gradient=torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.grad is not None])
        return prediction,gradient
    reference,reference_gradient=gradient(baseline,32)
    bf=reference.to(torch.bfloat16)
    ulp=(torch.nextafter(bf,torch.full_like(bf,float('inf')))-bf).float().abs().clamp_min(1e-6)
    probes=[];timings=[]
    for physical in (32,64,128):
        sample=train.loc[whole]
        expected=baseline.batch(sample,device);actual=resident.batch(sample,device)
        for field in fields(expected):
            torch.testing.assert_close(getattr(actual,field.name),getattr(expected,field.name),atol=0,rtol=0)
        del expected,actual
        prediction,gradient_value=gradient(resident,physical)
        delta=(prediction-reference).abs()
        relative=float(torch.linalg.vector_norm(gradient_value-reference_gradient)/reference_gradient.norm().clamp_min(1e-12))
        row={'physical_batch':physical,'prediction_max_abs_difference':float(delta.max()),
             'max_prediction_difference_in_bf16_ULP':float((delta/ulp).max()),
             'gradient_relative_l2':relative,'passed':bool((delta<=ulp+1e-6).all()) and relative<=.01}
        probes.append(row);write_json(out/'numerical_probes.json',probes)
    def timing(store,physical,label,threads=4):
        torch.set_num_threads(threads);model.load_state_dict(initial);model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
        def update(parts):
            optimizer.zero_grad(set_to_none=True)
            count=sum(len(p) for p in parts)
            for ids in pack_legacy_chunks(parts,physical):
                part=train.loc[ids]
                y=torch.tensor(part.label.to_numpy(),device=device,dtype=torch.float32)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=model(store.batch(part,device),validate_inputs=False).values.float()
                    loss=(pred-y).square().sum()/count
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
        for parts in selected[:2]:update(parts)
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        repeats=[]
        for repeat in range(3):
            start=time.perf_counter()
            for parts in selected[2:]:update(parts)
            torch.cuda.synchronize(device);repeats.append(time.perf_counter()-start)
        count=sum(len(p) for parts in selected[2:] for p in parts)
        row={'variant':label,'physical_batch':physical,'cpu_threads':threads,
             'seconds_per_repeat':repeats,'pairs_per_second':count/statistics.median(repeats),
             'peak_allocated_bytes':torch.cuda.max_memory_allocated(device)}
        timings.append(row);write_json(out/'timings.json',timings);print(json.dumps(row),flush=True)
        del optimizer
        return row
    timing(baseline,32,'legacy_cpu_cache64',16)
    timing(ram,32,'cpu_cache512',16)
    for row in probes:
        if row['passed']:
            try:timing(resident,row['physical_batch'],f"resident_{row['physical_batch']}")
            except torch.OutOfMemoryError:
                row['passed']=False;row['failure']='timing OOM';model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    passing=[r for r in timings if r['variant'].startswith('resident_')]
    best=max(passing,key=lambda r:r['pairs_per_second'])
    model.load_state_dict(initial)
    memory=_profile(model,resident,train,device,maximum=best['physical_batch'])
    compile_records=[];compile_selected=False
    with torch.random.fork_rng(devices=[device.index]):
        records,restorers=enable_segments(model,device=device)
    compile_records=records
    try:
        prediction,gradient_value=gradient(resident,best['physical_batch'])
        delta=(prediction-reference).abs()
        relative=float(torch.linalg.vector_norm(gradient_value-reference_gradient)/reference_gradient.norm().clamp_min(1e-12))
        compiled_gate={'prediction_max_abs_difference':float(delta.max()),
                       'max_prediction_difference_in_bf16_ULP':float((delta/ulp).max()),
                       'gradient_relative_l2':relative,
                       'passed':bool((delta<=ulp+1e-6).all()) and relative<=.01}
        if compiled_gate['passed']:
            compiled=timing(resident,best['physical_batch'],'resident_extended_triton')
            compile_selected=compiled['pairs_per_second']>best['pairs_per_second']*1.02
    except Exception as error:
        compiled_gate={'passed':False,'failure':f'{type(error).__name__}: {error}'}
    restore_segments(restorers)
    result={'at':timestamp(),'scope':'training-only disposable model/optimizer; excludes validation, checkpoints, cache startup and compile warmup; not a full epoch ETA',
            'checkpoint_sha256':sha256(args.checkpoint),'training_pairs':len(train),
            'resident_cache':residency,'numerical_probes':probes,'timings':timings,
            'extended_segments':compile_records,'extended_gate':compiled_gate,
            'selected_physical_batch':best['physical_batch'],'memory_profile':memory,
            'selected_extended_compile':compile_selected,
            'criteria':'exact feature/mask equality; prediction agreement within one BF16 output ULP; global gradient relative L2 <= 1%; compile selection requires >=2% measured throughput gain',
            'historical_fit_weights_modified':False}
    write_json(out/'result.json',result)
    print(json.dumps({k:result[k] for k in ('selected_physical_batch','selected_extended_compile','extended_gate')}),flush=True)


if __name__=='__main__':main()
