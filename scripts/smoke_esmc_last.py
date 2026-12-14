"""Verify native-cache equivalence and live final-block gradients on the real GPU."""
import gc,json
from pathlib import Path
import torch
from bindra.encoders.protein_last import prepare_upstream_cache,UpstreamWindowCache,ESMCLastBlock
from bindra.manuscript.protocol import load_benchmark
from bindra.runtime.device import select_device,DeviceRequirement
from bindra.manuscript.artifacts import write_json,timestamp

def main():
    torch.set_num_threads(4);device=select_device(DeviceRequirement(min_memory_gib=12));torch.cuda.set_device(device)
    root=Path('runs/manuscript/20261012/broad-esmc-last');directory=root/'smoke_protein_upstream'
    seq=load_benchmark('davis').frame.sequence.iloc[0];sequences=[seq[:64],seq[:99]]
    source=prepare_upstream_cache(sequences,directory,device);gc.collect();torch.cuda.empty_cache()
    cache=UpstreamWindowCache(directory);batch=cache.collate(sequences).to(device)
    model=ESMCLastBlock(source).to(device);model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):features,mask=model(batch)
    differences=[]
    for i,sequence in enumerate(sequences):
        window=cache.get(sequence)['windows'][0];ref=window['reference'][window['keep']].float().to(device)
        differences.append(float((features[i,:len(sequence)]-ref).detach().abs().max()))
    model.train();torch.cuda.reset_peak_memory_stats(device)
    readout=torch.nn.Linear(1152,1).to(device);optimizer=torch.optim.AdamW(model.block.parameters(),lr=1e-5,fused=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):before,_=model(batch);loss=readout(before[mask]).float().square().mean()
    loss.backward();nonzero=sum(p.grad is not None and bool((p.grad!=0).any()) for p in model.block.parameters())
    if not nonzero or any(p.grad is not None for p in model.norm.parameters()):raise RuntimeError('last-block gradient/freezing test failed')
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.block.parameters()):raise RuntimeError('nonfinite last-block gradients')
    optimizer.step()
    with torch.autocast('cuda',dtype=torch.bfloat16):after,_=model(batch)
    change=float((before-after).detach().abs().max())
    result={'timestamp':timestamp(),'trainable_parameters':sum(p.numel() for p in model.block.parameters()),
        'parameters_receiving_nonzero_gradient':nonzero,'final_norm_frozen':True,'frozen_input_requires_grad':batch.hidden.requires_grad,
        'native_cache_max_absolute_differences':differences,'representation_change_after_update':change,
        'peak_allocated_GiB':torch.cuda.max_memory_allocated(device)/1024**3,'passed':max(differences)<.05 and change>0,
        'scope':'Two short training-protein sequence slices; no affinity test labels; production batches need their own memory profile'}
    write_json(root/'esmc_last_gpu_validation.json',result);print(json.dumps(result),flush=True)
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
