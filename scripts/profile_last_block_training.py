"""Profile prespecified largest-shape training batches before broad-track training."""
import gc,json,time
from pathlib import Path
import numpy as np
import torch
from bindra.manuscript.benchmark_training import EntityInputs,build_model
from bindra.manuscript.protocol import load_benchmark,SEEDS
from bindra.encoders.protein_last import UpstreamWindowCache
from bindra.runtime.device import select_device,DeviceRequirement
from bindra.manuscript.artifacts import write_json,timestamp

def main():
    torch.set_num_threads(4);device=select_device(DeviceRequirement(min_memory_gib=12));torch.cuda.set_device(device)
    root=Path('runs/manuscript/20261012/broad-esmc-last');records=[]
    for dataset in ('davis','kiba'):
        b=load_benchmark(dataset);inputs=EntityInputs(b,'bindra');inputs.upstream_windows=UpstreamWindowCache(root/'protein_upstream')
        chunks=inputs.batches(b.inner(0)[0],64,seed=SEEDS[0])
        def size(ids):
            seqs=b.frame.sequence.to_numpy()[ids];unique=set(seqs);windows=sum(inputs.upstream_windows.index['sequences'][__import__('bindra.features.types',fromlist=['sequence_digest']).sequence_digest(s)]['windows'] for s in unique)
            return len(ids)*max(map(len,seqs))+windows*min(2048,max(map(len,unique))+2)
        ids=max(chunks,key=size)
        model=build_model('bindra',.1,protein_last_initial=root/'protein_upstream/last_block_initial.pt').to(device);model.train()
        opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-5,fused=True)
        targets=torch.tensor(b.frame.label.to_numpy()[ids],dtype=torch.float32,device=device)
        torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(inputs.batch(ids,device)).float();loss=(out-targets).square().mean()
        loss.backward();opt.step();torch.cuda.synchronize(device)
        grads=sum(p.grad is not None and bool((p.grad!=0).any()) for p in model.protein_last.block.parameters())
        peak=torch.cuda.max_memory_allocated(device)/1024**3
        row={'dataset':dataset,'training_pairs':ids.tolist(),'logical_pairs':len(ids),'shape_selection':'maximum estimated activation size from training pairs only',
            'peak_allocated_GiB':peak,'seconds_including_batch_preparation':time.perf_counter()-started,
            'last_block_parameters_receiving_nonzero_gradient':grads,'finite_loss':bool(torch.isfinite(loss)),'passed':peak<14.5 and grads>0 and bool(torch.isfinite(loss))}
        records.append(row);print(json.dumps({k:v for k,v in row.items() if k!='training_pairs'}),flush=True)
        del model,opt,inputs,targets,out,loss;gc.collect();torch.cuda.empty_cache()
    write_json(root/'production_memory_profile.json',{'timestamp':timestamp(),'records':records,'passed':all(r['passed'] for r in records)})
    if not all(r['passed'] for r in records):raise SystemExit(1)

if __name__=='__main__':main()
