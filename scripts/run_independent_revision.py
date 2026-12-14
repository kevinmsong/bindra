"""Local asset preparation and sequential execution of the locked public runner."""
from pathlib import Path
import gc
import os
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from reference.study import lock_protocol,neural,classical,evaluate,davis_stability,DEFAULT_OUT
from reference.data import official_dataset
from reference.lease import gpu_lease
from reference.io import write_json,timestamp

def main():
    out=DEFAULT_OUT;policy=lock_protocol(out,ROOT/'reference/protocol.json','data/external')
    device=torch.device(f'cuda:{max(range(torch.cuda.device_count()),key=lambda i:torch.cuda.get_device_properties(i).total_memory)}')
    torch.set_num_threads(8)
    try:
        with gpu_lease(ROOT/'runs/manuscript/gpu-worker.lock'):
            frame,folds,test=official_dataset('kiba',ROOT/'data/external',policy['protein_input_cap'])
            if not (out/'exposure/complete.json').exists():raise ValueError('Run exposure audit first')
            features=out/'features/kiba'
            write_json(out/'status.json',{'state':'preparing','stage':'frozen_encoder_features','pid':os.getpid(),'at':timestamp()})
            from bindra.manuscript.followup_features import prepare
            prepare(frame,features,device=device)
            gc.collect();torch.cuda.empty_cache()
            neural(out,policy,frame,folds,device,features,ROOT/'data/external/reviewer_baselines')
            classical(out,policy,frame,folds)
            evaluate(out,policy,frame,folds,test,device,features,ROOT/'data/external/reviewer_baselines')
            davis_stability(out,policy,ROOT/'data/external',ROOT/'runs/manuscript/20261018/architecture-generalization/features/davis',device)
            write_json(out/'status.json',{'state':'complete','at':timestamp()})
    except BaseException as exc:
        write_json(out/'failure.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'at':timestamp()})
        raise

if __name__=='__main__':main()
