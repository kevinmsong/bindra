"""Monitored epoch-boundary restart for the explicitly shortened broad run."""
from __future__ import annotations
import argparse,json,subprocess,sys,time
from pathlib import Path
import torch
from bindra.manuscript.artifacts import write_json,timestamp,sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    args=parser.parse_args();root=Path(args.root)
    state=json.loads((root/'status.json').read_text());selection=root/'pretrain-cold_drug-broad-ligand'
    progress=json.loads((selection/'progress.json').read_text())
    if state.get('active_step')!='broad_ligand_pretraining' or progress['phase'] not in ('training','unsupervised validation'):
        raise RuntimeError('expected an active pretraining selection epoch')
    worker=int(state['pid']);trainer=int(progress['pid']);boundary=int(progress['epoch'])
    if boundary>=20:raise RuntimeError('inspect completed epochs before applying the shorter cap')
    record={'state':'waiting_for_checkpoint','requested_at':timestamp(),'original_worker_pid':worker,
        'original_trainer_pid':trainer,'boundary_epoch':boundary,'new_epoch_cap':20,'schedule_epochs':30}
    control=root/'pretraining_restart.json';write_json(control,record)
    print(f'Waiting for epoch {boundary} checkpoint; then resume with cap 20 and original LR horizon 30.',flush=True)
    deadline=time.monotonic()+1800
    while time.monotonic()<deadline:
        try:
            history=json.loads((selection/'history.json').read_text())['epochs']
            complete=max((int(h['epoch'])+1 for h in history if h['split']=='val'),default=0)
            if complete>=boundary:
                payload=torch.load(selection/'last.pt',map_location='cpu',weights_only=False,mmap=True)
                if int(payload['epoch'])!=complete:
                    time.sleep(2);continue
                # Both checkpoint writes precede the history write. Verify the best file too.
                best=torch.load(selection/'best.pt',map_location='cpu',weights_only=False,mmap=True)
                if best['best_metric']!=payload['best_metric']:
                    time.sleep(2);continue
                del payload,best
                break
        except (OSError,ValueError,json.JSONDecodeError):pass
        time.sleep(2)
    else:raise RuntimeError('no safe checkpoint boundary within 30 minutes; workers left untouched')
    result=subprocess.run(['pwsh','-NoProfile','-File',str(Path(__file__).with_suffix('.ps1')),
        '-WorkerPid',str(worker),'-PretrainPid',str(trainer),'-RunRoot',str(root)],capture_output=True,text=True)
    if result.returncode:
        record.update(state='exit_check_failed',stop_stdout=result.stdout,stop_stderr=result.stderr)
        write_json(control,record)
        raise RuntimeError(f'Worker exit check failed; inspect actual processes before restarting: {result.stderr}')
    print(result.stdout.strip(),flush=True)
    record.update(state='checkpoint_saved_workers_stopped',completed_epoch=complete,
        checkpoint_sha256=sha256(selection/'last.pt'),stopped_at=timestamp())
    write_json(control,record)
    lock=root/'worker.lock'
    if lock.exists():
        if int(lock.read_text())!=worker:raise RuntimeError('worker lock changed; refusing to remove it')
        lock.unlink()
    state=json.loads((root/'status.json').read_text())
    state.update(state='restarting',pid=None,epoch_cap=20)
    state['steps']['broad_ligand_pretraining']['state']='pending'
    write_json(root/'status.json',state)
    record.update(state='resuming',resumed_at=timestamp());write_json(control,record)
    print(f'Resuming after {complete} completed epochs. Optimizer and RNG come from last.pt.',flush=True)
    process=subprocess.Popen([sys.executable,'-u','-m','bindra','manuscript','broad','--out',str(root)])
    record.update(state='resumed',new_worker_pid=process.pid);write_json(control,record)
    return process.wait()


if __name__=='__main__':raise SystemExit(main())
