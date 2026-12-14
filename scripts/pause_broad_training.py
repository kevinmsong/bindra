"""Pause the active broad-track refit at a saved epoch, then exit."""
from __future__ import annotations
import argparse,json,subprocess,time
from pathlib import Path
import torch
from bindra.manuscript.artifacts import write_json,timestamp,sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--reason',default='explicit user request: pause everything')
    parser.add_argument('--resume',action='store_true',help='Immediately resume after the saved epoch using the amended run policy.')
    args=parser.parse_args();root=Path(args.root)
    state=json.loads((root/'status.json').read_text())
    directory=root/'pretrain-cold_drug-broad-ligand/refit-all-eligible'
    progress=json.loads((directory/'progress.json').read_text())
    if state.get('active_step')!='broad_ligand_pretraining' or progress['phase']!='training':
        raise RuntimeError('inspect the current stage before pausing this refit')
    worker=int(state['pid']);trainer=int(progress['pid']);boundary=int(progress['epoch'])
    record={'state':'waiting_for_checkpoint','requested_at':timestamp(),'worker_pid':worker,
        'trainer_pid':trainer,'checkpoint_directory':str(directory),'boundary_epoch':boundary,'reason':args.reason}
    write_json(root/'pause_request.json',record)
    state.update(state='pausing',pause_requested_at=record['requested_at']);write_json(root/'status.json',state)
    print(f'Pause requested: waiting for refit epoch {boundary} to be saved.',flush=True)
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        try:
            history=json.loads((directory/'history.json').read_text())['epochs']
            complete=max((int(h['epoch'])+1 for h in history if h['split']=='train'),default=0)
            if complete>=boundary:
                payload=torch.load(directory/'last.pt',map_location='cpu',weights_only=False,mmap=True)
                if payload['epoch']!=complete:
                    time.sleep(2);continue
                saved_step=payload['global_step'];del payload
                break
        except (OSError,ValueError):pass
        time.sleep(2)
    else:raise RuntimeError('checkpoint wait expired; inspect running processes before stopping')
    script=Path(__file__).with_name('restart_pretraining_at_checkpoint.ps1')
    result=subprocess.run(['pwsh','-NoProfile','-File',str(script),'-WorkerPid',str(worker),
        '-PretrainPid',str(trainer),'-RunRoot',str(root)],capture_output=True,text=True)
    if result.returncode:
        record.update(state='exit_check_failed',stdout=result.stdout,stderr=result.stderr)
        write_json(root/'pause_request.json',record)
        raise RuntimeError(f'Pause exit check failed: {result.stderr}')
    print(result.stdout.strip(),flush=True)
    state=json.loads((root/'status.json').read_text())
    state.update(state='paused',pid=None,paused_at=timestamp(),pause_reason=args.reason,
        resume_step='broad_ligand_pretraining',resume_phase='full eligible corpus refit')
    state['steps']['broad_ligand_pretraining']['state']='paused'
    write_json(root/'status.json',state)
    lock=root/'worker.lock'
    if lock.exists():
        if int(lock.read_text())!=worker:raise RuntimeError('lock owner changed; do not remove it')
        lock.unlink()
    progress=json.loads((directory/'progress.json').read_text())
    progress.update(phase='paused',completed_epoch=complete,pid=None,updated_at=timestamp())
    write_json(directory/'progress.json',progress)
    record.update(state='paused',paused_at=state['paused_at'],completed_refit_epochs=complete,global_step=saved_step,
        checkpoint_sha256=sha256(directory/'last.pt'))
    write_json(root/'pause_request.json',record)
    print(f'Paused with {complete} completed refit epochs; model, optimizer and RNG checkpoint preserved.',flush=True)
    if args.resume:
        import sys
        process=subprocess.Popen([sys.executable,'-u','-m','bindra','manuscript','broad','--out',str(root)])
        record.update(state='resuming',new_worker_pid=process.pid,resumed_at=timestamp())
        write_json(root/'pause_request.json',record)
        return process.wait()


if __name__=='__main__':raise SystemExit(main())
