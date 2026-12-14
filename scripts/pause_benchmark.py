"""Pause the active broad-track DTA trial at its next completed checkpoint."""
import argparse,json,subprocess,time
from pathlib import Path
import torch
from bindra.manuscript.artifacts import write_json,timestamp,sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--boundary',type=int)
    args=parser.parse_args();root=Path(args.root)
    state=json.loads((root/'status.json').read_text());step=state.get('active_step')
    if step not in ('davis_bindra','davis_optimization'):raise RuntimeError('inspect the active step before pausing a benchmark')
    dataset=step.split('_')[0]
    if step=='davis_optimization':
        active=json.loads((root/'optimization_status.json').read_text())
        current=Path(active['active_trial'])/'progress.json'
    else:
        paths=list(root.glob(f'{dataset}/matched/bindra/**/progress.json'))
        current=max(paths,key=lambda p:p.stat().st_mtime)
    directory=current.parent
    progress=json.loads(current.read_text());worker=int(state['pid']);trainer=int(progress['pid'])
    boundary=args.boundary or int(progress['epoch'])
    record={'state':'waiting_for_checkpoint','requested_at':timestamp(),'worker_pid':worker,'trainer_pid':trainer,
        'trial_directory':str(directory),'boundary_epoch':boundary,'reason':'explicit user request: pause it'}
    write_json(root/'pause_request-dta.json',record)
    state.update(state='pausing',pause_requested_at=record['requested_at']);write_json(root/'status.json',state)
    print(f'Waiting for {directory.name}, epoch {boundary} checkpoint.',flush=True)
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        try:
            history=json.loads((directory/'history.json').read_text())['history']
            completed=len(history)
            if completed>=boundary:
                saved=torch.load(directory/'last.pt',map_location='cpu',weights_only=False,mmap=True)
                if int(saved['epoch'])+1!=completed:
                    time.sleep(1);continue
                best=saved['best'];optimizer_saved=bool(saved['optimizer']['state']);rng_saved=saved['rng'] is not None
                del saved
                break
        except (OSError,ValueError):pass
        time.sleep(1)
    else:raise RuntimeError('checkpoint wait expired; inspect processes before stopping')
    script=Path(__file__).with_name('restart_pretraining_at_checkpoint.ps1')
    stopped=subprocess.run(['pwsh','-NoProfile','-File',str(script),'-WorkerPid',str(worker),'-PretrainPid',str(trainer),
        '-RunRoot',str(root),'-TrainerKind','optimization' if step=='davis_optimization' else 'benchmark'],capture_output=True,text=True)
    if stopped.returncode:
        record.update(state='exit_check_failed',stderr=stopped.stderr,stdout=stopped.stdout)
        write_json(root/'pause_request-dta.json',record);raise RuntimeError(stopped.stderr)
    print(stopped.stdout.strip(),flush=True)
    lock=root/'worker.lock'
    if lock.exists():
        if int(lock.read_text())!=worker:raise RuntimeError('worker lock owner changed')
        lock.unlink()
    state=json.loads((root/'status.json').read_text())
    state.update(state='paused',pid=None,paused_at=timestamp(),pause_reason=record['reason'],resume_step=step,
        resume_phase=f'{directory}: after {completed} completed epochs')
    state['steps'][step]['state']='paused';write_json(root/'status.json',state)
    progress=json.loads(current.read_text());progress.update(phase='paused',pid=None,completed_epoch=completed,updated_at=timestamp())
    write_json(current,progress)
    record.update(state='paused',paused_at=state['paused_at'],completed_epochs=completed,best_validation_mse=best,
        optimizer_saved=optimizer_saved,rng_saved=rng_saved,checkpoint_sha256=sha256(directory/'last.pt'))
    write_json(root/'pause_request-dta.json',record)
    print(f'Paused after {completed} epochs; best validation MSE {best:.6f}.',flush=True)


if __name__=='__main__':main()
