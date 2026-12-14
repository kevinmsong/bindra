"""Stop only the final-study worker; resume from committed checkpoints/queries."""
from pathlib import Path
import json
import sys

import psutil

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bindra.manuscript.artifacts import timestamp,write_json


def main():
    root=Path('runs/manuscript/20261023/final-model-studies')
    state=json.loads((root/'status.json').read_text());pid=state.get('pid')
    if state['state']=='paused':print('Already paused.');return
    if not pid or not psutil.pid_exists(pid):raise RuntimeError('No live recorded worker; inspect state before changing it')
    worker=psutil.Process(pid);args=worker.cmdline()
    if 'bindra.manuscript.final_study' not in args or Path(worker.cwd()).resolve()!=Path.cwd().resolve():
        raise RuntimeError('Worker identity does not match this study/workspace')
    # Freeze the producer first, preventing another GPU/docking job from being
    # launched while its existing process tree is collected and stopped.
    worker.suspend();children=worker.children(recursive=True);parent=worker.parent()
    for process in children:
        try:process.suspend()
        except psutil.NoSuchProcess:pass
    stopped=[]
    for process in reversed(children+[worker]):
        try:process.terminate();stopped.append(process.pid)
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(children+[worker],timeout=5)
    for process in alive:process.kill()
    if parent is not None:
        try:
            if 'bindra.manuscript.final_study' in parent.cmdline():parent.terminate();stopped.append(parent.pid)
        except psutil.NoSuchProcess:pass
    if psutil.pid_exists(pid):raise RuntimeError('Worker did not exit')
    previous=json.loads((root/'status.json').read_text());step=previous.get('active_step')
    paused=timestamp()
    write_json(root/'pause_history'/f"{paused.replace(':','-')}.json",{'before':previous,'stopped_pids':stopped,
        'worker_command':args,'reason':'explicit user request: pause it','at':paused})
    previous.update(state='paused',pid=None,paused_at=paused,pause_reason='explicit user request: pause it',resume_step=step)
    previous.pop('finished_at',None)
    if step:previous['steps'][step].update(state='paused',paused_at=paused)
    for directory in (root,root/'primary',root/'attention'):write_json(directory/'status.json',previous)
    for path in (root/'worker.lock',Path('runs/manuscript/gpu-worker.lock')):
        if path.exists():
            if int(path.read_text().strip())!=pid:raise RuntimeError('Lock ownership changed; leaving it intact')
            path.unlink()
    generator=root/'attention/generator'
    trained=list(generator.glob('*/seed-*/training_complete.json'))
    sampled=list(generator.glob('*/seed-*/complete.json'))
    query_markers=list(generator.glob('*/seed-*/evaluation/*/complete.json'))
    draws=sum(json.loads(p.read_text()).get('n_samples',0) for p in query_markers)
    record={'state':'paused','paused_at':paused,'resume_step':step,'trained_runs':len(trained),
        'fully_sampled_runs':len(sampled),'committed_query_runs':len(query_markers),'committed_draws':draws,
        'stopped_pids':stopped,'resume':'python -u -m bindra.manuscript.final_study --device auto',
        'resumption':'Existing optimizer/RNG checkpoints and completed query exports retained; interrupted query is replayed deterministically.'}
    write_json(root/'pause.json',record);print(json.dumps(record))


if __name__=='__main__':main()
