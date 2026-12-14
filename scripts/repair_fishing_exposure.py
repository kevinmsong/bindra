"""Archive the initial fishing draft and rebuild with full-component exclusion.

This migration is independent of scores: all candidates and seeds are selected
again using the unchanged activity thresholds, coverage and hash rules.
"""
from pathlib import Path
import json
from bindra.manuscript.artifacts import write_json, timestamp, sha256


def main():
    root=Path('runs/manuscript/20261017/ensemble-case-studies').resolve()
    state=json.loads((root/'status.json').read_text())
    import psutil
    if psutil.pid_exists(state['pid']):
        raise RuntimeError('stop the study worker before migrating its fishing artifacts')
    history=root/'history'/'fishing-initial-exposure-draft'
    history.mkdir(parents=True,exist_ok=True)
    if (history/'fishing').exists():raise RuntimeError('migration already archived')
    violations=__import__('pandas').read_csv(root/'exposure/fishing_exposure_violations.csv')
    (root/'fishing').rename(history/'fishing')
    write_json(history/'correction.json',{'at':timestamp(),'reason':'initial filter omitted transitive chemical components and failed multi-fragment Davis standardization',
        'excluded_initial_candidates':len(violations),'by_tier':violations.tier.value_counts().to_dict(),
        'selection_policy':'unchanged thresholds; rebuild coverage-first/hash-selected pools before accepting inference results',
        'score_independence':'no prediction, attention or docking result enters exclusions or new pool selection'})
    for name in ('prepare','exposure','fishing','cache','generator','docking','report'):
        state['steps'].pop(name,None)
    state.update(state='migration_complete',active_step=None,error=None,finished_at=timestamp())
    write_json(root/'status.json',state)
    lock=root/'worker.lock'
    if lock.exists():lock.unlink()
    from bindra.manuscript.ensemble_cases import prepare_cases
    print(prepare_cases(root,root/'ensemble.json'),flush=True)


if __name__=='__main__':main()
