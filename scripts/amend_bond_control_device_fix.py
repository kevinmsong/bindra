"""Record the export-device repair before resuming the failed replacement study."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bindra.manuscript.artifacts import sha256,timestamp,write_json


def amend(root=Path('runs/manuscript/20261023/final-model-studies')):
    import psutil
    root=Path(root);archive=root/'amendments/bond-control-device-fix'
    state=json.loads((root/'status.json').read_text())
    if state['state']!='failed' or state['active_step']!='bond_controls' or psutil.pid_exists(state['pid']):
        raise ValueError('amend only the stopped bond-control failure')
    old=json.loads((archive/'execution_identity.before.json').read_text())
    current=json.loads((root/'execution_identity.json').read_text())
    if current!=old:raise ValueError('unexpected pre-amendment execution identity')
    changes={p:(digest,sha256(p)) for p,digest in old['implementation_sha256'].items() if sha256(p)!=digest}
    if len(changes)!=1 or Path(next(iter(changes))).name!='bond_validation.py':
        raise ValueError('repair must change only the bond-control export caller')
    path=next(iter(changes))
    if sha256(archive/'bond_validation.before.py')!=changes[path][0]:raise ValueError('old source archive mismatch')
    completed=list((root/'attention/structures').glob('*/complete.json'))
    if len(completed)!=30 or state['steps']['structures']['state']!='complete':raise ValueError('structural preservation mismatch')
    if any((root/'attention/generator').glob('*/seed-*/best.pt')):raise ValueError('generator fits already exist')
    for role in ('primary','attention'):
        if not json.loads((root/role/'verification/complete.json').read_text())['complete']:raise ValueError('missing frozen verification')
    updated=json.loads(json.dumps(old));updated['implementation_sha256'][path]=changes[path][1]
    write_json(archive/'amendment.json',{'at':timestamp(),'changed_file':path,'before_sha256':changes[path][0],
        'after_sha256':changes[path][1],'reason':'GPU bond-control caller supplied GPU indices to a CPU numeric exporter',
        'repair':'detach/cast weights and distance logits and transfer graph indices to CPU together before unchanged export',
        'resumed_stage':'bond_controls','preserved_structural_markers':{str(p):sha256(p) for p in completed},
        'affinity_models_changed':False,'conditioning_changed':False,'generator_fits_started':False,
        'regression_test':'tests/test_bond_map.py::TestTheMap::test_export_keeps_cuda_weights_and_indices_aligned',
        'test_report_sha256':sha256(root/'qa/bond-device-fix-tests.xml')})
    write_json(root/'execution_identity.json',updated)
    print('Recorded device-export repair; all 30 completed structural cases and frozen predictions preserved.')


if __name__=='__main__':amend()
