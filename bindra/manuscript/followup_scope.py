"""Explicit scope reductions preserve the original frozen study identity."""
import hashlib
import json
from pathlib import Path

DEFAULT_DATASETS = ('davis', 'kiba', 'bindingdb')
DEFAULT_PROTOCOLS = ('warm', 'cold_drug', 'cold_protein', 'cold_both', 'scaffold')


def effective_datasets(root):
    root = Path(root)
    source = root/'study.json'
    original = json.loads(source.read_text()) if source.exists() else {}
    approved = tuple(original.get('datasets', DEFAULT_DATASETS))
    path = root/'scope_amendment.json'
    if not path.exists():
        return approved
    amendment = json.loads(path.read_text())
    if amendment.get('schema') != 'bindra-followup-scope-reduction-v1':
        raise ValueError('unknown follow-up scope amendment')
    if not source.exists() or amendment.get('original_study_sha256') != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('scope amendment belongs to a different frozen study')
    selected = tuple(amendment.get('datasets', []))
    if not selected or len(set(selected)) != len(selected) or any(d not in approved for d in selected):
        raise ValueError('scope amendment must retain a unique nonempty subset of the original datasets')
    if selected != tuple(d for d in approved if d in selected):
        raise ValueError('scope amendment must preserve original dataset order')
    return selected


def effective_execution(root):
    root = Path(root)
    result = {'protocols': list(DEFAULT_PROTOCOLS), 'ranking': True,
              'classical': True, 'explain': True, 'deferred_work': []}
    path = root/'execution_amendment.json'
    if not path.exists():
        return result
    value = json.loads(path.read_text())
    source = root/'study.json'
    if value.get('schema') != 'bindra-followup-execution-reduction-v1' or not source.exists() or value.get('original_study_sha256') != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('execution amendment does not match the frozen study')
    protocols = value.get('protocols', [])
    if not protocols or 'warm' not in protocols or protocols != [p for p in DEFAULT_PROTOCOLS if p in protocols]:
        raise ValueError('execution protocols must retain warm-start and preserve unique protocol order')
    for flag in ('ranking', 'classical', 'explain'):
        if type(value.get(flag)) is not bool:
            raise ValueError('execution stage flags must be explicit booleans')
    return {key: value[key] for key in result}


def planned_final_fits(datasets, protocols=DEFAULT_PROTOCOLS, *, root=None):
    # Eight arms × three seeds on Davis warm; three arms elsewhere.
    total=sum((24 if dataset == 'davis' else 9) if protocol == 'warm' else 9
              for dataset in datasets for protocol in protocols)
    if root is not None:
        # Count an extra validated F arm only when a cold protocol actually
        # retains G as its local alternative. Unstarted protocols keep base budgets.
        for dataset in datasets:
            for protocol in protocols:
                if protocol=='warm':continue
                path=Path(root)/'experiments'/dataset/protocol/'selection.json'
                if path.exists():
                    total+=3*max(0,len(json.loads(path.read_text()).get('final_arms',[]))-3)
    return total
