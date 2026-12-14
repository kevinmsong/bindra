"""Versioned generator budgets; independent of affinity and docking seeds."""
from pathlib import Path
import json

ARMS=('structured','global','uniform','shuffled','seed_only','target_shuffled')
SEEDS=(20261001,20261002,20261003)
CONFIRMATION_ARMS=('structured','global','shuffled')


def resolve_root(generator_root):
    """Explicit version switch; old fits stay at their original paths."""
    root=Path(generator_root)
    pointer=root/'current_revision.json'
    if not pointer.exists():return root
    document=json.loads(pointer.read_text(encoding='utf-8'))
    if document.get('schema')!='bindra-generator-revision-pointer-v1':raise ValueError('unknown generator revision pointer')
    relative=Path(document['relative_path'])
    destination=(root/relative).resolve()
    if relative.is_absolute() or not destination.is_relative_to((root/'revisions').resolve()):
        raise ValueError('generator revision must stay inside the revisions directory')
    if not (destination/'revision.json').exists():raise ValueError('generator revision manifest missing')
    return destination


def staged_schedule():
    runs=[{'arm':arm,'seed':SEEDS[0],'stage':'initial_comparison',
           'evidence_tier':'replicated_confirmation' if arm in CONFIRMATION_ARMS else 'exploratory_single_seed'} for arm in ARMS]
    runs += [{'arm':arm,'seed':seed,'stage':'confirmation','evidence_tier':'replicated_confirmation'}
             for seed in SEEDS[1:] for arm in CONFIRMATION_ARMS]
    return {'schema':'bindra-generator-schedule-v1','budget':'staged-12',
        'initial_seed':SEEDS[0],'confirmation_arms':list(CONFIRMATION_ARMS),
        'confirmation_seeds':list(SEEDS),'runs':runs,'planned_fits':12,
        'samples_per_query':100,'selection':'confirmation arms fixed by explicit user instruction; no held-out metric selection',
        'affinity_training_seeds_changed':False,
        'interpretation':'All six conditions have one matched seed. Only structured, global-only and shuffled-iBAM have three-seed confirmation; other conditions remain exploratory.'}


def full_schedule():
    """All six arms receive the same three seeds, with a matched first round."""
    runs=[{'arm':arm,'seed':seed,'stage':'initial_comparison' if seed==SEEDS[0] else 'confirmation',
           'evidence_tier':'replicated_confirmation'} for seed in SEEDS for arm in ARMS]
    return {'schema':'bindra-generator-schedule-v1','budget':'full-18',
        'initial_seed':SEEDS[0],'confirmation_arms':list(ARMS),'confirmation_seeds':list(SEEDS),
        'runs':runs,'planned_fits':18,'samples_per_query':100,
        'selection':'all six conditions receive all three prespecified seeds by explicit user instruction; no held-out metric selection',
        'affinity_training_seeds_changed':False,
        'interpretation':'All six conditioning conditions receive three independent training seeds. The first matched-seed round precedes the remaining replications; 18 total fits.'}


def load_schedule(generator_root):
    path=resolve_root(generator_root)/'schedule.json'
    if not path.exists():
        return {'schema':'bindra-generator-schedule-v1','budget':'historical-18',
            'runs':[{'arm':arm,'seed':seed,'stage':'full','evidence_tier':'replicated_confirmation'} for arm in ARMS for seed in SEEDS],
            'planned_fits':18,'samples_per_query':100,
            'interpretation':'Historical six-arm, three-seed schedule.'}
    plan=json.loads(path.read_text(encoding='utf-8'))
    if plan not in (staged_schedule(),full_schedule()):raise ValueError('unrecognized or modified generator schedule; preserve the declared protocol')
    return plan


def required_runs(generator_root):
    return [(row['arm'],row['seed']) for row in load_schedule(generator_root)['runs']]


def completion(generator_root):
    root=resolve_root(generator_root);expected=required_runs(root)
    missing=[{'arm':arm,'seed':seed} for arm,seed in expected if not (root/arm/f'seed-{seed}/complete.json').exists()]
    return {'planned_fits':len(expected),'completed_fits':len(expected)-len(missing),'pending':missing,'complete':not missing}
