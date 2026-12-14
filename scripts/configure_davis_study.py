"""Record the user's Davis-only amendment without rewriting historical results."""
import json
import shutil
from pathlib import Path
from bindra.manuscript.artifacts import write_json,timestamp,sha256
from bindra.manuscript.protocol import BENCHMARK_SEEDS
from bindra.manuscript.davis_optimization import DEFAULT_PLAN


def configure(root=Path('runs/manuscript/20261012/broad-esmc-last')):
    root=Path(root);stamp=timestamp().replace(':','').replace('-','')
    for directory in (root,root.parent):
        path=directory/'execution_amendments.json'
        previous=json.loads(path.read_text()) if path.exists() else {}
        if path.exists():
            archive=directory/'scope_history'/stamp/path.name
            archive.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,archive)
        previous.update(updated_at=timestamp(),datasets=['davis'],benchmark_seeds=list(BENCHMARK_SEEDS),
            models_to_train=['bindra'],primary_outcome='Davis DTA prediction performance',
            supporting_experiments_deferred=True,
            optimization={'enabled':True,'plan':'davis_optimization_plan.json','baseline_seeds':5,
                'screening_candidates':36,'five_fold_confirmation_candidates':8,'optimized_final_seeds':5},
            benchmark_fit_counts={'initial_tuning':30,'initial_final':5,'optimization_screening':36,
                                  'optimization_confirmation_max':40,'optimized_final':5})
        previous.setdefault('authorizations',[]).append(
            '2026-10-15: User removed KIBA, requested five-seed Davis evaluation after six configurations, then extensive validation-only hyperparameter and architecture optimization.')
        write_json(path,previous)
        plan=directory/'davis_optimization_plan.json'
        if plan.exists() and json.loads(plan.read_text())!=DEFAULT_PLAN:raise ValueError('existing search plan differs; do not overwrite')
        write_json(plan,DEFAULT_PLAN)
    status_path=root/'status.json'
    state=json.loads(status_path.read_text());state['datasets']=['davis'];state['benchmark_seeds']=list(BENCHMARK_SEEDS)
    state['steps'].pop('kiba_bindra',None)
    state['pause_reason']='checkpoint maintenance for user-authorized Davis-only study amendment; auto-resume after checks'
    state.setdefault('study_amendments',[]).append({'at':timestamp(),'datasets':['davis'],'seeds':list(BENCHMARK_SEEDS),
        'optimization_plan_sha256':sha256(root/'davis_optimization_plan.json')})
    write_json(status_path,state)
    pause=root/'pause_request-dta.json'
    if pause.exists():
        data=json.loads(pause.read_text());data['reason']=state['pause_reason'];write_json(pause,data)
    note='''

## 2026-10-15 Davis-only optimization amendment

The active study now contains Davis only. KIBA has been removed from execution,
comparison tables and current figures. Historical source files, caches and audits
remain provenance artifacts. The already completed 649,364-molecule, five-epoch
ligand refit is unchanged; its conservative original chemistry exclusions also
excluded KIBA. That historical exclusion must not be rewritten as Davis-only.

Finish six configurations / five folds, then fit and score the validation-selected
baseline on five seeds (20261001-20261005). Freeze the broader search space and
candidate list before any of those test metrics are released. Next screen 36
prespecified candidates on training fold 0 (60 epochs, patience 12), confirm the
best eight with fresh fits on all five folds (200 epochs, patience 25), and retain
the original winner as an eligible control. Select solely by mean validation MSE.
Refit the optimized selection on all 25,046 official training pairs with five
seeds, using the ceiling of the median best validation epoch, then score the
5,010 official test pairs. Test scores do not promote candidates, select epochs,
choose architectures or select a seed. Initial and optimized benchmark phases
are reported separately; this is not an untouched or prospective test claim.

The fixed search includes learning rate, dropout, Adam/AdamW, weight decay,
separate final-block learning rate, constant/cosine-warmup schedules, fusion
width 192/256, depth 2/3, feed-forward expansion and 2/4-head pooling. Ligand
pretraining shapes remain compatible. Architecture-specific memory, gradient and
accelerator-equivalence gates precede training. Optimizer/RNG resumption, bf16,
Triton compilation and existing caching remain enabled. Larger models are
candidates, not presumed improvements. Every attempted trial and exclusion is
exported. Report MSE primarily, CI and all declared secondary metrics, five-seed
variation and separate dependency-aware metric intervals. Published results
remain author-reported with split/pretraining/selection qualifications.

Generator training, fishing, structural validation and BindingDB refinement are
deferred from the active Davis-only queue. They are not represented as completed.
'''
    with (root/'METHODS.md').open('a',encoding='utf-8') as handle:handle.write(note)
    print('Configured Davis-only study, five seeds and fixed 36-candidate optimization plan.')


if __name__=='__main__':configure()
