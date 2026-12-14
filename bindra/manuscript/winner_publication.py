"""Winner-independent BINDRA framing and post-selection evidence verification.

The frozen three-seed validation decision is the only source of architecture
selection. Test data are opened only by the post-refit prediction auditor.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .artifacts import sha256, timestamp, write_json

DESCRIPTIONS = {
    'A': 'protein-only regression', 'B': 'ligand-only regression',
    'C': 'pooled protein-ligand concatenation', 'D': 'gated pooled protein-ligand fusion',
    'E': 'FiLM and bidirectional cross-attention', 'F': 'bidirectional cross-attention without FiLM',
    'G': 'FiLM, bidirectional cross-attention and readout gates',
    'C-matched': 'pooled concatenation with an E/G-capacity-matched regression head',
}
METRICS = ('mse','rmse','mae','concordance_index','pearson','spearman',
           'rm2_deepdta','rm2_conventional','average_precision','trapezoidal_pr_auc')


def read(path, default=None):
    path=Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def policy(root):
    root=Path(root);value=read(root/'winner_publication_amendment.json')
    if value is None:return None
    if (value.get('schema')!='bindra-any-winner-publication-v1'
        or value.get('original_study_sha256')!=sha256(root/'study.json')
        or value.get('selection_amendment_sha256')!=sha256(root/'selection_replication_amendment.json')
        or value.get('selection_metric')!='mean_seed_validation_MSE'
        or value.get('test_based_selection') is not False):
        raise ValueError('winner publication amendment does not match the frozen validation protocol')
    return value


def capabilities(arm):
    if arm not in DESCRIPTIONS:raise ValueError('unknown selected architecture')
    cross=arm in ('E','F','G');ligand=arm!='A';protein=arm!='B'
    return {'arm':arm,'description':DESCRIPTIONS[arm], 'uses_protein':protein,'uses_ligand':ligand,
            'cross_attention':cross,'FiLM':arm in ('E','G'),'group_gates':arm=='G',
            'pooled_gates':arm=='D','iBAM_from_selected_predictor':cross,
            'ligand_encoder_bond_maps':ligand,'both_molecular_inputs':protein and ligand}


def retained_roles(selected):
    """Two validation-selected roles; reuse the ensemble if both select it."""
    minimum=min(selected['arms'][arm]['mean_validation_mse'] for arm in ('E','F','G'))
    attention=next(arm for arm in ('E','F','G') if abs(selected['arms'][arm]['mean_validation_mse']-minimum)<=1e-12)
    return {'BINDRA':selected['winner'],'BINDRA-iBAM':attention}


def _evidence_current(path):
    value=read(path)
    if not value or value.get('complete') is not True or value.get('verifier_sha256')!=sha256(__file__):return False
    for name,digest in value.get('artifact_sha256',{}).items():
        if not Path(name).is_file() or sha256(name)!=digest:return False
    return bool(value.get('artifact_sha256'))


def framing(root):
    from .followup_confirmation import decision,directory
    if policy(root) is None:raise ValueError('winner publication amendment is required')
    selected=decision(root);arm=selected['winner'] if selected else None
    roles=retained_roles(selected) if selected else {}
    alignment=read(Path(root)/'case_study_alignment_review.json',{})
    aligned=bool(selected and alignment.get('status')=='passed' and alignment.get('reviewer')
                 and alignment.get('reviewed_at') and alignment.get('notes') and alignment.get('evidence')
                 and alignment.get('verified_model_roles')==roles
                 and alignment.get('validation_selection_sha256')==sha256(directory(root)/'selection.json'))
    if aligned:
        aligned=all(Path(item['path']).is_file() and sha256(item['path'])==item.get('sha256') for item in alignment['evidence'])
    result={'schema':'bindra-selected-winner-framing-v1',
            'validation_confirmation_required':True,
            'state':'winner_selected' if selected else 'pending_three_seed_validation',
            'selected_validation_arm':arm,'primary_model_name':'BINDRA',
            'retained_model_roles':roles,'selected_attention_arm':roles.get('BINDRA-iBAM'),
            'selected_capabilities':capabilities(arm) if arm else None,
            'primary_metric':'Davis DTA MSE; CI and other metrics secondary',
            'test_based_architecture_selection':False,'historical_model_preserved':True,
            'historical_cases_transferred_to_new_model':False,
            'case_study_alignment_required':bool(selected),'case_study_alignment_complete':aligned if selected else None,
            'manuscript_plan':'docs/manuscript/WINNER_DRIVEN_FRAMING.md',
            'next_priorities':['Complete all three-seed validation comparisons and freeze the decision',
                'Independently verify selected checkpoints and validation provenance',
                'Run the selected BINDRA architecture first in full-pool refits and cold comparisons',
                'Independently re-infer predictions and recompute test metrics after each protocol',
                'Refactor diagram, methods, tables, captions and claims around the actual selected architecture',
                'Retain the best E/F/G ensemble and its model-specific iBAM/fishing case studies',
                'Reassess model-specific cases or explicitly separate historical supporting experiments',
                'Deep-audit final exports and complete manuscript/supplement review'],
            'conditional_evidence_gaps':([] if not selected else [
                'Selected BINDRA checkpoints, prediction order, ensemble arithmetic and metrics require verified exports',
                'Every figure and case must identify the model that generated it',
                'Retained BINDRA-iBAM evidence must identify its own attention-ensemble checkpoints',
                'iBAM claims require actual cross-attention in the selected predictor',
                'Historical generator features and samples cannot be relabeled as selected-model conditioning',
                'Selected architecture diagram and narrative require final-size review']), 'at':timestamp()}
    write_json(Path(root)/'framing_status.json',result)
    return result


def ordered_arms(root,dataset,protocol,arms):
    from .followup_confirmation import decision
    if policy(root) is None:raise ValueError('winner publication amendment is required')
    selected=decision(root);values=list(arms)
    if dataset!='davis' or selected is None:return values
    preferred=list(dict.fromkeys(retained_roles(selected).values()))
    if protocol!='warm':
        values+= [arm for arm in preferred if arm not in values]
    return [arm for arm in preferred if arm in values]+[arm for arm in values if arm not in preferred]


def bf16_ulp(values):
    """Larger adjacent BF16 spacing, including powers of two and subnormals."""
    magnitude=np.maximum(np.abs(np.asarray(values,float)),np.exp2(-126.))
    return np.exp2(np.floor(np.log2(magnitude))-7.)


def agreement(actual,expected):
    actual=np.asarray(actual,float);expected=np.asarray(expected,float)
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('prediction shape or finite-value check failed')
    difference=np.abs(actual-expected);allowance=np.maximum(bf16_ulp(actual),bf16_ulp(expected))
    return {'passed':bool(np.all(difference<=np.nextafter(allowance,np.inf))),
            'max_absolute_difference':float(difference.max(initial=0)),
            'max_output_ULPs':float(np.max(difference/allowance,initial=0)),
            'bitwise_equal':bool(np.array_equal(actual,expected)),
            'criterion':'at most one BF16 output ULP; numerical agreement, not bitwise reproduction'}


def verify_export(frame,export,summary,seeds):
    """Recompute arithmetic/metrics against authoritative ordered test rows."""
    from .protocol import regression_metrics
    if (len(export)!=len(frame) or export.pair_id.astype(str).duplicated().any()
        or export.pair_id.astype(str).tolist()!=frame.pair_id.astype(str).tolist()):
        raise ValueError('frozen prediction pair ordering/identity mismatch')
    if not export.scale.eq('pKd').all() or not np.array_equal(export.label.to_numpy(),frame.label.to_numpy()):
        raise ValueError('prediction scale or reference labels mismatch')
    if tuple(summary.get('seeds',[]))!=tuple(seeds):raise ValueError('ensemble seed identities mismatch')
    members=export[[f'prediction_seed_{seed}' for seed in seeds]].to_numpy(float).T
    predicted=export.predicted.to_numpy(float)
    if not np.isfinite(members).all() or not np.isfinite(predicted).all():raise ValueError('nonfinite frozen predictions')
    if not np.allclose(predicted,members.mean(0),atol=1e-12,rtol=0):raise ValueError('ensemble arithmetic mismatch')
    if not np.allclose(export.member_SD.to_numpy(),members.std(0,ddof=1),atol=1e-12,rtol=0):
        raise ValueError('member disagreement arithmetic mismatch')
    metric=regression_metrics(frame.label.to_numpy(),predicted,scale='pKd',threshold=7.)
    # Basic errors also receive an implementation-independent NumPy check.
    residual=predicted-frame.label.to_numpy()
    direct={'mse':float(np.mean(residual**2)),'rmse':float(np.sqrt(np.mean(residual**2))),
            'mae':float(np.mean(np.abs(residual)))}
    recorded=summary['ensemble_metrics']
    for name in METRICS:
        actual=metric[name];expected=recorded.get(name)
        if expected is None and (actual is None or not np.isfinite(actual)):continue
        if actual is None or expected is None or not np.isclose(actual,expected,atol=1e-10,rtol=0,equal_nan=True):
            raise ValueError('reported metric differs from frozen predictions: '+name)
    for name,value in direct.items():
        if not np.isclose(value,recorded[name],atol=1e-12,rtol=0):raise ValueError('independent error recomputation failed')
    return {'rows':len(frame),'scale':'pKd','seeds':list(seeds),'ensemble_metrics':metric,
            'direct_error_metrics':direct,'prediction_order_verified':True,'ensemble_arithmetic_verified':True}


def audit(root,store,device,*,protocol=None,arm=None):
    """Run serially in the study worker, before refits and after each evaluation."""
    if policy(root) is None:return None
    import pandas as pd
    from .followup_confirmation import verify_completed,directory,SEEDS,ARMS
    from .followup_study import frames,require_checkpoint_contract
    from .followup_training import load_predictor,predict
    root=Path(root);selected=verify_completed(root);roles=retained_roles(selected)
    winner=arm or selected['winner']
    if winner not in roles.values():raise ValueError('audited arm is not a frozen retained model')
    phase=('attention_' if winner!=selected['winner'] else '')+('validation' if protocol is None else protocol)
    folder=root/'winner_verification'/phase;folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'complete.json'
    if _evidence_current(complete):return read(complete)
    data,split=frames(root,'davis',protocol or 'warm')
    validation=protocol is None
    frame=data[data.partition==('val' if validation else 'test')].copy()
    paths=[directory(root)/name for name in ('selection.json','manifest.json','results.csv','checkpoint_records.json')]
    paths+=[root/'winner_publication_amendment.json',
           root/'data/davis'/(protocol or 'warm')/'manifest.json']
    preservation=policy(root).get('historical_case_preservation')
    if preservation:
        inventory=Path(preservation['path'])
        if not inventory.is_file() or sha256(inventory)!=preservation['sha256']:
            raise ValueError('historical case preservation inventory changed')
        paths.append(inventory)
        for name,digest in read(inventory)['artifact_sha256'].items():
            if not Path(name).is_file() or sha256(name)!=digest:
                raise ValueError('retained historical case evidence changed: '+name)
            paths.append(Path(name))
    records=read(directory(root)/'checkpoint_records.json')
    if {(row['arm'],row['seed']) for row in records}!={(arm,seed) for arm in ARMS for seed in SEEDS}:
        raise ValueError('validation provenance has missing or duplicated arm/seed records')
    if validation:
        import torch
        for row in records:
            checkpoint=Path(row['checkpoint'])
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
            identity=require_checkpoint_contract(saved,data[data.partition=='train'],data[data.partition=='val'],split['scale'],store)
            if read(checkpoint.with_name('manifest.json'))!=identity:raise ValueError('checkpoint and validation manifest identity differ')
            for name,digest in identity.get('implementation_sha256',{}).items():
                if not Path(name).is_file() or sha256(name)!=digest:raise ValueError('trained model implementation changed')
            source=read(checkpoint.with_name('complete.json'))
            target=selected['arms'][row['arm']]['member_validation_mse'][SEEDS.index(row['seed'])]
            if identity['model_config']['arm']!=row['arm'] or identity['fit_config']['seed']!=row['seed']:
                raise ValueError('validation record arm/seed differs from actual checkpoint')
            history=[item['validation_mse'] for item in saved['history']]
            if (not np.isclose(source['best_validation_mse'],target,atol=1e-12,rtol=0)
                or not np.isclose(saved['best'],target,atol=1e-12,rtol=0)
                or not np.isclose(min(history),target,atol=1e-12,rtol=0)
                or saved['epoch']!=source['best_epoch']):
                raise ValueError('validation selection differs from checkpoint/history evidence')
            paths.extend([checkpoint,checkpoint.with_name('complete.json'),checkpoint.with_name('manifest.json')])
            del saved
    frozen=None;result={}
    if not validation:
        base=root/'experiments/davis'/protocol/winner
        frozen=pd.read_parquet(base/'ensemble_predictions.parquet')
        summary=read(base/'summary.json')
        if summary.get('test_predictions_sha256')!=sha256(base/'ensemble_predictions.parquet'):
            raise ValueError('frozen prediction summary checksum mismatch')
        result=verify_export(frame,frozen,summary,SEEDS)
        paths.extend([base/'ensemble_predictions.parquet',base/'summary.json'])
    checks=[]
    for index,seed in enumerate(SEEDS):
        checkpoint=(Path(next(row['checkpoint'] for row in records if row['arm']==winner and row['seed']==seed))
                    if validation else root/'experiments/davis'/protocol/winner/f'seed-{seed}'/'best.pt')
        model,saved=load_predictor(checkpoint,device)
        canonical=not validation and protocol=='warm'
        identity=require_checkpoint_contract(saved,data[data.full_train] if canonical else data[data.partition=='train'],
                     None if canonical else data[data.partition=='val'],split['scale'],store)
        if read(checkpoint.with_name('manifest.json'))!=identity:raise ValueError('checkpoint and inference manifest identity differ')
        for name,digest in identity.get('implementation_sha256',{}).items():
            if not Path(name).is_file() or sha256(name)!=digest:raise ValueError('trained model implementation changed')
        if identity['model_config']['arm']!=winner or identity['fit_config']['seed']!=seed:
            raise ValueError('selected model checkpoint arm/seed mismatch')
        if identity['fit_config'].get('ranking_weight',0)!=0:raise ValueError('unexpected selected-model loss')
        if canonical and identity['fit_config']['fixed_epochs']!=selected['arms'][winner]['refit_epochs']:
            raise ValueError('selected-model refit duration differs from frozen validation decision')
        paths.extend([checkpoint,checkpoint.with_name('manifest.json'),checkpoint.with_name('complete.json')])
        profile=read(checkpoint.with_name('memory_profile.json'),{'physical_batch':32})
        if checkpoint.with_name('memory_profile.json').exists():paths.append(checkpoint.with_name('memory_profile.json'))
        values=predict(model,store,frame,device=device,batch_size=profile['physical_batch'])
        check={'seed':seed,'checkpoint_sha256':sha256(checkpoint),'model_config':identity['model_config'],
               'inference_device':str(device),'physical_batch':profile['physical_batch']}
        if validation:
            measured=float(np.mean((values-frame.label.to_numpy())**2))
            expected=selected['arms'][winner]['member_validation_mse'][index]
            step=bf16_ulp(values)
            envelope=float(np.mean(2*np.abs(values-frame.label.to_numpy())*step+step**2))
            check.update(recomputed_mse=measured,recorded_mse=expected,mse_quantization_envelope=envelope,
                         passed=abs(measured-expected)<=envelope+1e-10,
                         interpretation='MSE consistency within a one-BF16-output-ULP envelope; old pair-level validation predictions were not exported')
        else:
            check.update(agreement(values,frozen[f'prediction_seed_{seed}'].to_numpy()))
        if index==0:
            subset=frame.head(min(64,len(frame)))
            reverse=predict(model,store,subset.iloc[::-1],device=device,batch_size=profile['physical_batch'])[::-1]
            order_check=agreement(reverse,values[:len(subset)])
            check['reversed_input_order_check']=order_check
            check['passed']=check['passed'] and order_check['passed']
        export=frame[['pair_id','label']].copy();export['fresh_prediction']=values
        destination=folder/f'seed-{seed}-fresh-predictions.parquet';export.to_parquet(destination,index=False);paths.append(destination)
        checks.append(check);del model,saved
        write_json(folder/'progress.json',{'phase':phase,'winner':winner,'verified_members':index+1,'members':3,'at':timestamp()})
    result.update(complete=all(row['passed'] for row in checks),phase=phase,winner=winner,
                  selection_uses_test_labels=False,member_checks=checks,verifier_sha256=sha256(__file__),
                  artifact_sha256={str(path):sha256(path) for path in paths},at=timestamp())
    write_json(complete if result['complete'] else folder/'failed.json',result)
    if not result['complete']:raise ValueError('selected BINDRA prediction recheck failed; inspect winner_verification/'+phase)
    return result


def audit_retained(root,store,device,*,protocol=None):
    from .followup_confirmation import decision
    if policy(root) is None:return None
    roles=retained_roles(decision(root,required=True))
    reports={arm:audit(root,store,device,protocol=protocol,arm=arm) for arm in dict.fromkeys(roles.values())}
    return {'complete':all(value['complete'] for value in reports.values()),'roles':roles,
            'audited_architectures':list(reports),'reports':reports}


def verification_status(root,protocols):
    from .followup_confirmation import decision
    if policy(root) is None:return {'required':False,'complete':True,'pending':[]}
    pending=[];selected=decision(root)
    if selected is None:pending.append('three-seed validation decision')
    phases=['validation',*protocols]
    if selected and len(set(retained_roles(selected).values()))>1:phases+=[f'attention_{name}' for name in ['validation',*protocols]]
    for phase in phases:
        if not _evidence_current(Path(root)/'winner_verification'/phase/'complete.json'):pending.append(phase)
    return {'required':True,'complete':not pending,'pending':pending,
            'selected_arm':selected['winner'] if selected else None}


def render_architecture(root,selected,*,attention=False):
    """Primary figure follows actual modules; historical overview is untouched."""
    from .figures import style,save,plt
    from matplotlib.patches import FancyBboxPatch
    import torch
    from .followup_models import FollowupModel,FollowupModelConfig
    root=Path(root);arm=retained_roles(selected)['BINDRA-iBAM'] if attention else selected['winner'];cap=capabilities(arm)
    name='BINDRA-iBAM' if attention else 'BINDRA'
    contract_name='selected_attention_architecture_contract' if attention else 'selected_architecture_contract'
    choice=read(root/'experiments/davis/warm/selection.json')['arms'][arm]
    with torch.random.fork_rng(devices=[]):
        model=FollowupModel(FollowupModelConfig(arm=arm,dropout=choice['dropout']))
        report=model.parameter_report()
        head=[module.out_features for module in model.score if isinstance(module,torch.nn.Linear)]
    paths=[root/'experiments/davis/warm/validation_confirmation/selection.json',root/'winner_publication_amendment.json']
    write_json(root/(contract_name+'.json'),{**cap,**report,'model_name':name,'regression_widths':head})
    style();fig,ax=plt.subplots(figsize=(7.1,4.9));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,color='#DCEAF4'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor=color,edgecolor='#52616B',lw=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,linespacing=1.3)
    ax.text(.5,1.02,name,ha='center',fontsize=16,weight='bold')
    ax.text(.5,.955,'Binding INference Design Retrieval and Attention',ha='center',fontsize=9)
    if cap['uses_protein']:box(.025,.70,.43,.16,'Protein sequence\nFrozen ESM-C 600M\nResidue adapter: 1,152 → 192')
    if cap['uses_ligand']:box(.545,.70,.43,.16,'Ligand graph + knowledge tokens\nFrozen five-epoch LiGhT\nToken/global adapters: 96 → 192')
    flow=('FiLM → cross-attention → pooling' if cap['FiLM'] else 'Cross-attention → pooling') if cap['cross_attention'] else 'Masked pooling → concatenate'
    if arm=='A':flow='Masked protein pooling'
    if arm=='B':flow='Masked ligand pooling + global readouts'
    if cap['pooled_gates']:flow+='\nLearned protein/ligand gates'
    if cap['group_gates']:flow+='\nLearned interaction/global/protein gates'
    box(.16,.43,.68,.16,flow,'#FBE8CD')
    for x,enabled in ((.24,cap['uses_protein']),(.76,cap['uses_ligand'])):
        if enabled:ax.annotate('',xy=(.5,.60),xytext=(x,.69),arrowprops={'arrowstyle':'->','color':'#52616B'})
    head_text=' → '.join(str(x) for x in [model.config.pair_blocks*192,*head])
    box(.16,.19,.68,.14,'Regression: '+head_text+'\nThree independent seeds → mean pKd','#E1F0E7')
    ax.annotate('',xy=(.5,.34),xytext=(.5,.42),arrowprops={'arrowstyle':'->','color':'#52616B'})
    if cap['cross_attention']:
        for xs,text,x in (([.24,.085,.085,.15],'Protein\nbypass',.055),([.76,.915,.915,.85],'Ligand\nglobals',.945)):
            ax.plot(xs[:-1],[.69,.65,.26],color='#52616B',ls='--',lw=.8)
            ax.annotate('',xy=(xs[-1],.26),xytext=(xs[-2],.26),arrowprops={'arrowstyle':'->','color':'#52616B','lw':.8})
            ax.text(x,.465,text,ha='center',va='center',rotation=90,fontsize=8)
    ax.text(.5,.09,f"Selected arm {arm} | {report['trainable_parameters']:,} trainable parameters/member",ha='center',fontsize=9)
    ax.text(.5,.025,'Historical explanation/generator studies retain their original model provenance.',ha='center',fontsize=8)
    save(fig,root/('figures/bindra_ibam_architecture' if attention else 'figures/bindra_selected_architecture'),paths+[root/(contract_name+'.json')],
         name+' is selected by three-seed mean validation MSE'+(' within E/F/G' if attention else ' across all eight architectures')+'. '+DESCRIPTIONS[arm]+'. '
         'Original encoders remain frozen; only downstream modules are trained. Prediction averaging is in pKd space. '
         'No modules or interaction maps absent from the selected predictor are implied. Historical model artifacts remain separate.')


def write_manuscript(root):
    import pandas as pd
    from .followup_confirmation import decision
    root=Path(root);selected=decision(root)
    if selected is None:return
    arm=selected['winner'];cap=capabilities(arm);roles=retained_roles(selected);attention_arm=roles['BINDRA-iBAM']
    render_architecture(root,selected)
    if attention_arm!=arm:render_architecture(root,selected,attention=True)
    from .followup_confirmation import directory,SEEDS
    validation_sources=read(directory(root)/'checkpoint_records.json',[])
    retention={}
    for role,retained_arm in roles.items():
        members=[]
        for seed in SEEDS:
            path=root/'experiments/davis/warm'/retained_arm/f'seed-{seed}'/'best.pt'
            members.append({'seed':seed,'path':str(path),'sha256':sha256(path) if path.is_file() else None})
        retention[role]={'arm':retained_arm,'capabilities':capabilities(retained_arm),
                         'validation_sources':[row for row in validation_sources if row['arm']==retained_arm],
                         'expected_final_members':members,'all_final_members_available':all(row['sha256'] for row in members)}
    write_json(root/'retained_models.json',{'roles':retention,'same_ensemble_for_both_roles':arm==attention_arm,
               'validation_selection_sha256':sha256(directory(root)/'selection.json'),
               'historical_case_studies_preserved':True,'at':timestamp()})
    rows=[];attention_rows=[]
    from .followup_scope import effective_execution
    for protocol in effective_execution(root)['protocols']:
        for role,retained_arm in roles.items():
            path=root/'experiments/davis'/protocol/retained_arm/'summary.json';summary=read(path)
            if summary:
                metric=summary['ensemble_metrics']
                target=rows if role=='BINDRA' else attention_rows
                target.append({'model':role,'arm':retained_arm,'protocol':protocol,'n_test':metric['n'],'scale':metric['scale'],
                               **{name:metric[name] for name in METRICS}})
    columns=['model','arm','protocol','n_test','scale',*METRICS]
    pd.DataFrame(rows,columns=columns).to_csv(root/'primary_bindra_results.csv',index=False)
    pd.DataFrame(attention_rows,columns=columns).to_csv(root/'retained_attention_results.csv',index=False)
    # This is an explicit preservation/alignment queue, never a fabricated claim
    # that historical maps came from newly refitted controlled checkpoints.
    study=read(root/'study.json',{})
    predecessor=Path(study.get('predecessor','runs/manuscript/20261017/ensemble-case-studies'))
    write_json(root/'case_study_model_roles.json',{
        'validation_selection_sha256':sha256(directory(root)/'selection.json'),
        'roles':roles,'retained_attention_model':retention['BINDRA-iBAM'],
        'historical_case_root':str(predecessor),'historical_artifacts_preserved_in_place':True,
        'historical_model_can_be_relabelled_as_new_model':False,
        'retained_attention_case_coverage':['FAK1-P4N (6YOJ)','prespecified 30-complex/10-group structural panel',
                                        'iBAM direction/head/member and sensitivity controls','ligand bond maps','fishing/known-analog retrieval'],
        'selected_model_case_alignment':'PENDING: export/reassess model-specific evidence or explicitly identify historical-only evidence',
        'generator_and_docking':'Preserve historical conditioning checkpoints and sample identities; do not transfer to a new ensemble',
        'at':timestamp()})
    lines=['# BINDRA manuscript: selected-architecture draft','',
           'Working title: BINDRA: architecture selection and generalization for binding-affinity prediction.','',
           'DTA performance is primary. Architecture is selected using mean validation MSE over three training seeds, with test outcomes reserved for evaluation.',
           '',f"BINDRA uses **{DESCRIPTIONS[arm]}** (internal arm `{arm}`). Both original encoders remain frozen where used. The predictor is an equal-weight three-model pKd ensemble.",
           '',f"Selected validation MSE: {selected['arms'][arm]['mean_validation_mse']:.5f}; seed SD: {selected['arms'][arm]['validation_mse_seed_SD']:.5f}. This is validation selection evidence, not a final test result.",
           '',f"The retained **BINDRA-iBAM** attention variant is arm `{attention_arm}`, selected by the same three-seed validation criterion within E/F/G. Its case studies and maps remain version-specific. "+('It is the same ensemble as the primary predictor.' if arm==attention_arm else 'It is a separate retained ensemble from the primary predictor.'),
           '', '## Results structure','',
           '1. Data, exposure history, frozen splits and validation-selection chronology.',
           '2. Controlled architecture comparison and the selected BINDRA model; retain every arm and unsuccessful result.',
           '3. Final Davis test metrics, individual seeds, prediction ensemble and dependency-aware uncertainty.',
           '4. Cold-drug/protein generalization and eligible calibration; do not infer unmeasured cold-both/scaffold performance.',
           '5. Protocol-qualified literature context and model/resource differences.',
           '6. Retained BINDRA-iBAM interpretation and fishing, with model-specific checkpoint attribution; historical generation/docking as explicitly versioned supporting studies.',
           '7. Limitations, failure modes and reproducibility.','', '## Capability boundaries','']
    if cap['cross_attention']:lines.append('Selected-model iBAM claims require this model\'s own exported cross-attention maps and structural/sensitivity checks.')
    else:lines.append('The primary predictor has no protein-ligand cross-attention. Its explanations cannot be called cross-attention iBAMs. New iBAMs belong to the retained BINDRA-iBAM ensemble; historical maps retain their original checkpoint attribution. Use measured pooling/gradient/perturbation analyses for the primary predictor.')
    if not cap['both_molecular_inputs']:lines.append('The selected architecture omits one molecular input. Report this as a dataset/shortcut limitation; do not claim joint protein-ligand discrimination or target-conditioned capabilities absent from the predictor.')
    lines.extend(['','The independently trained generator retains historical affinity-conditioning features. Neither its samples nor its docking scores are evidence for a newly selected conditioning model.',
                  'The historical adapted-encoder ensemble and its original metrics remain a distinct reference. Do not rename its 0.19841 test MSE as the selected architecture\'s result.',
                  '', '## Current selected-model test results',''])
    if not rows:lines.append('NOT EVALUATED: final selected-model test predictions are not yet available.')
    else:
        lines.extend(['| Protocol | Test n | MSE (pKd²) | CI |','|---|---:|---:|---:|'])
        for row in rows:lines.append(f"| {row['protocol']} | {row['n_test']} | {row['mse']:.5f} | {row['concordance_index']:.5f} |")
    lines.extend(['','## Retained BINDRA-iBAM test results',''])
    if arm==attention_arm:lines.append('Same ensemble and results as the primary predictor; do not present these as an independent model replication.')
    elif not attention_rows:lines.append('NOT EVALUATED: retained attention-ensemble final test predictions are not yet available.')
    else:
        lines.extend(['| Protocol | Test n | MSE (pKd²) | CI |','|---|---:|---:|---:|'])
        for row in attention_rows:lines.append(f"| {row['protocol']} | {row['n_test']} | {row['mse']:.5f} | {row['concordance_index']:.5f} |")
    lines.extend(['','Preserve the FAK1–P4N case, structural panel, bond maps and fishing results. Each case must name the exact generating ensemble; selected BINDRA-iBAM case alignment remains pending until its own evidence has been checked.',
                  '', 'This is a data-linked draft. Final prose, source citations, figure reviews, model-alignment review and post-selection verification remain submission gates.',''])
    (root/'BINDRA_MANUSCRIPT_DRAFT.md').write_text('\n'.join(lines),encoding='utf-8')
