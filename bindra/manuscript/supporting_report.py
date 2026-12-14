"""Aggregate supporting outcomes without substituting them for DTA accuracy."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.figures import style,save,plt,COLORS
from bindra.manuscript.protocol import SEEDS

ARMS=('structured','global','uniform','shuffled','seed_only','target_shuffled')

def generator_report(root):
    root=Path(root);records=[];sources=[];pending=[]
    for arm in ARMS:
        for seed in SEEDS:
            path=root/'generator'/arm/f'seed-{seed}'/'evaluation.json'
            if not path.exists():pending.append(f'generator/{arm}/{seed}');continue
            report=json.loads(path.read_text());sources.append(path)
            for query in report['queries']:
                records.append({**query,'arm':arm,'seed':seed,
                    'analog_recovery_fraction':query['measured_analog_recovered']/query['measured_analogs_available'] if query['measured_analogs_available'] else None})
    if not records:return {'pending':pending,'complete':False}
    frame=pd.DataFrame(records);data_path=root/'generator'/'query_metrics.csv';frame.to_csv(data_path,index=False)
    expected=set(frame[frame.arm=='structured']['query'])
    if not pending:
        for (arm,seed),group in frame.groupby(['arm','seed']):
            if set(group['query'])!=expected or not (group.n_samples==100).all():raise ValueError('generator arms have unmatched query/sample budgets')
        metrics=[('raw_validity','Raw validity'),('uniqueness','Uniqueness among valid draws'),
            ('novelty_vs_generator_training','Novelty vs. generator training'),('scaffold_retention_over_all_samples','Scaffold retention / all draws'),
            ('internal_diversity','Internal diversity (1 − Tanimoto)'),('analog_recovery_fraction','Measured analog recovery')]
        style();fig,axes=plt.subplots(3,2,figsize=(7.1,7.5),layout='constrained')
        summary=[]
        for ax,(metric,label) in zip(axes.flat,metrics):
            means=[];errors=[]
            for arm in ARMS:
                values=frame[frame.arm==arm].groupby('seed')[metric].mean().dropna()
                means.append(values.mean() if len(values) else np.nan)
                errors.append(values.std(ddof=1) if len(values)>1 else np.nan)
                summary.append({'arm':arm,'metric':metric,'seed_mean':means[-1],'seed_SD':errors[-1],'n_defined_seeds':len(values),'n_queries':len(expected),'draws_per_query':100})
            ax.bar(np.arange(len(ARMS)),means,yerr=errors,color=COLORS,capsize=2,width=.7)
            ax.set(xticks=np.arange(len(ARMS)),xticklabels=[x.replace('_','\n') for x in ARMS],ylabel=label,ylim=(0,1.05))
            ax.tick_params(axis='x',labelsize=7)
        fig.suptitle(f'Generator controls | {len(expected)} queries × 100 draws, 3 training seeds',fontsize=10)
        summary_path=root/'generator'/'summary.csv';pd.DataFrame(summary).to_csv(summary_path,index=False)
        save(fig,root/'figures'/'generator_controls',[data_path,summary_path],
            'Independent generator controls: seed mean ± seed SD. Undefined diversity/novelty with no valid molecules stays missing. Recovery uses measured held-out analogs; affinity predictions are not measurements.')
    return {'pending':pending,'complete':not pending,'query_metrics':str(data_path)}

def structural_report(root):
    root=Path(root);panel_path=root/'structures'/'panel.json'
    if not panel_path.exists():return {'complete':False,'pending':['crystal panel']}
    panel=json.loads(panel_path.read_text());records=[];pending=[]
    summary_path=root/'structures'/'summary.json'
    exclusions=json.loads(summary_path.read_text()).get('exclusions',[]) if summary_path.exists() else []
    excluded={case['pdb_id'] for case in exclusions}
    for case in panel['complexes']:
        path=root/'structures'/case['pdb_id']/'validation.json'
        if not path.exists():
            if case['pdb_id'] not in excluded:pending.append(case['pdb_id'])
            continue
        report=json.loads(path.read_text());entry=report['4.0']
        def median(values):
            finite=[x for x in values if x is not None]
            return float(np.median(finite)) if finite else None
        records.append({**case,**{key:entry.get(key) for key in ('residue_ap','residue_uniform_ap','pair_l2p_ap','pair_p2l_ap','pair_uniform_ap','top10_enrichment','ligand_atom_contact_ap','resolved_residues','contact_residues')},
            'permutation_residue_median_AP':median(entry['permuted_residue_ap']),
            'permutation_pair_median_AP':median(entry['permuted_pair_ap']),
            'gradient_residue_ap':report['sensitivity']['gradient_residue_ap_4A']})
    if not records:return {'complete':not pending,'pending':pending,'exclusions':exclusions,'n_scored':0}
    frame=pd.DataFrame(records);data_path=root/'structures'/'panel_metrics.csv';frame.to_csv(data_path,index=False)
    if not pending:
        style();fig,axes=plt.subplots(1,3,figsize=(7.1,2.7),layout='constrained')
        for ax,column,label in zip(axes,('residue_ap','pair_l2p_ap','pair_p2l_ap'),('Residue L→P','Residue–atom L→P','Residue–atom P→L')):
            control='residue_uniform_ap' if column=='residue_ap' else 'pair_uniform_ap'
            ax.scatter(frame[control],frame[column],s=20,color=COLORS[0],alpha=.7)
            # Show target means separately, because complexes within a target are dependent.
            groups=frame.groupby('target')[[control,column]].mean()
            ax.scatter(groups[control],groups[column],marker='x',s=30,color=COLORS[1],label='Target mean')
            ax.plot([0,1],[0,1],color='grey',ls='--',lw=.7)
            ax.set(xlabel='Uniform AP (contact prevalence)',ylabel='Model contact AP',title=label,xlim=(0,1),ylim=(0,1))
        axes[-1].legend(frameon=False,fontsize=7)
        fig.suptitle(f'Crystal agreement at 4 Å | n={len(frame)} complexes, {frame.target.nunique()} target groups',fontsize=9)
        save(fig,root/'figures'/'crystal_panel_agreement',[data_path,panel_path],
            'Complexes and UniProt-group means; AP above uniform shows structural agreement, not a causal binding mechanism. Threshold sensitivities and permutation controls are supplied numerically.')
    return {'complete':not pending,'pending':pending,'n_scored':len(frame),'n_target_groups':frame.target.nunique(),'exclusions':exclusions}

def supporting_report(root):
    if (Path(root)/'ensemble.json').exists():
        from bindra.manuscript.ensemble_results import generator_results,structural_results
        root=Path(root)
        fishing=root/'fishing/summary.json'
        status={'generator':generator_results(root),'structures':structural_results(root),
            'fishing':{'status':'complete',**json.loads(fishing.read_text())} if fishing.exists() else {'status':'pending'},
            'companion':{'complete':True,'applicable':False,'reason':'user fixed existing Davis ensemble; additional affinity training excluded'}}
        write_json(root/'supporting_status.json',status)
        return status
    root=Path(root);status={'generator':generator_report(root),'structures':structural_report(root)}
    fishing=root/'fishing'/'case_study.json'
    status['fishing']=json.loads(fishing.read_text()) if fishing.exists() else {'status':'pending'}
    companion=[]
    for seed in SEEDS:
        path=root/f'cold_drug-companion-{seed}'/'heldout_test.json'
        if path.exists():companion.append({'seed':seed,'path':str(path),'metrics':json.loads(path.read_text())})
    status['companion']={'n_final_seeds_scored':len(companion),'results':companion,'complete':len(companion)==3}
    write_json(root/'supporting_status.json',status)
    return status
