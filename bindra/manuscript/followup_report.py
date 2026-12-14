"""Executed-results-only follow-up tables, uncertainty plots and acceptance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json,timestamp


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def _protocol_integrity(folder,frame):
    complete=read(folder/'complete.json');selection=read(folder/'selection.json')
    if not complete:return 'evaluation completion marker missing'
    if not selection:return 'validation selection missing'
    if complete.get('results_sha256') and sha256(folder/'results.csv')!=complete['results_sha256']:return 'frozen result table integrity failed'
    if complete.get('selection_sha256') and sha256(folder/'selection.json')!=complete['selection_sha256']:return 'frozen validation selection integrity failed'
    if set(frame.arm)!=set(selection.get('final_arms',[])) or set(complete.get('arms',[]))!=set(selection.get('final_arms',[])):
        return 'completed arm set differs from validation selection'
    for arm in frame.arm:
        summary=read(folder/arm/'summary.json',{});prediction=folder/arm/'ensemble_predictions.parquet'
        if complete.get('summary_sha256',{}).get(arm) and sha256(folder/arm/'summary.json')!=complete['summary_sha256'][arm]:return f'frozen summary integrity failed: {arm}'
        if not prediction.is_file() or sha256(prediction)!=summary.get('test_predictions_sha256'):
            return f'frozen prediction integrity failed: {arm}'
    return None


def _design_figure(root):
    """Architecture/protocol schematic from audited configuration, not results."""
    audit=read(root/'audit/complete.json',{})
    if not audit.get('followup_trainable_parameters'):return
    from bindra.manuscript.figures import style,save,plt
    from matplotlib.patches import FancyBboxPatch
    parameters=audit['followup_trainable_parameters']
    from .followup_scope import effective_datasets
    scale_label='pKd' if effective_datasets(root)==('davis',) else 'pKd or KIBA score'
    pd.DataFrame([{'arm':arm,**value} for arm,value in parameters.items()]).to_csv(root/'architecture_parameters.csv',index=False)
    descriptions={'A':'Protein only','B':'Ligand only','C':'Pooled concatenation','D':'Gated pooled fusion',
        'E':'FiLM + bidirectional attention','F':'E with FiLM disabled','G':'E + three readout gates','C-matched':'Capacity-matched concatenation'}
    style();fig,(ax,table_ax)=plt.subplots(2,1,figsize=(7.1,4.9),gridspec_kw={'height_ratios':[1.12,1]},layout='constrained')
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');table_ax.axis('off')
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',facecolor=color,edgecolor='#52616B',lw=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,linespacing=1.35)
    box(.015,.57,.255,.28,'Original ESM-C 600M\nFrozen residue features\n1,152 dimensions','#DCEAF4')
    box(.015,.12,.255,.29,'Five-epoch LiGhT\nFrozen bond/atom tokens\n96 dimensions + globals','#DCEAF4')
    box(.365,.29,.28,.46,'Trainable BINDRA\n192-d adapters\nFiLM / attention / pooling\nGlobal bypass features','#FBE8CD')
    box(.755,.29,.23,.46,f'Regression head\n256 hidden units\n{scale_label}\n3 seeds → mean','#E1F0E7')
    for y in (.71,.26):ax.annotate('',xy=(.36,.52),xytext=(.28,y),arrowprops={'arrowstyle':'->','color':'#52616B','lw':1.2})
    ax.annotate('',xy=(.75,.52),xytext=(.655,.52),arrowprops={'arrowstyle':'->','color':'#52616B','lw':1.2})
    ax.text(0,1,'A  Controlled follow-up: cache frozen encoders; train downstream layers',fontsize=10,weight='bold',va='top')
    ax.text(.365,.14,'Dataset-specific heads and scales\nHistorical adapted ensemble preserved',fontsize=9,va='center')
    table_ax.text(0,1.04,'B  Davis warm-start architecture panel',fontsize=10,weight='bold',va='bottom')
    rows=[[arm,descriptions[arm],f"{parameters[arm]['trainable_parameters']:,}"] for arm in descriptions]
    table=table_ax.table(cellText=rows,colLabels=['Arm','Fusion / control','Trainable parameters'],cellLoc='left',colLoc='left',
        colWidths=[.15,.57,.28],bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(9)
    for (row,column),cell in table.get_celld().items():
        cell.set_edgecolor('#D5DADF');cell.set_linewidth(.4)
        if row==0:cell.set_facecolor('#E9EEF2');cell.set_text_props(weight='bold')
    save(fig,root/'figures/followup_architecture',[root/'audit/complete.json',root/'architecture_parameters.csv'],
        'Controlled research models initialize from original encoders, then freeze both. The historical ensemble and generator are unchanged. E/G retain six readouts; C-matched matches downstream capacity within 5%. Fixed width 192, two cross-attention layers and eight heads where applicable. Six validation-only configurations per arm; three final seeds. This figure specifies methods and contains no new performance results.')


def _uncertainty_figures(root,data,sources,primary_arm='E',suffix=''):
    from bindra.manuscript.figures import style,save,plt,COLORS
    from matplotlib.ticker import FuncFormatter
    for dataset,part in data[data.arm==primary_arm].groupby('dataset'):
        style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),layout='constrained');plotted=False;used_sources=list(sources)
        for i,row in enumerate(part.itertuples()):
            directory=root/'experiments'/dataset/row.protocol/primary_arm;summary=read(directory/'summary.json',{})
            curve=summary.get('uncertainty',{}).get('risk_coverage',{})
            if not isinstance(curve.get('coverage'),list):continue
            axes[0].plot(curve['coverage'],curve['MSE'],label=row.protocol.replace('_',' '),color=COLORS[i%len(COLORS)])
            pred=pd.read_parquet(directory/'ensemble_predictions.parquet')
            used_sources.append(directory/'ensemble_predictions.parquet')
            # Deterministic bins expose the association without massive,
            # overplotted scatter clouds or performance-selected examples.
            order=np.argsort(pred.member_SD.to_numpy(),kind='stable')
            bins=np.array_split(order,min(10,len(order)))
            axes[1].plot([pred.member_SD.iloc[b].mean() for b in bins],
                [np.abs(pred.predicted.iloc[b]-pred.label.iloc[b]).mean() for b in bins],marker='o',markersize=3,color=COLORS[i%len(COLORS)])
            plotted=True
        if not plotted:plt.close(fig);continue
        unit='KIBA score' if dataset=='kiba' else 'pKd'
        axes[0].set(xlabel='Retained fraction (lowest disagreement first)',ylabel=f'MSE ({unit}²)',xlim=(0,1),ylim=(0,None))
        # Retain the low-coverage failure at full magnitude while making the
        # remaining curve readable; use the same declared scale for both models.
        axes[0].set_yscale('symlog',linthresh=.1,linscale=1)
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{value:g}'))
        axes[0].set_ylabel(f'MSE ({unit}²; symlog scale)')
        axes[1].set(xlabel=f'Mean member SD ({unit})',ylabel=f'Mean absolute error ({unit})',xlim=(0,None),ylim=(0,None))
        axes[0].legend(frameon=False,fontsize=8);fig.suptitle(dataset.title()+' | arm '+primary_arm+' | descriptive ensemble disagreement',fontsize=10)
        counts='; '.join(f'{row.protocol}: n={int(row.n_test):,}' for row in part.itertuples())
        save(fig,root/'figures'/f'{dataset}_uncertainty{suffix}',used_sources,
            'Uncertainty is descriptive unless independently calibrated. Left: prefix MSE after sorting by member SD, with pair-ID tie breaking; symlog y-axis, linear below MSE 0.1 and logarithmic above, with every coverage prefix retained. Large errors among low-disagreement examples remain visible. Right: up to ten deterministic equal-count disagreement bins. No test thresholds or models are selected from these curves. Separate calibration tables report independent 90% split-conformal intervals and distribution-shift limitations. Test pair counts: '+counts+'.')


def report(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);records=[];pending=[];calibration=[]
    from bindra.manuscript.followup_scope import effective_datasets,effective_execution
    execution=effective_execution(root)
    datasets=effective_datasets(root);protocols=execution['protocols']
    from .followup_confirmation import policy,decision,framing_status
    confirmation_required=policy(root) is not None
    confirmed=decision(root) if confirmation_required else None
    framing=framing_status(root)
    primary_arm=confirmed['winner'] if confirmed else 'E'
    from .winner_publication import policy as winner_policy,verification_status,write_manuscript,retained_roles
    general_winner=winner_policy(root) is not None
    attention_arm=retained_roles(confirmed)['BINDRA-iBAM'] if general_winner and confirmed else None
    verification=verification_status(root,protocols) if general_winner else {'required':False,'complete':True,'pending':[]}
    sources=[];individuals=[];performance=[];classical=[]
    for dataset in datasets:
        for protocol in protocols:
            folder=root/'experiments'/dataset/protocol
            if (folder/'results.csv').exists():
                frame=pd.read_csv(folder/'results.csv');records.extend(frame.to_dict('records'));sources.append(folder/'results.csv')
                error=_protocol_integrity(folder,frame)
                if error:pending.append({'dataset':dataset,'protocol':protocol,'state':'NOT EVALUATED','reason':error})
                for arm in frame.arm:
                    summary=read(folder/arm/'summary.json',{})
                    sources.append(folder/arm/'summary.json')
                    for seed,metrics in zip(summary.get('seeds',[]),summary.get('member_metrics',[])):
                        individuals.append({'dataset':dataset,'protocol':protocol,'arm':arm,'seed':seed,
                            **{key:metrics.get(key) for key in ('n','scale','mse','rmse','mae','concordance_index','pearson','spearman','rm2_deepdta','rm2_conventional','average_precision','trapezoidal_pr_auc')}})
                        runtime=read(folder/arm/f'seed-{seed}'/'metrics.json',{}).get('performance',{})
                        performance.append({'dataset':dataset,'protocol':protocol,'arm':arm,'seed':seed,
                            **{key:runtime.get(key) for key in ('full_test_inference_seconds','inference_pairs_per_second','training_seconds','epochs_completed','trainable_parameters')},
                            'profile_peak_bytes':runtime.get('memory_profile',{}).get('peak_memory_bytes')})
                    calibration.append({'dataset':dataset,'protocol':protocol,'arm':arm,'state':summary.get('calibration',{}).get('state','NOT EVALUATED'),
                        'reason':summary.get('calibration',{}).get('reason'),
                        'coverage':summary.get('calibration',{}).get('test_coverage',{}).get('empirical_coverage'),
                        'interval_width':summary.get('calibration',{}).get('test_coverage',{}).get('mean_interval_width')})
            else:pending.append({'dataset':dataset,'protocol':protocol,'state':'NOT EVALUATED',
                'reason':read(folder/'not_evaluated.json',{}).get('reason','training/evaluation pending')})
            control=root/'classical'/dataset/protocol/'results.csv'
            if control.exists():classical.extend(pd.read_csv(control).to_dict('records'));sources.append(control)
    columns=['dataset','protocol','arm','scale','n_test','mse','rmse','mae','concordance_index','pearson','spearman','within_target_macro_CI','rm2_deepdta','rm2_conventional','average_precision','trapezoidal_pr_auc','three_seed_prediction_ensemble']
    pd.DataFrame(records,columns=columns).to_csv(root/'results.csv',index=False)
    individual_columns=['dataset','protocol','arm','seed','n','scale','mse','rmse','mae','concordance_index','pearson','spearman','rm2_deepdta','rm2_conventional','average_precision','trapezoidal_pr_auc']
    pd.DataFrame(individuals,columns=individual_columns).to_csv(root/'individual_model_metrics.csv',index=False)
    pd.DataFrame(performance,columns=['dataset','protocol','arm','seed','full_test_inference_seconds','inference_pairs_per_second','training_seconds','epochs_completed','trainable_parameters','profile_peak_bytes']).to_csv(root/'runtime_performance.csv',index=False)
    pd.DataFrame(classical,columns=columns).to_csv(root/'classical_results.csv',index=False)
    pd.DataFrame(pending,columns=['dataset','protocol','state','reason']).to_csv(root/'not_evaluated.csv',index=False)
    pd.DataFrame(calibration,columns=['dataset','protocol','arm','state','reason','coverage','interval_width']).to_csv(root/'calibration_results.csv',index=False)
    geometry=[]
    if records:
        from bindra.manuscript.figures import style,save,plt,COLORS
        from matplotlib.lines import Line2D
        data=pd.DataFrame(records)
        for dataset,part in data.groupby('dataset'):
            style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),layout='constrained')
            labels=[p for p in protocols if p in set(part.protocol)]
            markers={'A':'v','B':'P','C':'X','D':'*','E':'o','C-matched':'s','F':'^','G':'D'}
            display_order=list(dict.fromkeys([primary_arm,*([attention_arm] if attention_arm else []),'E','C-matched','F','G']))
            shown=set()
            for position,protocol in enumerate(labels):
                block=part[part.protocol==protocol];alternatives=[a for a in ('F','G') if a in set(block.arm)]
                chosen=read(root/'experiments'/dataset/protocol/'selection.json',{}).get('alternative')
                keep=list(dict.fromkeys([primary_arm,*([attention_arm] if attention_arm else []),'E','C-matched']+([chosen] if chosen else alternatives[:1])))
                for offset,arm in enumerate(keep):
                    rows=block[block.arm==arm]
                    if not len(rows):continue
                    shown.add(arm);color=COLORS[display_order.index(arm)]
                    row=rows.iloc[0]
                    for ax,field in zip(axes,('mse','concordance_index')):
                        x=position+(offset-(len(keep)-1)/2)*.18
                        interval=read(root/'experiments'/dataset/protocol/arm/'summary.json',{}).get('sampling_intervals',{}).get(field,{})
                        if 'low' in interval:ax.vlines(x,interval['low'],interval['high'],color=color,lw=1)
                        ax.scatter(x,row[field],color=color,marker=markers[arm],s=28)
            for ax,ylabel in zip(axes,(f"MSE ({'KIBA score²' if dataset=='kiba' else 'pKd²'})",'Concordance index')):
                ax.set(xticks=range(len(labels)),xticklabels=[x.replace('_','\n')+'\nn='+format(int(part[part.protocol==x].n_test.iloc[0]),',') for x in labels],ylabel=ylabel)
                ax.set_ylim(bottom=0)
            axes[1].set_ylim(0,1)
            fig.suptitle(f'{dataset.title()} | equal-weight three-seed ensembles',fontsize=10)
            handles=[Line2D([],[],color=COLORS[i],marker=markers[arm],ls='',
                           label=f'BINDRA (selected {arm})' if confirmed and arm==primary_arm else f'BINDRA-iBAM ({arm})' if arm==attention_arm else f'Architecture {arm}')
                     for i,arm in enumerate(display_order) if arm in shown]
            fig.legend(handles=handles,loc='outside lower center',ncol=1,frameon=False,fontsize=8)
            stem=root/'figures'/f'{dataset}_generalization'
            save(fig,stem,sources,'Executed predictions only. MSE scales differ across datasets and are plotted separately. Uniform three-seed prediction ensembles; lines show 95% crossed construct/scaffold bootstrap intervals when defined. Seed variation is exported separately. Exposures and selection policies accompany source tables.')
            geometry.append(str(stem.with_suffix('.pdf')))
        davis=data[(data.dataset=='davis')&(data.protocol=='warm')]
        if len(davis):
            style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),layout='constrained')
            for ax,field,ylabel in zip(axes,('mse','concordance_index'),('MSE (pKd²)','Concordance index')):
                ax.bar(range(len(davis)),davis[field],color=[COLORS[i%len(COLORS)] for i in range(len(davis))])
                ax.set(xticks=range(len(davis)),xticklabels=[arm.replace('C-matched','C-\nmatched') for arm in davis.arm],ylabel=ylabel,ylim=(0,None if field=='mse' else 1))
            fig.suptitle(f"Davis warm-start | n={int(davis.n_test.iloc[0]):,} test pairs; three-seed ensembles",fontsize=10)
            save(fig,root/'figures/davis_architecture_ablation',sources,
                'Frozen original ESM-C/LiGhT encoders; matched splits and validation budgets. A/B are incomplete-input controls. C-matched controls downstream trainable capacity. Current adapted-encoder historical ensemble is a separate reference, not an identical-resource ablation.')
        _uncertainty_figures(root,data,sources,primary_arm)
        if attention_arm and attention_arm!=primary_arm:
            _uncertainty_figures(root,data,sources,attention_arm,suffix='_ibam')
    _design_figure(root)
    if general_winner and confirmed:write_manuscript(root)
    if confirmed:
        confirmation_folder=root/'experiments/davis/warm/validation_confirmation'
        validation_rows=[{'arm':arm,**values} for arm,values in confirmed['arms'].items()]
        pd.DataFrame(validation_rows).to_csv(root/'validation_architecture_summary.csv',index=False)
        from .figures import style,save,plt,COLORS
        style();fig,ax=plt.subplots(figsize=(7.1,3.3),layout='constrained')
        ax.bar(range(len(validation_rows)),[row['mean_validation_mse'] for row in validation_rows],
               yerr=[row['validation_mse_seed_SD'] for row in validation_rows],capsize=3,
               color=[COLORS[0] if row['arm']==confirmed['winner'] else '#8795A1' for row in validation_rows])
        ax.set(xticks=range(len(validation_rows)),xticklabels=[row['arm'] for row in validation_rows],
               ylabel='Mean validation MSE (pKd²)',xlabel='Architecture arm',ylim=(0,None),
               title='Davis architecture selection | three training seeds per arm')
        save(fig,root/'figures/three_seed_validation_selection',
             [confirmation_folder/'results.csv',confirmation_folder/'selection.json',confirmation_folder/'manifest.json'],
             'Validation selection only, not a test result. Same fixed validation fold for every arm; n=3 training seeds. '
             'The selected first tuning seed is reused, and two seeds are added after fixing each arm configuration. '
             'Whiskers show sample SD across training seeds, not sampling confidence intervals. '
             'Lowest mean validation MSE selects architecture; full-pool durations use median best validation epochs.')
    explanations=read(root/'explanations/summary.json')
    from bindra.manuscript.followup_explanation_report import report as explanation_report
    explanation_artifacts=explanation_report(root) if execution['explain'] else {'complete':False,'state':'DEFERRED_BY_SCOPE'}
    reviews=read(root/'figure_reviews.json',{});unreviewed=[]
    for source in (root/'figures').glob('*.sources.json'):
        meta=read(source);pdf=source.with_name(source.name.replace('.sources.json','.pdf'))
        if reviews.get(str(pdf.resolve()),{}).get('sha256')!=meta.get('pdf_sha256'):unreviewed.append(str(pdf))
    similarities=[]
    for dataset in datasets:
        for protocol in protocols:
            meta=read(root/'data'/dataset/protocol/'similarity_manifest.json',{})
            if not (meta.get('complete') is True or meta.get('state')=='complete'):similarities.append(f'{dataset}/{protocol}')
    classical_pending=[f'{dataset}/{protocol}' for dataset in datasets for protocol in protocols
        if execution['classical'] and not (root/'classical'/dataset/protocol/'evaluation.json').exists()]
    classical_integrity=[]
    for dataset in datasets if execution['classical'] else ():
        for protocol in protocols:
            folder=root/'classical'/dataset/protocol;done=read(folder/'evaluation.json')
            if done and (not (folder/'results.csv').exists() or sha256(folder/'results.csv')!=done.get('results_sha256')):
                classical_pending.append(f'{dataset}/{protocol}');classical_integrity.append(f'{dataset}/{protocol}: frozen results changed')
    ranking=read(root/'ranking/complete.json')
    if ranking:
        for name,digest in ranking.get('artifact_sha256',{}).items():
            if not (root/'ranking'/name).is_file() or sha256(root/'ranking'/name)!=digest:
                ranking=None;break
    explanation_complete=bool(explanations and explanations.get('complete',False))
    acceptance={'experiments_complete':not pending and bool(records) and verification['complete'] and (not confirmation_required or confirmed is not None) and (not execution['explain'] or (explanation_complete and explanation_artifacts['complete'])) and not classical_pending and (not execution['ranking'] or ranking is not None),
        'manuscript_ready':False,'pending_comparisons':pending,'pending_similarity_audits':similarities,
        'pending_figure_reviews':unreviewed,'explanations_complete':explanation_complete,'completed_result_rows':len(records),
        'explanation_report_complete':explanation_artifacts['complete'],'execution_scope':execution,
        'deferred_work':execution['deferred_work'],'explanations_required':execution['explain'],
        'ranking_required':execution['ranking'],'classical_required':execution['classical'],
        'pending_classical_comparisons':classical_pending,'ranking_study_complete':ranking is not None,
        'classical_integrity_failures':classical_integrity,
        'datasets':list(datasets),'cross_dataset_protein_audit_required':len(datasets)>1,
        'cross_dataset_protein_audit_complete':len(datasets)<=1 or read(root/'data/cross_dataset_protein_manifest.json',{}).get('state')=='complete',
        'external_DTA_models_run':False,'bindingdb_endpoint':'Kd','three_seed_comparisons':True,
        'validation_confirmation_required':confirmation_required,'validation_confirmation_complete':confirmed is not None,
        'validation_selected_arm':confirmed['winner'] if confirmed else None,'manuscript_framing':framing,
        'post_selection_verification':verification,'primary_model_name':'BINDRA' if confirmed else 'selection pending','at':timestamp()}
    acceptance['manuscript_ready']=acceptance['experiments_complete'] and not similarities and not unreviewed and acceptance['cross_dataset_protein_audit_complete'] and (not framing['case_study_alignment_required'] or framing['case_study_alignment_complete'])
    write_json(root/'acceptance.json',acceptance)
    write_json(root/'dashboard.json',{'status':read(root/'status.json',{}),'dependency':read(root/'dependency.json'),
        'audit':{key:value for key,value in read(root/'audit/complete.json',{}).items() if key in ('verified_pairs','historical_ensemble_sha256','followup_trainable_parameters')},
        'results':records,'pending':pending,'acceptance':acceptance})
    lines=['# BINDRA follow-up results','',
        'DTA prediction is primary. New experiments use frozen original ESM-C and five-epoch LiGhT encoders. The historical adapted-encoder ensemble remains unchanged.',
        '',f'Completed ensemble result rows: {len(records)}. Pending dataset/protocol comparisons: {len(pending)}.',
        f'Manuscript ready: {acceptance["manuscript_ready"]}.','',
        f'Three-seed validation architecture selection: {confirmed["winner"] if confirmed else "pending" if confirmation_required else "not required by original protocol"}.',
        'Conditional manuscript focus: '+framing['state']+'.','',
        'Active protocols: '+', '.join(protocols)+'.',
        'Deferred by scope: '+('; '.join(execution['deferred_work']) or 'none')+'.','',
        '| Dataset | Protocol | Arm | Scale | Test n | MSE | RMSE | MAE | CI |',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    for row in records:lines.append(f"| {row['dataset']} | {row['protocol']} | {row['arm']} | {row['scale']} | {row['n_test']} | {row['mse']:.5f} | {row['rmse']:.5f} | {row['mae']:.5f} | {row['concordance_index']:.5f} |")
    lines+=['','Incomplete experiments are NOT EVALUATED, not hypothetical scores. Calibration is omitted when independent partitions are unavailable. Cold protocols describe supervised separation; encoder pretraining and cross-dataset exposure require separate audits.',
        '','Raw attention, attribution sensitivity, structural correspondence, and experimental binding are distinct evidence. Published DTA values are literature context; local external DTA models are not run.','',
        'See acceptance.json for outstanding experiments/reviews and not_evaluated.csv for protocol shortfalls.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    from .submission_readiness import refresh_if_configured
    refresh_if_configured(root)
    return acceptance


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='runs/manuscript/20261018/architecture-generalization');args=parser.parse_args();print(report(args.out))
