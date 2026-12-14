"""Evidence-separated results, manuscript tables and completeness accounting."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256, timestamp, write_json


def _read(path, default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default


def clustered_interval(frame, value, group, *, iterations=1000):
    """Equal group contribution; never treat generated draws as independent n."""
    values=frame.groupby(group)[value].mean().dropna().to_numpy(float)
    if not len(values):return {"n_groups":0,"mean":None,"low":None,"high":None}
    rng=np.random.default_rng(20261001)
    draws=np.array([rng.choice(values,len(values),replace=True).mean() for _ in range(iterations)])
    return {"n_groups":len(values),"mean":float(values.mean()),"low":float(np.quantile(draws,.025)),
            "high":float(np.quantile(draws,.975)),"n_resamples":iterations,
            "small_group_warning":len(values)<10}


def benchmark_results(root):
    """Diagnostics from the original frozen official-test prediction table."""
    root=Path(root);source=root/'verification/ensemble_test_predictions.parquet'
    if not source.exists():return {'complete':False}
    from bindra.manuscript.protocol import regression_metrics
    from bindra.manuscript.figures import style,save,plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator
    frame=pd.read_parquet(source)
    if len(frame)!=5010 or frame.pair_id.duplicated().any():raise ValueError('Davis error-figure prediction identity mismatch')
    frame['error_pKd']=frame.predicted-frame.label;frame['absolute_error_pKd']=frame.error_pKd.abs()
    rows=[]
    for name,part in [('all_pairs',frame),('detection_plateau',frame[frame.at_detection_limit]),('above_plateau',frame[~frame.at_detection_limit])]:
        if len(part):rows.append({'stratum':name,'n':len(part),'MSE_pKd_squared':float(np.mean(part.error_pKd**2)),
            'RMSE_pKd':float(np.sqrt(np.mean(part.error_pKd**2))),'MAE_pKd':float(part.absolute_error_pKd.mean())})
    diagnostic=root/'verification/detection_limit_diagnostics.csv';pd.DataFrame(rows).to_csv(diagnostic,index=False)
    entity=[]
    for column,label in [('drug_id','Ligand'),('sequence','Construct')]:
        part=frame.groupby(column).absolute_error_pKd.agg(['mean','count']).reset_index()
        part['entity_type']=label;part=part.rename(columns={column:'entity','mean':'MAE_pKd','count':'n_test_pairs'})
        entity.append(part)
    entity=pd.concat(entity,ignore_index=True);table=root/'verification/entity_error_diagnostics.csv';entity.to_csv(table,index=False)
    model_manifest=_read(root/'ensemble.json',{})
    model_label={'C-matched':'BINDRA (pooled)','F':'BINDRA-iBAM (no FiLM)'}.get(model_manifest.get('arm'),'Historical adapted-encoder ensemble')
    style();fig,axes=plt.subplots(1,3,figsize=(7.1,2.9),layout='constrained')
    fig.suptitle(model_label+' | official Davis warm test; n = 5,010',fontsize=10)
    image=axes[0].hexbin(frame.label,frame.predicted,gridsize=28,mincnt=1,norm=LogNorm(),cmap='viridis')
    lower=min(frame.label.min(),frame.predicted.min())-.1;upper=max(frame.label.max(),frame.predicted.max())+.1
    axes[0].plot([lower,upper],[lower,upper],color='.4',ls='--',lw=.7)
    axes[0].set(xlabel='Measured pKd',ylabel='Predicted pKd',xlim=(lower,upper),ylim=(lower,upper),title='A  Frozen test predictions')
    fig.colorbar(image,ax=axes[0],label='Pairs per bin',shrink=.8)
    bins=np.linspace(frame.error_pKd.min(),frame.error_pKd.max(),33)
    for mask,label,color in [(frame.at_detection_limit,'pKd = 5 plateau','#0072B2'),(~frame.at_detection_limit,'Above plateau','#E69F00')]:
        part=frame[mask]
        axes[1].hist(part.error_pKd,bins=bins,density=True,histtype='step',color=color,lw=1.1,label=f'{label}\n(n = {len(part):,})')
    axes[1].axvline(0,color='.5',ls='--',lw=.7);axes[1].set(xlabel='Prediction − label (pKd)',ylabel='Probability density',title='B  Detection-limit diagnostic')
    # Reserve clear space above the plateau peak for the two-line sample counts.
    axes[1].set_ylim(0,axes[1].get_ylim()[1]*1.6)
    axes[1].legend(frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=8,loc='upper left')
    for name,color in [('Ligand','#0072B2'),('Construct','#E69F00')]:
        values=np.sort(entity[entity.entity_type==name].MAE_pKd)
        axes[2].plot(values,np.arange(1,len(values)+1)/len(values),color=color,label=f'{name} (n = {len(values)})')
    axes[2].set(xlabel='Entity MAE (pKd)',ylabel='Cumulative fraction',ylim=(0,1.02),title='C  Entity-level errors')
    axes[2].legend(frameon=False,fontsize=8,loc='lower right')
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    save(fig,root/'figures/davis_prediction_errors',[source,diagnostic,table],
        model_label+'. Original equal-weight three-model predictions on 5,010 official Davis test pairs. Published detection-limit labels remain in the primary metrics; strata are diagnostics only. Construct grouping uses exact sequences; repeated target identifiers are combined. These warm-pair results do not establish cold-drug or cold-target generalization.')
    return {'complete':True,'pairs':len(frame),'prediction_sha256':sha256(source),'detection_limit_diagnostics':rows}


def generator_results(root):
    from bindra.generation.ensemble_analog import ARMS,SEEDS
    from bindra.manuscript.generator_schedule import load_schedule
    root=Path(root);rows=[];pending=[]
    from bindra.manuscript.generator_schedule import resolve_root
    gen=resolve_root(root/'generator')
    schedule=load_schedule(gen)
    for request in schedule['runs']:
        arm,seed=request['arm'],request['seed']
        folder=gen/arm/f'seed-{seed}'
        data=_read(folder/'evaluation.json')
        if not data or not (folder/'complete.json').exists():
            pending.append({'arm':arm,'seed':seed});continue
        for record in data['queries']:
            rows.append({'arm':arm,'seed':seed,'evidence_tier':request['evidence_tier'],**record})
    result={'complete':not pending and bool(rows),'completed_fits':len(schedule['runs'])-len(pending),
            'planned_fits':len(schedule['runs']),'schedule':schedule,'pending':pending}
    if not rows:return result
    frame=pd.DataFrame(rows)
    frozen_queries=pd.read_parquet(gen/'queries.parquet')
    expected=set(frozen_queries.pair_id)
    for (arm,seed),part in frame.groupby(['arm','seed']):
        if set(part['query'])!=expected or part['query'].duplicated().any() or not (part.n_samples==100).all():
            raise ValueError(f'unmatched frozen query/draw budgets for {arm}/{seed}')
    support_path=gen/'measured_analog_support.parquet'
    if support_path.exists():
        support=pd.read_parquet(support_path)
        available=support[support.chemical_support_eligible].groupby('query').product_smiles.agg(set).to_dict()
        frame['supported_measured_analogs_available']=frame['query'].map(lambda query:len(available.get(query,set())))
        frame['measured_analog_recovery_support_qualified']=[len(set(recovered)&available.get(query,set()))/len(available[query])
            if available.get(query) else None for query,recovered in zip(frame['query'],frame.recovered_smiles)]
    destination=gen/'query_metrics.csv';frame.to_csv(destination,index=False)
    metrics=[name for name in ('raw_validity','repaired_validity','uniqueness','scaffold_retention_over_all_samples',
        'training_novelty','pretraining_novelty','davis_supervision_novelty',
        'measured_analog_recovery','measured_analog_recovery_support_qualified','internal_diversity','mean_seed_similarity') if name in frame]
    summaries=[]
    for arm, block in frame.groupby('arm'):
        for primary, subset in block.groupby('primary_strict_kd'):
            for endpoint, part in subset.groupby('endpoint'):
                for metric in metrics:
                    per_seed=part.groupby('seed')[metric].mean()
                    summaries.append({'arm':arm,'primary_strict_kd':primary,'endpoint':endpoint,'metric':metric,
                        'evidence_tier':part.evidence_tier.iloc[0],
                        'mean_seed':float(per_seed.mean()),'seed_SD':float(per_seed.std(ddof=1)) if len(per_seed)>1 else None,
                        **clustered_interval(part,metric,'series_component'), 'n_queries':part['query'].nunique(),
                        'n_training_seeds':len(per_seed)})
    pd.DataFrame(summaries).to_csv(gen/'summary_metrics.csv',index=False)
    result.update(n_query_records=len(frame),summary=summaries)
    write_json(gen/'summary.json',result)
    if not pending:
        from bindra.manuscript.figures import style,save,plt,COLORS
        style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
        primary=frame[frame.primary_strict_kd]
        arm_labels={'structured':'Struct.\niBAM','global':'Global','uniform':'Uniform\niBAM',
                    'shuffled':'Shuffled\niBAM','seed_only':'Seed\nonly','target_shuffled':'Target\nshuffled'}
        selected=[m for m in ('raw_validity','measured_analog_recovery','recovery_fraction') if m in frame]
        for ax,metric in zip(axes,selected[:2]):
            groups=primary.groupby('arm')[metric].mean().reindex(ARMS)
            ax.bar(np.arange(len(groups)),groups,color=[COLORS[i%len(COLORS)] for i in range(len(groups))])
            seed_counts={arm:sum(request['arm']==arm for request in schedule['runs']) for arm in ARMS}
            ax.set(xticks=np.arange(len(groups)),xticklabels=[arm_labels[a]+f'\n(n={seed_counts[a]})' for a in ARMS],ylabel=metric.replace('_',' ').capitalize(),ylim=(0,1))
            ax.tick_params(axis='x',labelsize=8)
            if groups.notna().all() and (groups==0).all():
                ax.scatter(np.arange(len(groups)),groups,s=22,color=[COLORS[i%len(COLORS)] for i in range(len(groups))],clip_on=False,zorder=4)
                ax.text(.5,.16,'0% recovery in every condition',transform=ax.transAxes,ha='center',fontsize=9)
        fig.suptitle(f'Strict Kd generator evaluation | {primary["query"].nunique()} queries; {primary.series_component.nunique()} chemical series; seeds as labeled',fontsize=9)
        replication=('All six conditions receive three independent training seeds. ' if schedule['planned_fits']==18 else
                     'Single-seed arms are exploratory; structured/global/shuffled have replicated confirmation. ')
        save(fig,root/'figures/generator_controls',[destination,gen/'summary_metrics.csv'],
             'Identical 100-draw budgets; n labels training seeds. '+replication+
             'Chemistry/series dependence and individual seed results are exported separately. Recovery of known analogs is retrospective; ensemble affinity scores do not establish novel-compound binding.')
    return result


def platform_bundles(root):
    """Publish each structured generator with the same fixed affinity ensemble."""
    from bindra.generation.ensemble_analog import SEEDS
    from bindra.ensemble import BenchmarkEnsembleSession
    root=Path(root)
    from bindra.manuscript.generator_schedule import resolve_root
    gen=resolve_root(root/'generator')
    paths=[gen/'structured'/f'seed-{seed}/best.pt' for seed in SEEDS]
    if not all(path.exists() and path.with_name('training_complete.json').exists() for path in paths):
        return {'complete':False,'reason':'structured generator fits pending'}
    session=BenchmarkEnsembleSession(root/'ensemble.json',device='cpu',cache_root=root/'cache')
    bundles=[]
    for seed,path in zip(SEEDS,paths):
        destination=root/'bundles'/f'structured-seed-{seed}.json'
        session.bundle(path,destination);bundles.append(str(destination))
    # A prespecified deployment seed avoids choosing a generator on test outcomes.
    session.bundle(paths[0],root/'platform_bundle.json')
    return {'complete':True,'bundles':bundles,'default':str(root/'platform_bundle.json'),
        'default_generator_seed':SEEDS[0],'selection':'first declared structured-arm seed; no test-outcome selection'}


def docking_results(root):
    root=Path(root);data=_read(root/'docking/summary.json')
    if not data:return {'complete':False}
    native=data.get('native',data.get('results',[]));cases=_read(root/'docking/cases.json',{}).get('cases',[])
    if len(native)!=len(cases):return {'complete':False,'native_receptors_completed':len(native),'selected_receptors':len(cases)}
    rows=[]
    for record in native:
        for trial in record.get('searches',[]):
            rows.append({'pdb_id':record['case']['pdb_id'],'component':record['case']['component'],
                'seed':trial['seed'],'top1_RMSD_A':trial.get('top1_RMSD_A'),
                'PoseBusters_overall_pass':trial['pose_valid'],'top1_vina_score_kcal_mol':trial.get('top1_vina_score_kcal_mol'),
                'receptor_qualifies':record['gate']['passed'],'failure':trial.get('failure')})
    frame=pd.DataFrame(rows);table=root/'docking/native_redocking_metrics.csv';frame.to_csv(table,index=False)
    from bindra.manuscript.figures import style,save,plt,COLORS
    style();fig,ax=plt.subplots(figsize=(3.5,2.8),layout='constrained')
    labels=[]
    for position,record in enumerate(native):
        labels.append(record['case']['pdb_id']+'\n'+record['case']['component'])
        part=frame[frame.pdb_id==record['case']['pdb_id']].sort_values('seed') if len(frame) else frame
        if not len(part) or not part.top1_RMSD_A.notna().any():
            ax.text(position,.15,'Preparation\nfailed',ha='center',va='bottom',fontsize=7);continue
        offset=np.linspace(-.10,.10,len(part))
        for jitter,trial in zip(offset,part.itertuples()):
            if pd.notna(trial.top1_RMSD_A):
                ax.scatter(position+jitter,trial.top1_RMSD_A,color=COLORS[position],s=28,
                    marker='o' if trial.PoseBusters_overall_pass else 'x')
    ax.axhline(2,color='.4',ls='--',lw=.8)
    maximum=float(frame.top1_RMSD_A.max()) if len(frame) and frame.top1_RMSD_A.notna().any() else 2.
    ax.set(xticks=range(len(labels)),xticklabels=labels,xlim=(-.5,len(labels)-.5),ylim=(0,max(2.4,maximum*1.2)),
        ylabel='Top-ranked native RMSD (Å)',title='Native redocking | 3 search seeds')
    save(fig,root/'figures/docking_native_QC',[table,root/'docking/summary.json',root/'docking/cases.json'],
        'AutoDock Vina 1.2.7, exhaustiveness32, three search seeds. Symmetry-aware heavy-atom RMSD in the experimental receptor frame; no ligand superposition. Dashed cutoff2Å; a receptor qualifies only with at least two valid top-ranked poses. Circles/crosses indicate overall PoseBusters pass/fail. Failed cases remain in the report and are excluded from generated-compound docking; no replacement based on outcomes.')
    return {'complete':True,'native_receptors':len(native),'qualifying_receptors':sum(bool(item['gate']['passed']) for item in native),
        'generated_assessment_complete':data.get('generated_assessment_complete',False)}


def structural_results(root):
    root=Path(root);data=_read(root/'structures/summary.json')
    if data is None:return {'complete':False,'state':'pending'}
    rows=[]
    for result in data['results']:
        contact=result['contacts']['4.0']
        rows.append({'pdb_id':result['pdb_id'],'target':result['target'],'component':result['component'],
            'residue_AP':contact['residue_ap'],'uniform_AP':contact['residue_uniform_ap'],
            'AP_difference':contact['residue_ap']-contact['residue_uniform_ap'] if contact['residue_ap'] is not None else None,
            'pair_AP_L2P':contact['pair_l2p_ap'],'pair_AP_P2L':contact['pair_p2l_ap'],
            'gradient_AP':result['gradient_residue_AP_4A']})
    frame=pd.DataFrame(rows);frame.to_csv(root/'structures/panel_results.csv',index=False)
    report={'complete':True,'n_complexes':len(frame),'n_target_groups':frame.target.nunique(),
            'residue_AP_difference':clustered_interval(frame,'AP_difference','target'),
            'exclusions':data['prepared_exclusions'],'panel_shortfall':max(0,30-len(frame))}
    from bindra.manuscript.figures import style,save,plt
    style();fig,ax=plt.subplots(figsize=(3.5,3.2),layout='constrained')
    ax.scatter(frame.uniform_AP,frame.residue_AP,s=22,color='#0072B2',alpha=.7,label='Complex')
    target=frame.groupby('target')[['uniform_AP','residue_AP']].mean()
    ax.scatter(target.uniform_AP,target.residue_AP,s=32,color='#E69F00',marker='x',label='Target mean')
    upper=min(1.,max(.3,np.ceil(max(frame.uniform_AP.max(),frame.residue_AP.max())*10)/10))
    ax.plot([0,upper],[0,upper],color='.5',ls='--',lw=.8);ax.set(xlabel='Uniform AP (contact prevalence)',ylabel='Residue attention AP',xlim=(0,upper),ylim=(0,upper),title=f'{len(frame)} complexes; {frame.target.nunique()} targets')
    ax.legend(frameon=False,fontsize=8)
    save(fig,root/'figures/structural_panel',[root/'structures/panel_results.csv'],
         f'Contact threshold4Å; target groups are dependence units. Axes show AP from 0 to {upper:g}; all complexes are shown without score normalization. Structural agreement and prediction sensitivity are separate computational evidence; no causal mechanism follows.')
    return report


def bond_results(root):
    root=Path(root);summary=_read(root/'structures/bond_validation.json')
    if not summary:return {'complete':False}
    rows=[];sources=[];shared_encoder=False
    exposure=pd.read_csv(root/'exposure/structural_exposure.csv').set_index('pdb_id')
    for path in sorted((root/'structures').glob('*/bond_validation.json')):
        folder=path.parent;metadata=_read(folder/'mapping.json');sources.append(path)
        document=_read(path);shared_encoder=shared_encoder or document.get('encoder_shared_across_members',False)
        for member in document['members']:
            common={'pdb_id':metadata['pdb_id'],'smiles':metadata['smiles'],'member':member['member'],
                'chemical_component':exposure.loc[metadata['pdb_id'],'series_component']}
            rows.append({**common,'control':'Atom order',**member['atom_order_stability']})
            for item in member['parameter_randomization']:
                label=f"Last {item['reinitialized_last_layers']} layers" if 'reinitialized_last_layers' in item else 'Whole encoder'
                rows.append({**common,'control':label,**{k:v for k,v in item.items() if k not in ('reinitialized','reinitialized_last_layers')}})
    frame=pd.DataFrame(rows);destination=root/'structures/bond_control_metrics.csv';frame.to_csv(destination,index=False)
    # The same ligand in two crystals is not two independent encoder inputs.
    field='supported_nondiagonal_spearman' if 'supported_nondiagonal_spearman' in frame else 'spearman'
    unique=frame.groupby(['smiles','chemical_component','control'],dropna=False)[field].mean().rename('spearman').reset_index()
    from bindra.manuscript.figures import style,save,plt
    style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained',width_ratios=[1,2.4])
    rng=np.random.default_rng(20261001)
    controls=['Atom order','Last 1 layers','Last 4 layers','Last 8 layers','Whole encoder']
    for index,control in enumerate(controls):
        ax=axes[0] if index==0 else axes[1];position=0 if index==0 else index-1
        part=unique[unique.control==control];values=part.spearman.dropna().to_numpy()
        ax.scatter(position+rng.uniform(-.10,.10,len(values)),values,s=14,color='#0072B2',alpha=.55,
            label='Unique ligand (member mean)' if position==0 else None)
        components=part.groupby('chemical_component').spearman.mean().dropna()
        ax.scatter(np.full(len(components),position)+.14,components,marker='x',s=20,color='#E69F00',
            label='Chemical-component mean' if position==0 else None)
    axes[0].set(xticks=[0],xticklabels=['Verified\natom reordering'],xlim=(-.4,.5),ylabel='Bond-map Spearman correlation',ylim=(-1.05,1.05))
    axes[1].set(xticks=range(4),xticklabels=['Last layer','Last 4 layers','All 8 layers','Whole encoder'],xlim=(-.4,3.5),
        ylabel='Bond-map Spearman correlation',ylim=(-1.05,1.05),xlabel='Progressively reinitialized ligand parameters')
    axes[0].set_title('A  Representation stability');axes[1].set_title('B  Learned-parameter dependence')
    axes[1].legend(frameon=False,fontsize=8,loc='lower left')
    n_ligands=unique.smiles.nunique();n_components=unique.chemical_component.nunique()
    scope='shared frozen encoder' if shared_encoder else '3 members'
    fig.suptitle(f'Bond maps: supported off-diagonal edges | {n_ligands} ligands; {n_components} chemical components; {scope}',fontsize=9)
    save(fig,root/'figures/bond_map_controls',[destination,*sources],
        'Last-layer mean-head ligand encoder attention, fp32 inference; device provenance is recorded per complex. '+
        ('The encoder is shared across members: repeated member entries are not independent encoder replicates. ' if shared_encoder else '')+
        'Correlation excludes shared zero-support cells and self-token diagonal. This secondary diagnostic was added after inspection of full-matrix correlations; both analyses are exported. Exact repeated ligands are collapsed; member means and chemical-component means are distinguished. Reordering is aligned by verified molecular graph mapping. Fresh architecture initialization supplies randomization controls. Dependence on learned parameters does not establish binding mechanism.')
    return {'complete':True,'unique_ligands':n_ligands,'chemical_components':n_components,
        'complexes':len(sources),'mapped_analog_edits':_read(root/'structures/bond_analog_edits.json',{}).get('queries',0)}


def summarize_study(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'structures/6YOJ_P4N/complete.json').exists() and not (root/'structures/6YOJ_P4N/ensemble_molecular_maps.sources.json').exists():
        from bindra.manuscript.focal_molecule_maps import render as render_molecule_maps
        render_molecule_maps(root)
    if (root/'literature_registry.json').exists():
        from bindra.manuscript.manuscript_tables import build as build_tables
        build_tables(root)
    if (root/'focal_fak1/manifest.json').exists() and not (root/'focal_fak1/seed_assay_annotations.sources.json').exists():
        from bindra.manuscript.focal_annotations import export as export_focal_annotations
        export_focal_annotations(root)
    generator=generator_results(root);structures=structural_results(root);bonds=bond_results(root);benchmark=benchmark_results(root)
    bundles=platform_bundles(root);focal=_read(root/'focal_fak1/complete.json');docking_qc=docking_results(root)
    fishing=_read(root/'fishing/summary.json')
    docking=_read(root/'docking/summary.json')
    registry=_read(root/'literature_registry.json',{'models':[]})
    reviews=_read(root/'figure_reviews.json',{})
    pending_review=[]
    for path in root.rglob('*.sources.json'):
        if {'history','export_history','preflight'} & set(path.relative_to(root).parts):continue
        source=_read(path);pdf=path.with_name(path.name.replace('.sources.json','.pdf'))
        if not source.get('pdf_sha256'):continue
        if reviews.get(str(pdf.resolve()),{}).get('sha256')!=source.get('pdf_sha256'):
            pending_review.append(str(pdf))
    review_pending=[m['name'] for m in registry['models'] if 'incomplete' in m.get('review_status','')]
    exposure=_read(root/'exposure/complete.json')
    complete=(generator['complete'] and structures['complete'] and bonds['complete'] and bundles['complete'] and focal is not None and fishing is not None
              and docking is not None and docking.get('generated_assessment_complete') is True
              and exposure is not None and exposure.get('fishing_chemical_component_violations')==0)
    if registry['models']==[]:review_pending.append('literature registry missing')
    acceptance={'experiments_complete':complete,'manuscript_ready':complete and not pending_review and not review_pending,
        'benchmark':benchmark,'generator':generator,'structures':structures,'bond_controls':bonds,'platform_bundles':bundles,
        'focal_fak1':focal,'fishing':{'complete':fishing is not None,'n_targets':fishing.get('n_queries') if fishing else None},
        'docking':docking,'docking_QC':docking_qc,'figures_pending_visual_review':pending_review,'literature_review_pending':review_pending,
        'no_external_DTA_models_run':True,'additional_affinity_training':False,'updated_at':timestamp(),
        'claims_policy':'all results including negative findings retained; generated compounds are not experimentally confirmed binders'}
    write_json(root/'study_acceptance.json',acceptance)
    lines=['# BINDRA ensemble manuscript results','',
        'The fixed equal-weight three-model Davis ensemble is the primary DTA model. Its original official-test MSE is 0.19841 pKd² and CI is 0.90714. Member variation is reported separately.',
        '',f'Experiments complete: {complete}. Manuscript artifacts ready: {acceptance["manuscript_ready"]}.',
        '',f'Generator fits complete: {generator["completed_fits"]}/{generator["planned_fits"]}.',f'Crystal validation: {structures.get("n_complexes",0)} complexes.',
        f'Fishing target groups: {fishing.get("n_queries",0) if fishing else "pending"}.',
        '', 'The affinity ensemble is pKd-trained. Generator endpoint labels do not create trained pKi/pIC50 affinity predictions.',
        'Proxy assay groups do not establish measured potency improvements. Delta conditioning remains disabled without source-verified training support.',
        'Attention, gradient/perturbation sensitivity, crystal contacts, retrospective analog recovery and docking plausibility are distinct evidence.',
        'The initial fishing draft is archived in history/fishing-initial-exposure-draft. Full connected-chemistry exclusions reduced coverage from five to three target groups. Thresholds were unchanged; no predictions entered the correction.',
        'Frozen fishing predictions are preserved. Bootstrap reanalysis uses transitive chemical components and is versioned separately from the original statistics.',
        'Bond-map topology correlation in the initial validation.json used a faulty mask/head alignment. Authoritative corrections are in each complex\'s bond_control_reaudit.json; attention matrices and crystal-contact scores were unaffected.',
        'Bond-map randomization retains full-matrix correlations. Additional supported-edge and diagonal-excluded correlations were added after inspection and are labeled secondary diagnostics.',
        '', 'See machine-readable study_acceptance.json for every incomplete experiment, source-review gap, and unreviewed figure.']
    (root/'MANUSCRIPT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    from .submission_readiness import refresh_if_configured
    refresh_if_configured(root)
    return root/'MANUSCRIPT_RESULTS.md'
