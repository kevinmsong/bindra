"""DTA-first reports; incomplete or incompatible experiments remain explicit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json,sha256
from bindra.manuscript.protocol import regression_metrics,benchmark_models,benchmark_datasets,benchmark_seeds,baseline_benchmark_seeds,benchmark_configurations,confirmation_fold_ids,study_amendments

def literature_figures(root,literature,own):
    """Keep verified files, unverified fixed-fold claims and other splits apart."""
    from bindra.manuscript.figures import style,save,plt,COLORS
    from matplotlib.ticker import MaxNLocator,FormatStrFormatter
    groups={"official_fold_files_verified_selection_qualified":"Official fold files verified; selection differences apply",
        "claimed_fixed_folds_unverified_pair_hashes":"Reported fixed-fold protocol; pair hashes unverified",
        "different_random_70_10_20":"Other protocol: random 70/10/20 (no BINDRA comparison)",
        "different_random_80_10_10":"Other protocol: random 80/10/10 (no BINDRA comparison)",
        "additional_structure_related_inputs":"Context only: additional predicted structural inputs",
        "affinity_graph_and_predicted_contacts":"Context only: affinity graphs and predicted contacts",
        "additional_binding_site_supervision":"Context only: additional binding-site supervision",
        "protocol_unverified":"Context only: exact evaluation protocol unverified"}
    style()
    for dataset in benchmark_datasets(root):
        for group,title in groups.items():
            candidates=[r for r in literature if r['dataset']==dataset and r.get('comparison_group')==group and r['MSE'] is not None and r['CI'] is not None
                        and r.get('include_primary_numeric_comparison',False)
                        and not (r['model'].startswith('DeepDTA (') and 'canonical' not in r['model'])]
            def label(row):
                name=row['model']
                if name=='DeepDTA' or name.startswith('DeepDTA ('):return 'DeepDTA'
                if name=='bindra':return 'BINDRA'
                if name=='bindra_optimized':return f"BINDRA ensemble ({row['seed_count']} models)"
                if name=='bindra_global':return 'BINDRA global'
                return name.replace('GAT_GCN','GAT–GCN')
            main=list({label(r):r for r in candidates}.values())
            contextual=group in ('different_random_70_10_20','different_random_80_10_10','additional_structure_related_inputs','affinity_graph_and_predicted_contacts','additional_binding_site_supervision','protocol_unverified')
            local=[r for r in own if r['dataset']==dataset] if not contextual else []
            if any(r['model']=='bindra_optimized' for r in local):local=[r for r in local if r['model']=='bindra_optimized']
            if not main or (not local and not contextual):continue
            labels=[label(r) for r in main+local]
            fig,axes=plt.subplots(1,2,figsize=(7.1,max(3.4,len(labels)*.3)),layout='constrained')
            y=np.arange(len(labels))
            for ax,metric in zip(axes,('MSE','CI')):
                ax.scatter([r[metric] for r in main],y[:len(main)],marker='D',facecolors='none',edgecolors='grey',s=25,label='Author-reported point estimates')
                for i,row in enumerate(local):
                    low,high=row.get(metric+'_sampling_low'),row.get(metric+'_sampling_high')
                    interval=np.array([[row[metric]-low],[high-row[metric]]]) if low is not None and high is not None else None
                    ax.errorbar(row[metric],len(main)+i,xerr=interval,fmt='o',color=COLORS[i],capsize=2,
                        label=f"{label(row)}"+(' + 95% cluster-bootstrap interval' if interval is not None else ''))
                units='pKd²' if dataset=='davis' else 'KIBA score²'
                ax.set(xlabel=f'MSE ({units})' if metric=='MSE' else 'Concordance index',title='Lower is better' if metric=='MSE' else 'Higher is better')
                ax.set_yticks(y,labels if metric=='MSE' else []);ax.invert_yaxis()
                ax.set_xlim((0,.35) if metric=='MSE' else (.80,1.))
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            axes[1].legend(loc='upper left',bbox_to_anchor=(0,-.17),frameon=False,fontsize=8)
            count=5010 if dataset=='davis' else 19709
            seed_counts=', '.join(f"{r['seed_count']} training seeds" for r in local)
            fig.suptitle(f'{dataset.title()} | {title}'+(f'\nBINDRA: {count:,} test pairs; {seed_counts}' if local else ''),fontsize=9)
            save(fig,Path(root)/'figures'/f'{dataset}_{group}',[Path(root)/'reported_literature.csv',Path(root)/'bindra_benchmark_summary.csv'],
                f'{title}. BINDRA is the equal arithmetic mean of three independently trained models. Bars represent dependency-aware bootstrap sampling intervals, not seed SD. Author-reported values are not local reproductions. Selection, pretraining, data and metric differences are recorded in the registry; no statistical superiority test against historical points.')

def paired_intervals(frame,p_a,p_b=None,*,seed=20261001,n=1000):
    """Crossed cluster bootstrap over construct sequences and Murcko series.

    These are declared dependency units, not a claim of exhaustive homology
    clustering. All models use the same sampled rows for a paired contrast.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    _,targets=np.unique(frame.sequence.to_numpy(),return_inverse=True)
    molecule_groups={}
    for smiles in frame.smiles.unique():
        mol=Chem.MolFromSmiles(smiles);scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        molecule_groups[smiles]=scaffold or Chem.MolToSmiles(mol,isomericSmiles=True)
    _,series=np.unique(frame.smiles.map(molecule_groups),return_inverse=True)
    rng=np.random.default_rng(seed);mse=[];ci=[];mse_difference=[]
    from bindra.eval.metrics import _concordance_index
    truth=frame.label.to_numpy()
    for _ in range(n):
        wt=rng.multinomial(int(targets.max()+1),np.full(int(targets.max()+1),1/int(targets.max()+1)))
        wc=rng.multinomial(int(series.max()+1),np.full(int(series.max()+1),1/int(series.max()+1)))
        weights=wt[targets]*wc[series]
        indices=np.repeat(np.arange(len(frame)),weights)
        if len(indices)<2:continue
        mse.append(float(np.mean((truth[indices]-p_a[indices])**2)))
        ci.append(_concordance_index(truth[indices],p_a[indices]))
        if p_b is not None:mse_difference.append(float(np.mean((truth[indices]-p_a[indices])**2)-np.mean((truth[indices]-p_b[indices])**2)))
    def interval(values):
        finite=np.asarray(values)[np.isfinite(values)]
        return {"low":float(np.percentile(finite,2.5)),"high":float(np.percentile(finite,97.5)),"n_finite":len(finite)} if len(finite)>=2 else {"status":"undefined"}
    return {"mse":interval(mse),"concordance_index":interval(ci),"paired_mse_difference":interval(mse_difference) if p_b is not None else None,
        "dependence_units":{"construct_sequences":int(targets.max()+1),"Murcko_series":int(series.max()+1)},
        "limitations":"sequence units do not fully capture homology; few chemical series can make intervals unstable",
        "metric_sampling_uncertainty_not_per_prediction_uncertainty":True}

def benchmark_source_root(root, explicit=None):
    """New manuscript exports may reference, but never rewrite, frozen old runs."""
    root=Path(root)
    if explicit is not None:return Path(explicit)
    sources=root/'study_sources.json'
    return Path(json.loads(sources.read_text())['benchmark_root']) if sources.exists() else root


def build_report(out="runs/manuscript/20261012", *, source_root=None):
    from bindra.manuscript.protocol import load_benchmark
    from bindra.manuscript.figures import style,save,plt,COLORS
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    benchmark_root=benchmark_source_root(root,source_root)
    from bindra.manuscript.supporting_report import supporting_report
    supporting=supporting_report(root)
    registry=json.loads((root/"literature_registry.json").read_text())
    literature=[]
    for model in registry["models"]:
        for dataset in benchmark_datasets(root):
            metrics=model.get(dataset) or {}
            literature.append({"dataset":dataset,"model":model["name"],"year":model["year"],"evidence":model.get('evidence_kind','historical_transcription_unverified'),
                "MSE":metrics.get("mse"),"CI":metrics.get("ci"),"rm2":metrics.get("rm2"),"AUPR":metrics.get("aupr"),
                "source":model.get("source"),"split_identity_verified":model["split_identity_verified"],
                "publication_status":model.get('publication_status','unverified'),
                "include_primary_numeric_comparison":model.get('include_primary_numeric_comparison',False),
                "aggregation":model.get('aggregation'),"metric_definitions":model.get('metric_definitions'),
                "comparison_group":model.get("comparison_group","protocol_unverified"),"metrics_verified":model.get("metrics_verified"),
                "split_note":model.get("split_note",model.get("source_note","not verified")),
                "pretraining":model["pretraining"],"selection_policy":model["selection_policy"]})
    pd.DataFrame(literature).to_csv(root/"reported_literature.csv",index=False)
    own=[];members=[];seed_means=[];completed={};pending=[]
    for dataset in benchmark_datasets(benchmark_root):
        benchmark=load_benchmark(dataset)
        groups=[(name,benchmark_root/dataset/'matched'/name) for name in benchmark_models(benchmark_root)]
        if study_amendments(benchmark_root).get('optimization',{}).get('enabled'):
            groups.append(('bindra_optimized',benchmark_root/dataset/'optimization/final'))
        for name,directory in groups:
            choice_path=benchmark_root/dataset/'optimization/selection.json'
            choice=json.loads(choice_path.read_text()) if name=='bindra_optimized' and choice_path.exists() else {}
            user_selected=choice.get('selected_by')=='explicit user choice'
            seeds=benchmark_seeds(benchmark_root) if name=='bindra_optimized' else baseline_benchmark_seeds(benchmark_root)
            paths=[directory/f'seed-{seed}/metrics.json' for seed in seeds if (directory/f'seed-{seed}/metrics.json').exists()]
            if len(paths)!=len(seeds):
                pending.append(f"{dataset}/{name}: {len(paths)}/{len(seeds)} final seeds scored")
                continue
            reports=[json.loads(p.read_text()) for p in paths]
            predictions=[pd.read_parquet(p.parent/"test_predictions.parquet").sort_values("pair_id") for p in paths]
            expected=np.sort(benchmark.test)
            if any(not np.array_equal(x.pair_id,expected) for x in predictions):raise ValueError("test identity mismatch in report")
            p=np.stack([x.predicted.to_numpy() for x in predictions])
            frame=benchmark.frame.iloc[expected].copy();frame["predicted"]=p.mean(0)
            report={"per_seed":reports,"mean_seed_metrics":{},"ensemble_metrics":regression_metrics(frame.label,p.mean(0),
                scale=benchmark.manifest["scale"],threshold=benchmark.manifest["classification_threshold"])}
            for metric in ("mse","rmse","mae","concordance_index","pearson","spearman","rm2_deepdta","average_precision"):
                values=[r[metric] for r in reports if r.get(metric) is not None]
                report["mean_seed_metrics"][metric]={"mean":float(np.mean(values)),"SD":float(np.std(values,ddof=1)) if len(seeds)>1 else None} if len(values)==len(seeds) else {"status":"undefined"}
            report["sampling_intervals"]=paired_intervals(frame,p.mean(0))
            report.update(seeds=seeds,selection='explicit user choice; training-fold validation determines duration' if user_selected else 'training-fold validation only',
                validation_fold_ids=confirmation_fold_ids(benchmark_root) if name=='bindra_optimized' else list(range(5)),
                evaluation_phase='user-selected candidate after truncated search' if user_selected else ('post-optimization' if name=='bindra_optimized' else 'initial eligible-configuration benchmark'),
                historically_untouched_test=False,aggregation='equal arithmetic mean in pKd space',source_benchmark_directory=str(directory))
            output_directory=root/directory.relative_to(benchmark_root)
            write_json(output_directory/"summary.json",report)
            frame.to_parquet(output_directory/'ensemble_test_predictions.parquet',index=False)
            for seed,metric,prediction,path in zip(seeds,reports,predictions,paths):
                members.append({'dataset':dataset,'model':name,'seed':seed,**metric})
                write_json(output_directory/f'seed-{seed}'/'source.json',{'metrics_path':str(path),'metrics_sha256':sha256(path),
                    'predictions_path':str(path.parent/'test_predictions.parquet'),'predictions_sha256':sha256(path.parent/'test_predictions.parquet')})
            for metric,summary in report['mean_seed_metrics'].items():seed_means.append({'dataset':dataset,'model':name,'metric':metric,**summary})
            completed[(dataset,name)]=(report,p,frame)
            primary=report['ensemble_metrics']
            own.append({"dataset":dataset,"model":name,"seed_count":len(seeds),"selected_by":choice.get('selected_by'),"evidence":"locally trained, official folds; "+('user choice, validation-derived duration' if user_selected else 'validation selection'),
                "aggregation":'single model' if len(seeds)==1 else 'equal-mean ensemble',
                "MSE":primary['mse'],"MSE_seed_SD":None,"CI":primary['concordance_index'],"CI_seed_SD":None,
                "MSE_sampling_low":report['sampling_intervals'].get('mse',{}).get('low'),"MSE_sampling_high":report['sampling_intervals'].get('mse',{}).get('high'),
                "CI_sampling_low":report['sampling_intervals'].get('concordance_index',{}).get('low'),"CI_sampling_high":report['sampling_intervals'].get('concordance_index',{}).get('high')})
    pd.DataFrame(own).to_csv(root/"bindra_benchmark_summary.csv",index=False)
    pd.DataFrame(members).to_csv(root/'bindra_individual_members.csv',index=False)
    pd.DataFrame(seed_means).to_csv(root/'bindra_seed_mean_secondary.csv',index=False)
    for dataset in benchmark_datasets(root):
        if (dataset,"bindra") in completed and (dataset,"bindra_global") in completed:
            a,p,frame=completed[(dataset,"bindra")];b,q,_=completed[(dataset,"bindra_global")]
            write_json(root/dataset/"cross_attention_contrast.json",paired_intervals(frame,p.mean(0),q.mean(0)))
    if own:literature_figures(root,literature,own)
    review_path=root/"figure_reviews.json"
    reviews=json.loads(review_path.read_text()) if review_path.exists() else {}
    pending_review=[]
    for path in root.rglob("*.sources.json"):
        if {'history','export_history','preflight'} & set(path.relative_to(root).parts):continue
        metadata=json.loads(path.read_text());pdf=path.with_name(path.name.replace(".sources.json",".pdf"))
        if not metadata.get('pdf_sha256'):continue
        if reviews.get(str(pdf.resolve()),reviews.get(str(pdf),{})).get("sha256")!=metadata.get("pdf_sha256"):pending_review.append(str(pdf))
    supporting_complete=(supporting["generator"]["complete"] and supporting["structures"]["complete"] and
        supporting["companion"]["complete"] and supporting["fishing"].get("status")!="pending")
    supporting_deferred=study_amendments(root).get('supporting_experiments_deferred',study_amendments(benchmark_root).get('supporting_experiments_deferred',False))
    scope_complete=bool(supporting_complete) or supporting_deferred
    review_pending=[model['name'] for model in registry['models'] if 'incomplete' in model.get('review_status','')]
    status={"primary_outcome":"DTA prediction performance","completed_final_comparisons":len(own),"pending":pending,
        "initial_configuration_ids":benchmark_configurations(benchmark_root),
        "discontinued_configurations":study_amendments(benchmark_root).get('discontinued_configurations',[]),
        "supporting_experiments_complete":bool(supporting_complete),"supporting_experiments_deferred":supporting_deferred,"figures_pending_visual_review":pending_review,
        "literature_review_pending":review_pending,
        "cross_attention_ablation":"performed" if any(name=="bindra_global" for _,name in completed) else "not performed; cross-attention's predictive contribution is not isolated",
        "frozen_reference_transfer":"removed at user request","baseline_reruns":"not run; reported literature benchmarks used",
        "original_reference_sha256":sha256("runs/random_pair-v2/best.pt") if Path("runs/random_pair-v2/best.pt").exists() else None,"all_experiments_complete":not pending and bool(supporting_complete),
        "active_Davis_scope_complete":not pending and scope_complete,
        "manuscript_artifacts_ready":not pending and scope_complete and not pending_review and not review_pending}
    write_json(root/"report_status.json",status)
    lines=["# BINDRA manuscript study","","Binding INference Design Retrieval and Attention.","",
        f"DTA prediction on Davis pKd is the primary outcome. Final BINDRA is an equal-weight ensemble of {len(benchmark_seeds(benchmark_root))} independently trained models. The initial benchmark uses {len(baseline_benchmark_seeds(benchmark_root))} declared seed(s). Both use the official 5,010-pair test split. Ensemble performance is distinct from mean individual-model performance; member SD is a secondary reproducibility measure.","",
        "Initial and optimized models are separate benchmark phases. The search is frozen before the initial test release; test scores never promote trials, select architectures or choose epochs. The later evaluation is not a historically untouched test.","",
        "Literature values are author-reported; they are not local baseline reproductions. See the registry for split, selection-policy, metric-definition and pretraining differences.","",
        "The global representation ablation is excluded from the active benchmark schedule. Published metrics cannot isolate the contribution of BINDRA cross-attention.","",
        "The frozen-reference transfer arm was removed. The original checkpoint remains preserved.","",
        "## Current execution status","",*['- '+x for x in pending]]
    lines += ['',f"Initial configurations eligible for full validation: {list(benchmark_configurations(benchmark_root))}."]
    lines += [f"Initial selection used five folds. Optimized confirmation uses the fixed fold IDs {list(confirmation_fold_ids(benchmark_root))}; the original-grid control is restricted to the same folds for optimized selection."]
    requested=study_amendments(benchmark_root).get('optimization',{}).get('selected_candidate_id')
    if requested:lines += [f"The user explicitly selected {requested} and stopped the remaining confirmation search. Final training duration comes from its declared validation folds; this is not a completed exhaustive search or an automatic lowest-validation-MSE selection."]
    for item in study_amendments(benchmark_root).get('discontinued_configurations',[]):
        lines += [f"Configuration {item['configuration_id']} was discontinued during training and excluded from selection; all completed and partial attempts remain in the audit."]
    lines += ["",f"Supporting experiments complete: {bool(supporting_complete)}.",
        f"Figures awaiting visual inspection: {len(pending_review)}. Source checksums and PDF previews accompany each figure.",
        "Literature entries flagged as historical transcriptions or unverified protocols still require primary-source review before submission."]
    if own:
        lines += ["","| Dataset | Model | Aggregation | Test MSE (pKd²) | Test CI |","|---|---|---|---:|---:|"]
        lines += [f"| {r['dataset']} | {r['model']} | {r['aggregation']} | {r['MSE']:.5f} | {r['CI']:.5f} |" for r in own]
        lines += ['', 'Dependency-aware bootstrap intervals are sampling uncertainty. Individual members and their mean ± SD are exported separately; neither is an ensemble confidence interval.']
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return root/"REPORT.md"
