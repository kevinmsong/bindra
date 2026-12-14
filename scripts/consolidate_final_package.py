"""Assemble source-linked final tables and a research-package review ledger."""
from pathlib import Path
from importlib import metadata
import json
import platform
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bindra.manuscript.artifacts import write_json,sha256,timestamp


def main():
    import pandas as pd
    from bindra.manuscript.submission_readiness import audit_architecture
    root=ROOT/'runs/manuscript/20261023/final-model-studies'
    source=ROOT/'runs/manuscript/20261018/architecture-generalization'
    tables=root/'tables';tables.mkdir(exist_ok=True);records=[]
    def record(path,inputs,notes):
        records.append({'path':str(path.relative_to(ROOT)),'sha256':sha256(path),
            'sources':[{'path':str(p.relative_to(ROOT)),'sha256':sha256(p)} for p in inputs],'notes':notes})
    frame=pd.read_csv(source/'results.csv');frame=frame[frame.arm.isin(['C-matched','F'])].copy()
    frame.insert(0,'model_role',frame.arm.map({'C-matched':'BINDRA','F':'BINDRA-iBAM'}))
    target=tables/'davis_ensembles.csv';frame.to_csv(target,index=False)
    record(target,[source/'results.csv'],'Each protocol uses its own fitted three-member ensemble. Metrics are ensemble predictions; seed SD and bootstrap intervals are separate exports. MSE scale pKd squared; CI unitless.')
    frame=pd.read_csv(root/'attention/generator/summary_metrics.csv');target=tables/'generator_endpoint_series_seed_summaries.csv';frame.to_csv(target,index=False)
    record(target,[root/'attention/generator/summary_metrics.csv'],'Keep endpoint and primary-stratum fields. mean_seed is equal-query/equal-seed; mean/low/high are series-weighted bootstrap summaries, not the same estimand. Three strict-Kd series limit uncertainty interpretation.')
    rows=[];inputs=[]
    for role in ('primary','attention'):
        path=root/role/'fishing/summary.json';inputs.append(path)
        for row in json.loads(path.read_text())['results']:
            rows.append({'model_role':'BINDRA' if role=='primary' else 'BINDRA-iBAM',
                         **{k:v for k,v in row.items() if k!='bootstrap'},'bootstrap':json.dumps(row.get('bootstrap',{}),sort_keys=True)})
    target=tables/'fishing_all_targets_methods.csv';pd.DataFrame(rows).to_csv(target,index=False)
    record(target,inputs,'Measured-weak and presumed-decoy settings remain separate. Methods receiving seed information are labeled. EF1pct uses the full pool; AP is not trapezoidal PR-AUC. All targets and methods retained.')
    path=root/'attention/structures/panel_results.csv';target=tables/'structural_panel.csv';pd.read_csv(path).to_csv(target,index=False)
    record(target,[path],'30 complexes, ten target groups; contact threshold 4 Angstrom. Contact agreement does not establish causal binding mechanism. Sensitivity, raw maps and numbering mappings are separate exports.')
    path=root/'attention/docking/summary.json';d=json.loads(path.read_text());trials=[s for g in d['generated'] for s in g.get('searches',[])]
    docking={'native_receptors':len(d['native']),'native_receptors_qualified':sum(x['gate']['passed'] for x in d['native']),
        'selected_compounds':len(d['generated']),'preparation_failures':sum('failure' in g for g in d['generated']),
        'prepared_compounds':sum(bool(g.get('searches')) for g in d['generated']),
        'searches':len(trials),'PoseBusters_passes':sum(s['pose_valid'] for s in trials),'search_failures':sum('failure' in s for s in trials)}
    target=tables/'docking_counts.csv';pd.DataFrame([docking]).to_csv(target,index=False)
    record(target,[path],'QC pass count is conditional on successful preparation and counts poses, not independent molecules. No prospective binding or potency claim. All failed preparations and native gates retained.')
    for name in ('docking_compound_instances.csv','docking_pose_checks.csv'):
        target=tables/name
        if not target.is_file():raise FileNotFoundError('Run postprocess_final_docking.py first: '+str(target))
        record(target,[path,ROOT/'scripts/postprocess_final_docking.py'],
               'Compound instances are not necessarily unique chemical identities across arms/seeds. SMILES recovered by sample_id from the frozen source sample exports. Pose QC is conditional on preparation; all failures retained.')
    native=[]
    for case in d['native']:
        for trial in case['searches']:
            native.append({'pdb_id':case['case']['pdb_id'],'component':case['case']['component'],
                'target':case['case']['target'],'search_seed':trial['seed'],
                'top1_RMSD_A':trial['top1_RMSD_A'],'PoseBusters_pass':trial['pose_valid'],
                'receptor_qualified':case['gate']['passed']})
    target=tables/'docking_native_searches.csv';pd.DataFrame(native).to_csv(target,index=False)
    record(target,[path],'Top-ranked symmetry-aware RMSD in receptor frame; <=2 angstrom and overall pose validity in at least two of three search seeds. Failed cases retained.')
    literature=ROOT/'runs/manuscript/20261017/ensemble-case-studies/tables/davis_protocol_qualified.csv'
    target=tables/'davis_literature_protocol_qualified.csv';pd.read_csv(literature).to_csv(target,index=False)
    record(target,[literature,ROOT/'runs/manuscript/20261017/ensemble-case-studies/literature_registry.json'],
           'Primary-source registry frozen through 2026-10-17. Author-reported values only; retain separate protocol groups, selection, pretraining, publication and aggregation qualifications. No external models rerun and no significance test against scalars.')
    write_json(tables/'sources.json',{'at':timestamp(),'tables':records})
    # Human-readable precision and denominator notes accompany exact CSV values.
    bench=pd.read_csv(tables/'davis_ensembles.csv')
    lines=['# BINDRA final-model tables','',
        'Exact values and source hashes are in the adjacent CSV files and `sources.json`.',
        'Seed SD and dependency-aware intervals are separate from ensemble point estimates.','',
        '## Davis prediction ensembles','',
        '| Model | Protocol | Test pairs | MSE (pKd squared) | CI | RMSE (pKd) | MAE (pKd) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in bench.itertuples():
        lines.append(f'| {row.model_role} | {row.protocol} | {row.n_test:,} | {row.mse:.5f} | {row.concordance_index:.5f} | {row.rmse:.5f} | {row.mae:.5f} |')
    lines+=['','MSE/CI are the primary/secondary DTA outcomes; lower MSE and higher CI are better. Each protocol has its own fitted ensemble. Warm results retain the official 5,010-pair indexing. Test values did not select the primary model.','',
        '## Strict Davis-construct Kd generator results','',
        '| Condition | Queries | Seeds | Raw validity (%) | Within-query uniqueness (%) | Scaffold retention (%) | Measured-analog recovery (%) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    metrics=pd.read_csv(tables/'generator_endpoint_series_seed_summaries.csv')
    strict=metrics[metrics.primary_strict_kd]
    for arm,group in strict.groupby('arm',sort=True):
        values=group.set_index('metric').mean_seed
        lines.append(f'| {arm} | 5 | 3 | {100*values["raw_validity"]:.2f} | {100*values["uniqueness"]:.2f} | {100*values["scaffold_retention_over_all_samples"]:.2f} | {100*values["measured_analog_recovery"]:.2f} |')
    lines+=['','Equal-query/equal-seed means; 100 draws/query/run, 9,000 strict-Kd draws, three chemical series. Uniqueness is conditional on valid samples. No repair. High validity does not establish target-specific design benefit. Endpoint/series intervals and non-Kd outcomes remain in the full CSV.','',
        '## Docking attrition','',
        '| Selected compound instances | Preparation failures | Prepared instances | Search poses | Pose QC passed |',
        '|---:|---:|---:|---:|---:|',
        f'| {docking["selected_compounds"]} | {docking["preparation_failures"]} | {docking["prepared_compounds"]} | {docking["searches"]} | {docking["PoseBusters_passes"]} |','',
        'One eligible generated query at 9F3V. Pose QC is conditional on successful preparation (91/105), not 91/90 independent compounds. Compound instances may repeat chemistry across arms/seeds. Native 6YOJ qualifies but has no held-out generated query; native 5Y80 fails. Docking does not establish binding.','',
        '## Full source-linked tables','']
    lines += [f'- [{Path(row["path"]).name}]({Path(row["path"]).name}): {row["notes"]}' for row in records]
    (tables/'TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    environment=root/'environment';environment.mkdir(exist_ok=True)
    packages=sorted({(dist.metadata['Name'],dist.version) for dist in metadata.distributions() if dist.metadata.get('Name')})
    write_json(environment/'versions.json',{'at':timestamp(),'python':sys.version,'platform':platform.platform(),
        'packages':[{'name':name,'version':version} for name,version in packages],
        'note':'Package names/versions only; credential-bearing direct-install URLs are excluded. External encoder/data access and redistribution conditions require separate release review.'})
    archive=root/'source_snapshot.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for directory in ('bindra','scripts','tests'):
            for file in sorted((ROOT/directory).rglob('*')):
                if file.is_file() and file.suffix in ('.py','.ps1','.sh','.html','.cjs') and '__pycache__' not in file.parts:
                    bundle.write(file,file.relative_to(ROOT))
        bundle.write(ROOT/'pyproject.toml','pyproject.toml')
        for file in sorted((ROOT/'docs').rglob('*.md')):
            if 'archive' not in file.parts:bundle.write(file,file.relative_to(ROOT))
    review=json.loads((root/'qa/final-figure-audit.json').read_text());integrity=json.loads((root/'qa/generator-integrity.json').read_text())
    architecture=audit_architecture(ROOT,deep=True)
    ledger={'at':timestamp(),'computations_complete':True,'generator_integrity_passed':integrity['passed'],
        'figures_reviewed':review['passing'],'figures_expected':review['figures'],'architecture_passed':architecture['passed'],
        'tables_consolidated':len(records),'tables_sources':str((tables/'sources.json').relative_to(ROOT)),
        'results_notes':{'path':'docs/manuscript/FINAL_MODEL_RESULTS_NOTES.md','sha256':sha256(ROOT/'docs/manuscript/FINAL_MODEL_RESULTS_NOTES.md')},
        'source_snapshot_sha256':sha256(archive),'research_package_review':'final cross-checks pending',
        'journal_submission_ready':False,
        'remaining':['Cross-check final narrative/table wording and reproducibility instructions against the consolidated sources.',
                     'Journal selection, author/funding/conflict declarations, persistent release/access and licensing are separate submission requirements.'],
        'scientific_limits':['Literature-only comparisons are protocol-qualified; no universal SOTA/statistical superiority claim.',
            'Screening results are mixed; FAK1 Kd pool is exploratory.',
            'Strict-Kd known-analog recovery is zero in every generator condition; target-design benefit is unestablished.',
            'Docking covers one eligible generated-query receptor after gate failures; geometry plausibility is not experimentally confirmed binding.']}
    write_json(root/'research_package_review.json',ledger)
    write_json(root/'review_progress.json',{'at':timestamp(),'state':'final_narrative_table_check',
        'figures_reviewed':review['passing'],'figures_expected':review['figures'],'generator_integrity_passed':integrity['passed'],
        'architecture_passed':architecture['passed'],'tables_consolidated':len(records),'worker_needed':False})
    print(json.dumps({k:ledger[k] for k in ('figures_reviewed','figures_expected','tables_consolidated','architecture_passed','generator_integrity_passed')}))


if __name__=='__main__':main()
