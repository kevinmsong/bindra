"""Check frozen evidence; recording an inspected research review is explicit."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bindra.manuscript.artifacts import sha256,timestamp,write_json

STUDY=ROOT/'runs/manuscript/20261023/final-model-studies'
SOURCE=ROOT/'runs/manuscript/20261018/architecture-generalization'
SEEDS=[20261001,20261002,20261003]


def equal(actual,expected,label):
    import numpy as np
    if not np.allclose(actual,expected,rtol=1e-12,atol=1e-12,equal_nan=True):
        raise ValueError(label+': numeric disagreement')


def validate_order(actual,expected,label):
    import numpy as np
    if not np.array_equal(actual,expected):raise ValueError(label+': order/identity mismatch')


def verify_record(record):
    path=Path(record['path']);path=path if path.is_absolute() else ROOT/path
    if not path.is_file() or sha256(path)!=record['sha256']:
        raise ValueError('missing/changed evidence: '+str(path))


def evidence_files(root):
    """Prune large reconstructable caches before traversal, not after."""
    excluded={'features','condition_cache','graph_cache','logs','history','__pycache__','pause_history'}
    mutable={'artifact_inventory.json','research_package_review.json','review_progress.json',
             'status.json','acceptance.json','final-package-check.json'}
    for directory,folders,files in os.walk(root):
        folders[:]=sorted(set(folders)-excluded)
        for name in sorted(files):
            if name in mutable or name.endswith('.lock'):continue
            yield Path(directory)/name


def main(record=False):
    import numpy as np
    import pandas as pd
    from bindra.manuscript.protocol import load_benchmark,regression_metrics
    from bindra.manuscript.ensemble_results import clustered_interval
    from bindra.manuscript.submission_readiness import audit_figures,audit_architecture
    from scripts.review_final_artifacts import integrity
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    root=STUDY;checks={};print('Checking frozen models, official folds and metrics...',flush=True)
    benchmark=load_benchmark('davis')
    # Released fold membership is authoritative; frozen exports sort those
    # indices instead of following the arbitrary order within test_fold.txt.
    official=benchmark.frame.iloc[np.sort(benchmark.test)]
    table=pd.read_csv(root/'tables/davis_ensembles.csv')
    selection=read(SOURCE/'experiments/davis/warm/validation_confirmation/selection.json')
    assert selection['winner']=='C-matched'
    equal(selection['arms']['C-matched']['mean_validation_mse'],0.21528089391852664,'primary validation')
    equal(selection['arms']['F']['mean_validation_mse'],0.22460644829208481,'attention validation')
    for role,arm in [('primary','C-matched'),('attention','F')]:
        branch=root/role;manifest=read(branch/'ensemble.json')
        assert manifest['arm']==arm and manifest['aggregation']=='arithmetic_mean_pKd' and manifest['endpoint']=='Kd'
        assert [m['seed'] for m in manifest['members']]==SEEDS
        verify_record({'path':manifest['ligand_checkpoint'],'sha256':manifest['encoder_contract']['ligand_checkpoint_sha256']})
        predictions=pd.read_parquet(branch/'verification/ensemble_test_predictions.parquet')
        assert len(predictions)==5010 and not predictions.pair_id.duplicated().any()
        validate_order(predictions.official_pair_index.to_numpy(),official.pair_id.to_numpy(),role+' official folds')
        validate_order(predictions.pair_id.to_numpy(),np.array(['davis:'+str(i) for i in official.pair_id]),role+' pair identifiers')
        equal(predictions.label,official.label,role+' official labels')
        members=[]
        for member in manifest['members']:
            verify_record(member)
            frame=pd.read_parquet(Path(member['path']).parent/'test_predictions.parquet')
            validate_order(frame.pair_id,predictions.pair_id,role+' member ordering')
            equal(frame.label,predictions.label,role+' member labels');members.append(frame.predicted.to_numpy())
        equal(predictions.predicted,np.stack(members).mean(axis=0),role+' arithmetic pKd ensemble')
        recomputed=regression_metrics(predictions.label,predictions.predicted,scale='pKd',threshold=7.0)
        frozen=read(branch/'verification/complete.json')
        assert frozen['complete'] and all(m['bitwise_equal'] for m in frozen['members'])
        row=table[(table.arm==arm)&(table.protocol=='warm')].iloc[0]
        for name,value in recomputed.items():
            if isinstance(value,(float,int)):
                equal(value,frozen['ensemble_metrics'][name],role+' verified '+name)
                if name in row.index:equal(value,row[name],role+' table '+name)
        checks[role]={'n':5010,'MSE':recomputed['mse'],'CI':recomputed['concordance_index'],
                      'ensemble_sha256':manifest['sha256'],'six_member_reproduction':'bitwise in replacement session; historical BF16 differences preserved'}
    identity=read(root/'execution_identity.json')
    for path,digest in identity['implementation_sha256'].items():verify_record({'path':path,'sha256':digest})
    verify_record({'path':'bindra/manuscript/followup_training.py','sha256':'e0412b1e83cddf3412775a2348dd30909b255aa2c456c7655448f15f3357ac24'})
    checks['frozen_sources']='all execution identities and original affinity training source unchanged'

    print('Checking all generator draws and headline denominators...',flush=True)
    generated=integrity(root,record=False)
    checks['generator_integrity']={k:generated[k] for k in ('passed','trained_runs','query_runs','draws')}
    queries=pd.read_parquet(root/'attention/generator/queries.parquet')
    assert len(queries)==50 and queries.endpoint.value_counts().to_dict()=={'IC50':27,'Ki':18,'Kd':5}
    strictq=queries[queries.primary_strict_kd]
    assert len(strictq)==5 and strictq.series_component.nunique()==3
    assert not queries.ligand_pretraining_exposed.any() and not queries.davis_supervised_chemistry_exposed.any()
    metrics=pd.read_csv(root/'attention/generator/query_metrics.csv')
    strict=metrics[metrics.primary_strict_kd]
    assert len(metrics)==900 and len(strict)==90 and strict.n_samples.sum()==9000
    assert (metrics.n_samples==100).all() and (metrics.raw_validity==metrics.repaired_validity).all()
    assert (strict.raw_validity==1).all() and (strict.scaffold_retention_over_all_samples==1).all()
    assert (strict.measured_analog_recovered==0).all() and (strict.measured_analog_recovery==0).all()
    equal(strict[strict.arm=='structured'].uniqueness.mean(),.9926666666666666,'strict uniqueness')
    overall=metrics[metrics.arm=='structured'].groupby('seed').raw_validity.mean().mean()
    equal(overall,.8836666666666667,'structured all-query validity')
    qc=read(root/'attention/generator/graph_qc.json');assert qc['counts']=={'train':41682,'val':24819}
    checks['generator_headlines']={'strict_queries':5,'strict_series':3,'strict_draws':9000,
        'strict_recovered':0,'structured_overall_raw_validity':overall,'repair':'none'}
    panel=pd.read_csv(root/'tables/structural_panel.csv')
    interval=clustered_interval(panel,'AP_difference','target')
    assert len(panel)==30 and panel.target.nunique()==10
    for name,value in {'mean':.05966709922890119,'low':.03083640625250488,'high':.09449386835014852}.items():
        equal(interval[name],value,'structural '+name)
    checks['structural_interval']=interval
    selected=pd.read_csv(root/'tables/docking_compound_instances.csv');poses=pd.read_csv(root/'tables/docking_pose_checks.csv')
    counts=pd.read_csv(root/'tables/docking_counts.csv').iloc[0]
    assert len(selected)==90 and selected.prepared.sum()==35 and len(poses)==105 and poses.pose_valid.sum()==91
    assert counts.preparation_failures==55 and counts.search_failures==0
    assert selected['case'].nunique()==1 and selected['query'].nunique()==1
    checks['docking']={'selected_instances':90,'prepared_instances':35,'preparation_failures':55,
        'poses':105,'QC_passes':91,'unique_exact_SMILES':selected.smiles.nunique(),
        'generated_receptors':1,'heldout_queries':1}

    print('Checking table provenance, figures, architecture and archive...',flush=True)
    table_records=read(root/'tables/sources.json')['tables'];assert len(table_records)==9
    for entry in table_records:
        verify_record(entry)
        for source in entry['sources']:verify_record(source)
    source_table=pd.read_csv(SOURCE/'results.csv');source_table=source_table[source_table.arm.isin(['C-matched','F'])]
    pd.testing.assert_frame_equal(table.drop(columns='model_role'),source_table.reset_index(drop=True))
    figures={role:audit_figures(root/role,ROOT,deep=True) for role in ('primary','attention')}
    flat=[r for records in figures.values() for r in records]
    failures=[r for r in flat if not r['passed']]
    if failures:raise ValueError('figure checks failed: '+str(failures))
    required={str((ROOT/Path(p)).resolve()) for p in read(root/'acceptance.json')['figure_review_required']}
    observed={str(Path(r['path']).resolve()) for r in flat}
    assert required==observed and len(flat)==76
    architecture=audit_architecture(ROOT,deep=True)
    if not architecture['passed']:raise ValueError(str(architecture))
    archive=root/'source_snapshot.zip'
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for name in bundle.namelist():
            file=ROOT/name
            if not file.is_file() or hashlib.sha256(bundle.read(name)).hexdigest()!=sha256(file):
                raise ValueError('source archive differs from current file: '+name)
    checks['tables']={'count':len(table_records),'all_sources_verified':True}
    checks['figures']={'count':len(flat),'all_passed':True,'architecture_passed':True}
    checks['source_archive']={'sha256':sha256(archive),'matches_current_source':True}
    notes=ROOT/'docs/manuscript/FINAL_MODEL_RESULTS_NOTES.md'
    methods=ROOT/'docs/manuscript/FINAL_MODEL_METHODS.md'
    checks['narrative_evidence']=[{'path':str(p.relative_to(ROOT)),'sha256':sha256(p)} for p in
        [notes,methods,ROOT/'docs/manuscript/EVIDENCE_AND_CLAIMS.md',ROOT/'docs/manuscript/REPRODUCIBILITY.md']]
    inventory_path=root/'artifact_inventory.json'
    if record:
        print('Hashing the final evidence inventory (caches excluded)...',flush=True)
        records=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in evidence_files(root)]
        # External frozen benchmark/encoder assets are dependencies, not duplicated payloads.
        dependencies=[]
        for role in ('primary','attention'):
            manifest=read(root/role/'ensemble.json')
            dependencies.extend(manifest['members'])
            dependencies.append({'path':manifest['ligand_checkpoint'],'sha256':manifest['encoder_contract']['ligand_checkpoint_sha256']})
        dependencies.extend({'path':p,'sha256':v} for p,v in identity['implementation_sha256'].items())
        write_json(inventory_path,{'at':timestamp(),'scope':'Replacement study evidence, source snapshot and review records; reconstructable caches and mutable dashboard/review ledgers excluded.',
            'files':records,'external_dependencies':dependencies,'public_release':False})
    else:
        inventory=read(inventory_path)
        for item in inventory['files']+inventory['external_dependencies']:verify_record(item)
    checks['inventory']={'path':str(inventory_path.relative_to(ROOT)),'sha256':sha256(inventory_path)}
    result={'at':timestamp(),'passed':True,'checks':checks,'journal_submission_ready':False}
    if record:
        write_json(root/'qa/final-package-check.json',result)
        ledger=read(root/'research_package_review.json')
        ledger.update(at=timestamp(),research_package_review='passed',research_package_complete=True,
            figures_reviewed=len(flat),figures_expected=len(flat),tables_consolidated=len(table_records),
            results_notes=checks['narrative_evidence'][0],source_snapshot_sha256=sha256(archive),
            research_checks=str((root/'qa/final-package-check.json').relative_to(ROOT)),
            artifact_inventory_sha256=sha256(inventory_path),
            reviewer='Codex: numeric/source cross-check and exact-render review',
            review_notes='Current primary/attention identities, official fold order, arithmetic and metrics; all 18/900/90000 generator artifacts; strict-Kd negative finding; docking attrition/conditional denominators; ten-group structural interval; all table source hashes; all 76 figure exports; current source archive. Narrative, selection and limitations manually read and reconciled.',
            remaining=['Journal selection, author/funding/conflict declarations, public deposit/access and licensing, and final journal-specific manuscript/submission files.'])
        write_json(root/'research_package_review.json',ledger)
        write_json(root/'review_progress.json',{'at':timestamp(),'state':'research_package_complete',
            'figures_reviewed':len(flat),'figures_expected':len(flat),'tables_consolidated':len(table_records),
            'generator_integrity_passed':True,'architecture_passed':True,'worker_needed':False,
            'journal_submission_ready':False})
        acceptance=read(root/'acceptance.json');acceptance.update(research_package_complete=True,manuscript_ready=False,
            readiness_note='Reviewed research package complete; journal-specific submission requirements remain separate.')
        write_json(root/'acceptance.json',acceptance)
        state=read(root/'status.json');state.update(state='research_package_complete',active_step=None,
            research_review_finished_at=timestamp());write_json(root/'status.json',state)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--record-review',action='store_true')
    main(parser.parse_args().record_review)
