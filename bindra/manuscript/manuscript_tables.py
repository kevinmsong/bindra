"""Consistently formatted, protocol-separated Davis manuscript tables."""
from pathlib import Path
import json
import pandas as pd


def build(root):
    root=Path(root);directory=root/'tables';directory.mkdir(exist_ok=True)
    registry=json.loads((root/'literature_registry.json').read_text())
    ensemble=json.loads((root/'ensemble.json').read_text())
    summary=json.loads((Path(ensemble['benchmark_root'])/'davis/optimization/final/summary.json').read_text())
    metrics=summary['ensemble_metrics'];rows=[]
    for model in registry['models']:
        values=model.get('davis',{})
        if not model.get('include_primary_numeric_comparison') or values.get('mse') is None or values.get('ci') is None:continue
        rows.append({'method':model['name'],'year':model['year'],'publication_status':model['publication_status'],
            'protocol_group':model['comparison_group'],'MSE_pKd_squared':values['mse'],'MSE_reported_SD':values.get('mse_sd'),
            'CI':values['ci'],'CI_reported_SD':values.get('ci_sd'),'source':model['source'],
            'evidence':'author-reported primary table','aggregation':model['aggregation'],
            'external_data_inputs':model['pretraining'],'selection_policy':model['selection_policy'],
            'split_note':model.get('split_note',model.get('split_verification','See registry'))})
    rows.append({'method':'BINDRA ensemble','year':2026,'publication_status':'this study',
        'protocol_group':'official_fold_files_verified_selection_qualified','MSE_pKd_squared':metrics['mse'],'CI':metrics['concordance_index'],
        'source':str(root/'verification/ensemble_test_predictions.parquet'),'evidence':'locally evaluated fixed ensemble',
        'aggregation':'equal mean of three pKd prediction vectors; metric averaging is separate',
        'external_data_inputs':'649364 eligible BindingDB training ligands, five self-supervised epochs; pretrained ESM-C600M',
        'selection_policy':'validation-only duration; user-fixed candidate000; historical test exposure disclosed',
        'split_note':'official DeepDTA setting1: 5010 test pairs; exact published indexing order'})
    frame=pd.DataFrame(rows);frame.to_csv(directory/'davis_protocol_qualified.csv',index=False)
    def number(value,sd=None):
        return f'{value:.3f}'+(f' ± {sd:.3f}' if sd is not None and pd.notna(sd) else '')
    lines=['# Davis benchmark comparisons','',
        'Primary BINDRA result: MSE **0.19841 pKd²**, CI **0.90714**, 5,010 official test pairs; equal-weight three-model prediction ensemble.',
        '', 'Published values below are primary-table transcriptions, not local model reruns. Each protocol group is a separate comparison context. ± denotes author-reported SD; absence of SD means none was verified, not zero variance.','']
    for group,block in frame.groupby('protocol_group',sort=True):
        lines += ['## '+group.replace('_',' '),'',
            '| Method | Year | Publication status | MSE ↓ (pKd²) | CI ↑ | Source |',
            '|---|---:|---|---:|---:|---|']
        for row in block.sort_values(['year','method']).to_dict('records'):
            label='**BINDRA ensemble**' if row['method']=='BINDRA ensemble' else row['method']
            source='[Frozen predictions](../verification/ensemble_test_predictions.parquet)' if row['method']=='BINDRA ensemble' else f"[Primary source]({row['source']})"
            status=row['publication_status'].lower()
            status='This study' if status=='this study' else 'Peer reviewed' if 'peer-reviewed' in status else 'Preprint' if 'preprint' in status else 'Unverified'
            lines.append(f"| {label} | {row['year']} | {status} | {number(row['MSE_pKd_squared'],row.get('MSE_reported_SD'))} | {number(row['CI'],row.get('CI_reported_SD'))} | {source} |")
        lines += ['']
    lines += ['## Protocol and uncertainty notes','',
        '- Verified official fold files do not establish identical selection or preprocessing. Released GraphDTA, MGraphDTA and DeepDTAGen scripts include test-based checkpoint selection; this does not establish the provenance of every published table. BINDRA uses validation-only selection.',
        '- SSM-DTA uses a separate random70/10/20 protocol; NHGNN-DTA and ProSmith use separate random80/10/10 protocols. These are not the canonical 5,010-pair test.',
        '- Predicted contacts, all-atom structures and affinity-derived graphs are additional resources. Entries using them remain separate from the sequence/ligand input comparison.',
        '- BINDRA uses external ligand/protein pretraining and three averaged predictions. Its aggregation and resource access differ from many reported scalar baselines.',
        '- BINDRA member metrics and seed SD remain separate from the ensemble result and dependency-aware sampling intervals. No significance test against published scalar results is claimed.',
        '- Full publication status, preprocessing, inputs, external data, selection policy and split evidence appear in the linked registry and machine-readable table. Unverified historical transcriptions are excluded from this quantitative table.',
        '', 'See ../LITERATURE_REVIEW.md, ../bindra_seed_mean_secondary.csv and ../bindra_individual_members.csv for related evidence and limitations.','']
    (directory/'davis_protocol_qualified.md').write_text('\n'.join(lines),encoding='utf-8')
    return directory/'davis_protocol_qualified.md'
