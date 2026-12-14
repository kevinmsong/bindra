"""Dependency-aware fishing reanalysis from unchanged, frozen predictions."""
from pathlib import Path
import json
import shutil
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json,timestamp


def refresh(root):
    from bindra.manuscript.ensemble_cases import CasePolicy,screening_metrics,grouped_bootstrap,_fishing_figure
    root=Path(root);directory=root/'fishing'
    source=root/'exposure/fishing_exposure.parquet'
    audited=pd.read_parquet(source)
    policy=CasePolicy(**json.loads((directory/'policy.json').read_text()))
    queries=json.loads((directory/'queries.json').read_text())['queries'];results=[]
    for query in queries:
        folder=directory/query['sequence_sha256'];path=folder/'predictions.parquet'
        pool=pd.read_parquet(path)
        membership=audited[audited.sequence_sha256==query['sequence_sha256']][['candidate_id','series_component']]
        pool=pool.drop(columns=['series_component'],errors='ignore').merge(membership,on='candidate_id',validate='one_to_one',how='left')
        annotation='|'.join(sorted(set(pool.uniprot_primary.dropna().astype(str))))
        query={**query,'case_label':f'Kd fishing | UniProt {annotation}'}
        if pool.series_component.isna().any():raise ValueError('frozen predictions missing audited series identity')
        report=[]
        for setting,tiers in (('measured',('measured_active','measured_weak')),('presumed_decoy',('measured_active','presumed_decoy'))):
            block=pool[pool.tier.isin(tiers)]
            for name in ('ensemble_pKd','seed_assisted_rank_mean','fingerprint_similarity','property_similarity','random_control'):
                row={'target':query['sequence_sha256'],'setting':setting,'method':name,
                    'uniprot_annotation':annotation,
                    **screening_metrics(block.tier=='measured_active',block[name],block.candidate_id),
                    'negative_status':'experimentally measured weak Kd' if setting=='measured' else 'presumed unmeasured controls; not confirmed inactive'}
                if row['status']=='scored':row['bootstrap']=grouped_bootstrap(block,name,iterations=policy.bootstrap_samples,seed=policy.seed)
                report.append(row)
        history=folder/'statistics_history';history.mkdir(exist_ok=True)
        if not (history/'initial_metrics.json').exists():shutil.copyfile(folder/'metrics.json',history/'initial_metrics.json')
        write_json(folder/'metrics.json',{'query':query,'results':report,'statistics_schema':'transitive-components-v2',
            'prediction_sha256':sha256(path),'exposure_reference_sha256':sha256(source),
            'correction':'bootstrap uses full transitive chemical components; predictions, pools and point-estimate definitions unchanged'})
        _fishing_figure(folder,pool,query);results.extend(report)
    write_json(directory/'summary.json',{'ensemble_sha256':json.loads((root/'ensemble.json').read_text())['sha256'],
        'n_queries':len(queries),'results':results,'statistics_schema':'transitive-components-v2','updated_at':timestamp()})
    pd.json_normalize(results).to_csv(directory/'summary.csv',index=False)
    return results


if __name__=='__main__':refresh('runs/manuscript/20261017/ensemble-case-studies')
