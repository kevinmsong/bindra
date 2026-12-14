"""FAK1/P4N exploratory case, separate from eligible primary fishing panels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json,timestamp


def prepare(root):
    from bindra.manuscript.ensemble_cases import classification_table,lock_json
    from bindra.manuscript.ensemble_exposure import reference
    from bindra.data.bindingdb.standardize import standardize_smiles
    root=Path(root);folder=root/'focal_fak1';folder.mkdir(exist_ok=True)
    source=Path('runs/manuscript/20261012/fak1_observations.parquet')
    frame=pd.read_parquet(source)
    if (folder/'manifest.json').exists():
        previous=json.loads((folder/'manifest.json').read_text())
        if previous['source_sha256']!=sha256(source) or previous['classified_sha256']!=sha256(folder/'classified.parquet'):
            raise ValueError('frozen focal-case inputs changed')
    mapping=json.loads((root/'structures/6YOJ_P4N/mapping.json').read_text())
    seed=standardize_smiles(mapping['smiles'])
    reference_table=reference(root).set_index('identity_key')
    observations=frame[(frame.cold_partition=='test') & frame.is_exact & frame.primary_regression_eligible].copy()
    observations=observations[observations.identity_key!=seed.identity_key]
    write_json(folder/'endpoint_shortfalls.json',{'heldout_exact_eligible_observations':{
        endpoint:int((observations.endpoint==endpoint).sum()) for endpoint in ('Kd','Ki','IC50')},
        'Ki':'insufficient held-out data; no pKi affinity head is trained',
        'IC50':'assay-qualified annotations only; not pooled with Kd truth or scored as pIC50',
        'primary_fishing':'FAK1 does not meet 10-active/10-weak Kd eligibility'})
    counts=[]
    for (endpoint,target),block in observations.groupby(['endpoint','sequence_sha256']):
        grouped=block.groupby('identity_key').p_value.agg(['min','max','count'])
        counts.append({'endpoint':endpoint,'construct':target,'unique_ligands':len(grouped),
            'measured_active':int((grouped['min']>=7).sum()),'measured_weak':int((grouped['max']<=5).sum()),
            'intermediate_or_discordant':int(((grouped['min']<7)&(grouped['max']>5)).sum())})
    classified=classification_table(observations)
    chosen=sorted((row for row in counts if row['endpoint']=='Kd'),key=lambda row:(-row['unique_ligands'],row['construct']))
    if not chosen:raise ValueError('no exploratory measured FAK1 Kd construct')
    target=chosen[0]['construct']
    table=classified[classified.sequence_sha256==target].copy()
    for column in ('pretraining_component_exposed','davis_component_exposed'):
        table[column]=table.identity_key.map(reference_table[column])
        if table[column].isna().any():raise ValueError('FAK1 chemical exposure coverage incomplete')
    table['candidate_id']=table.identity_key
    table.to_parquet(folder/'classified.parquet',index=False)
    observations.to_parquet(folder/'assay_observations.parquet',index=False)
    manifest={'source':str(source),'source_sha256':sha256(source),'target_construct':target,
        'seed_smiles':mapping['smiles'],'seed_identity':seed.identity_key,'coverage':counts,'primary_endpoint':'Kd',
        'status':'exploratory; fewer than 10 measured actives/weak compounds; excluded from primary fishing summary',
        'seed_pretraining_component_exposed':bool(reference_table.loc[seed.identity_key,'pretraining_component_exposed']) if seed.identity_key in reference_table.index else None,
        'affinity_output':'pKd only; Ki/IC50 observations retained as assay-qualified annotations, not pKd truth',
        'source_structure':'https://www.rcsb.org/structure/6YOJ','bindingdb_assay_scope':'recorded comparability proxies; not source-verified same-assay potency differences',
        'selection':'highest measured Kd ligand coverage, construct hash tie break; thresholds 7/5 unchanged; no predictions',
        'prospective_status':'retrospective, exposure annotated; not a chemically untouched test',
        'classified_sha256':sha256(folder/'classified.parquet')}
    lock_json(folder/'manifest.json',manifest)
    return manifest


def score(session,root):
    from bindra.manuscript.ensemble_cases import _similarity_and_properties,screening_metrics,_fishing_figure
    root=Path(root);folder=root/'focal_fak1'
    manifest=json.loads((folder/'manifest.json').read_text()) if (folder/'manifest.json').exists() else prepare(root)
    if manifest['classified_sha256']!=sha256(folder/'classified.parquet'):raise ValueError('focal candidate identity changed')
    if (folder/'complete.json').exists():
        previous=json.loads((folder/'complete.json').read_text())
        if previous['ensemble_sha256']!=session.checksum or previous['prediction_sha256']!=sha256(folder/'predictions.parquet'):
            raise ValueError('focal prediction provenance mismatch')
        return previous
    from bindra.generation.analog import sequences
    pool=pd.read_parquet(folder/'classified.parquet')
    pool=pool[pool.tier.isin(['measured_active','measured_weak'])].copy()
    output=session.predict_many_details(sequences()[manifest['target_construct']],pool.standardized_smiles.tolist())
    pool['ensemble_pKd']=output['mean'];pool['ensemble_member_sd']=output['member_sd']
    for i,values in enumerate(output['member_predictions'],1):pool[f'member_{i}_pKd']=values
    pool['fingerprint_similarity'],pool['property_similarity']=_similarity_and_properties(pool.standardized_smiles,manifest['seed_smiles'])
    pool['seed_assisted_rank_mean']=(pool.ensemble_pKd.rank(pct=True)+pool.fingerprint_similarity.rank(pct=True))/2
    import hashlib
    pool['random_control']=[int(hashlib.sha256(f'20261001:{identity}'.encode()).hexdigest()[:12],16)/16**12 for identity in pool.identity_key]
    pool.to_parquet(folder/'predictions.parquet',index=False);pool.to_csv(folder/'predictions.csv',index=False)
    results=[{'method':name,**screening_metrics(pool.tier=='measured_active',pool[name],pool.candidate_id)}
        for name in ('ensemble_pKd','seed_assisted_rank_mean','fingerprint_similarity','property_similarity','random_control')]
    write_json(folder/'metrics.json',{'results':results,'status':manifest['status'],'assay_scope':manifest['bindingdb_assay_scope']})
    _fishing_figure(folder,pool,{**manifest,'case_label':'FAK1–P4N | exploratory Kd retrieval; primary coverage threshold not met'})
    report={'complete':True,'at':timestamp(),'ensemble_sha256':session.checksum,'prediction_sha256':sha256(folder/'predictions.parquet'),
        'status':manifest['status'],'n_measured_candidates':len(pool)}
    write_json(folder/'complete.json',report);return report


if __name__=='__main__':print(prepare('runs/manuscript/20261017/ensemble-case-studies'))
