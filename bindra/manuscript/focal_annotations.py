"""Preserve original endpoint/construct/source context for the P4N example."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json,sha256


def export(root):
    root=Path(root);folder=root/'focal_fak1'
    manifest=json.loads((folder/'manifest.json').read_text())
    source=Path(manifest['source'])
    if sha256(source)!=manifest['source_sha256']:raise ValueError('FAK1 annotation source changed')
    table=pd.read_parquet(source)
    seeds=table[table.identity_key==manifest['seed_identity']]
    ids=sorted(set(seeds.observation_id))
    columns=['observation_id','endpoint','raw_value_cell','relation_original','p_value','is_exact',
        'sequence_sha256','uniprot_primary','article_doi','pmid','patent_number','pubchem_aid',
        'ph','temp_c','citation_kind','comparability_scope','metadata_confidence','comparability_group_id','replicate_group_id']
    paths=sorted(Path('data/processed/202610/observations').glob('*.parquet'))
    frames=[pd.read_parquet(path,columns=columns,filters=[('observation_id','in',ids)]) for path in paths]
    result=pd.concat(frames,ignore_index=True)
    if set(result.observation_id)!=set(ids) or result.observation_id.duplicated().any():raise ValueError('P4N source observations do not map uniquely')
    result['derived_value_nM']=10.**(9-result.p_value)
    result['value_status']='endpoint-specific annotation; not a pKd test label'
    result.to_parquet(folder/'seed_assay_annotations.parquet',index=False)
    result.to_csv(folder/'seed_assay_annotations.csv',index=False)
    write_json(folder/'seed_assay_annotations.sources.json',{'source':str(source),'source_sha256':sha256(source),
        'curated_sources':[{'path':str(path),'sha256':sha256(path)} for path in paths],
        'endpoint_counts':result.endpoint.value_counts().to_dict(),'n_observations':len(result),
        'raw_unit':'BindingDB endpoint cells in nM; derived_value_nM reconstructed from curated pX',
        'assay_qualification':'retain endpoint, exact construct, original relation, source identifiers and assay-comparability proxy; do not pool assays or infer source-verified delta support',
        'training_scope':'BindingDB partition labels refer to the source cohort; no Ki/IC50 values train affinity heads in the fixed Davis ensemble',
        'interpretation':'Ki/IC50 annotations are not directly interchangeable with pKd predictions'})
    return result


if __name__=='__main__':print(export('runs/manuscript/20261017/ensemble-case-studies').endpoint.value_counts().to_dict())
