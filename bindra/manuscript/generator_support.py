"""Freeze measured-analog chemical support before generator outcomes exist."""
from pathlib import Path
import json
import pandas as pd
from bindra.generation.analog import aligned_graphs
from bindra.manuscript.artifacts import write_json,sha256,timestamp


def prepare(root):
    root=Path(root);directory=root/'generator'
    query_path=directory/'queries.parquet';pair_path=directory/'cohort/analog_pairs.parquet'
    destination=directory/'measured_analog_support.parquet'
    if destination.exists():
        manifest=json.loads(destination.with_suffix('.json').read_text())
        if manifest['query_sha256']!=sha256(query_path) or manifest['pair_sha256']!=sha256(pair_path) or manifest['table_sha256']!=sha256(destination):
            raise ValueError('frozen analog-support reference changed')
        return pd.read_parquet(destination)
    pairs=pd.read_parquet(pair_path);queries=pd.read_parquet(query_path);records=[]
    for query in queries.itertuples():
        measured=pairs[(pairs.partition=='test')&(pairs.sequence_sha256==query.sequence_sha256)&
            (pairs.endpoint==query.endpoint)&(pairs.seed_identity==query.seed_identity)&
            (pairs.comparability_group_id==query.comparability_group_id)]
        for product in sorted(set(measured.product_smiles)):
            reason=None
            try:aligned_graphs(query.seed_smiles,product,max_atoms=64)
            except (ValueError,RuntimeError) as exc:reason=str(exc)
            records.append({'query':query.pair_id,'endpoint':query.endpoint,'product_smiles':product,
                'chemical_support_eligible':reason is None,'exclusion_reason':reason})
    frame=pd.DataFrame(records);frame.to_parquet(destination,index=False)
    frame.to_csv(destination.with_suffix('.csv'),index=False)
    write_json(destination.with_suffix('.json'),{'query_sha256':sha256(query_path),'pair_sha256':sha256(pair_path),
        'table_sha256':sha256(destination),'at':timestamp(),'rows':len(frame),
        'eligible':int(frame.chemical_support_eligible.sum()),
        'policy':'64-atom cap; preserved mapped seed scaffold; current element/charge/explicit-H and stereochemistry support; same rules as training graph QC',
        'outcomes_inspected':False,'affinity_models_fitted_for_this_check':False,
        'prepared_before_any_study_fit':not any(directory.glob('*/seed-*/last.pt')),
        'metric_policy':'retain recovery over all cohort analogs; report support-qualified recovery separately as a secondary diagnostic, never silently change the denominator'})
    return frame


if __name__=='__main__':
    frame=prepare('runs/manuscript/20261017/ensemble-case-studies')
    print({'measured_analogs':len(frame),'chemically_supported':int(frame.chemical_support_eligible.sum())})
