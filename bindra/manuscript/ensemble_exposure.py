"""Chemical-component and construct/family exposure audits for case-study data."""
from pathlib import Path
import gzip
import hashlib
import json
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json


def attach_exposure(pools,table,columns):
    """Independently join complete reference flags; verify any existing annotations."""
    lookup=table.set_index('identity_key')
    for column in set(columns)&set(pools.columns):
        expected=pools.identity_key.map(lookup[column]);annotated=pools[column].notna()
        if expected.isna().any() or not (pools.loc[annotated,column].to_numpy()==expected[annotated].to_numpy()).all():
            raise ValueError('prepared fishing exposure annotation disagrees with full reference: '+column)
    exposure=pools.drop(columns=[c for c in columns if c in pools]).merge(table[['identity_key',*columns]],on='identity_key',how='left',validate='many_to_one')
    if exposure[columns].isna().any().any():raise ValueError('fishing exposure coverage incomplete')
    return exposure


def reference(root):
    from bindra.generation.ensemble_cohorts import chemical_components
    from bindra.manuscript.protocol import load_benchmark
    from bindra.data.bindingdb.standardize import standardize_smiles
    from rdkit import Chem
    root=Path(root);directory=root/'exposure';directory.mkdir(parents=True,exist_ok=True)
    path=directory/'chemical_reference.parquet'
    manifest=json.loads(Path('runs/manuscript/20261012/broad-esmc-last/broad_corpus.json').read_text())
    if path.exists():
        audit=json.loads((directory/'reference.json').read_text())
        if sha256(path)!=audit['reference_sha256'] or manifest['molecules_sha256']!=audit['pretraining_corpus_sha256']:
            raise ValueError('exposure reference changed')
        return pd.read_parquet(path)
    with gzip.open(manifest['molecules_file'],'rt') as handle:pretrained={s.strip() for s in handle}
    paths=sorted(Path('data/processed/202610/ligands').glob('*.parquet'))
    columns=['standardized_smiles','identity_key','leakage_key','scaffold_key','status']
    ligands=pd.concat([pd.read_parquet(p,columns=columns) for p in paths],ignore_index=True)
    ligands=ligands[ligands.status=='OK'].drop(columns='status')
    components=chemical_components(ligands)
    ligands['series_component']=ligands.identity_key.map(components)
    keys={key:set() for key in ('identity_key','leakage_key','scaffold_key')}
    benchmark=load_benchmark('davis')
    for smiles in benchmark.frame.smiles.unique():
        mol=Chem.MolFromSmiles(smiles)
        candidates=[standardize_smiles(smiles)]
        if mol is not None:candidates.extend(standardize_smiles(Chem.MolToSmiles(f)) for f in Chem.GetMolFrags(mol,asMols=True))
        for item in candidates:
            if item.ok:
                for key in keys:keys[key].add(getattr(item,key))
    pre_components=set(ligands.loc[ligands.standardized_smiles.isin(pretrained),'series_component'])
    ligands['pretraining_component_exposed']=ligands.series_component.isin(pre_components)
    for key,values in keys.items():ligands['davis_'+key+'_exposed']=ligands[key].isin(values)
    exposed=ligands[[f'davis_{k}_exposed' for k in keys]].any(axis=1)
    supervised_components=set(ligands.loc[exposed,'series_component'])
    ligands['davis_component_exposed']=ligands.series_component.isin(supervised_components)
    ligands.drop_duplicates('identity_key').to_parquet(path,index=False)
    write_json(directory/'reference.json',{'reference_sha256':sha256(path),'pretraining_corpus_sha256':manifest['molecules_sha256'],
        'ligand_sources':[{'path':str(p),'sha256':sha256(p)} for p in paths],'davis_manifest':benchmark.manifest,
        'policy':'exact identity, normalized parent and transitive Murcko/parent components; multicomponent Davis fragments included',
        'protein_pretraining_exposure':'historical ESM-C sequence exposure unknown'})
    return pd.read_parquet(path)


def target_audit(sequence, benchmark_sequences):
    from bindra.data.homology import align_pair
    if sequence in benchmark_sequences:return {'davis_construct_exposed':True,'davis_family_exposed':True,'maximum_qualifying_identity':1.}
    best=0.;qualified=0
    for other in benchmark_sequences:
        result=align_pair(sequence,other)
        if result.coverage>=.8:
            best=max(best,result.identity)
            qualified+=int(result.identity>=.4)
    return {'davis_construct_exposed':False,'davis_family_exposed':qualified>0,'maximum_qualifying_identity':best,
        'family_policy':'semi-global identity>=0.40 and aligned coverage>=0.80 of shorter construct; not whole-pretraining exposure'}


def audit(root):
    from bindra.manuscript.protocol import load_benchmark
    from bindra.data.bindingdb.standardize import standardize_smiles
    root=Path(root);table=reference(root);benchmark=load_benchmark('davis')
    target_sequences=set(benchmark.frame.sequence)
    columns=['pretraining_component_exposed','davis_identity_key_exposed','davis_leakage_key_exposed','davis_scaffold_key_exposed','davis_component_exposed','series_component']
    lookup=table.set_index('identity_key');targets={};records=[]
    for path in (root/'structures').glob('*/mapping.json'):
        metadata=json.loads(path.read_text());item=standardize_smiles(metadata['smiles'])
        if not item.ok:raise ValueError('structure ligand exposure cannot be mapped')
        if item.identity_key in lookup.index:chemical=lookup.loc[item.identity_key,columns].to_dict()
        else:
            parent=table[(table.leakage_key==item.leakage_key)|(table.scaffold_key==item.scaffold_key)]
            chemical={key:bool(parent[key].any()) for key in columns if key!='series_component'}
            chemical['series_component']=parent.series_component.iloc[0] if len(parent) else None
            chemical['exact_ligand_absent_from_BindingDB_reference']=True
        digest=hashlib.sha256(metadata['sequence'].encode()).hexdigest()
        if digest not in targets:targets[digest]=target_audit(metadata['sequence'],target_sequences)
        records.append({'pdb_id':metadata['pdb_id'],'component':metadata['component'],'identity_key':item.identity_key,
                        'sequence_sha256':digest,**chemical,**targets[digest]})
    pd.DataFrame(records).to_csv(root/'exposure/structural_exposure.csv',index=False)
    pools=pd.read_parquet(root/'fishing/pools.parquet')
    queries=json.loads((root/'fishing/queries.json').read_text())['queries']
    seeds=table.set_index('identity_key').reindex([q['seed_identity'] for q in queries])
    if seeds[columns].drop(columns='series_component').isna().any().any():raise ValueError('fishing seed exposure coverage incomplete')
    if (seeds.pretraining_component_exposed|seeds.davis_component_exposed).any():raise ValueError('fishing seed violates chemical-component exclusion')
    exposure=attach_exposure(pools,table,columns)
    violation=exposure.pretraining_component_exposed|exposure.davis_component_exposed
    exposure.to_parquet(root/'exposure/fishing_exposure.parquet',index=False)
    exposure[violation].to_csv(root/'exposure/fishing_exposure_violations.csv',index=False)
    if violation.any():
        raise ValueError(f'{int(violation.sum())} fishing candidates violate strict chemical-component exposure policy')
    sequences=pd.read_parquet('data/processed/202610/sequences_raw.parquet').set_index('sequence_sha256').sequence.to_dict()
    for digest in pools.sequence_sha256.unique():
        if digest not in targets:targets[digest]=target_audit(sequences[digest],target_sequences)
    write_json(root/'exposure/targets.json',targets)
    write_json(root/'exposure/complete.json',{'structural_complexes':len(records),'fishing_candidates':len(pools),
        'fishing_chemical_component_violations':0,'fishing_seeds_audited':len(seeds),'target_constructs_audited':len(targets),'unseen_claim_scope':'chemical evaluation components only; fixed ESM pretraining exposure unknown'})
    return records


if __name__=='__main__':audit('runs/manuscript/20261017/ensemble-case-studies')
