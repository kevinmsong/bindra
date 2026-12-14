"""Coverage-first docking receptors, independent of the 30-complex iBAM panel."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256,write_json,timestamp


def map_construct(query,structure,distance):
    """Require a near-identical covered construct and exact contact residues."""
    from Bio.Align import PairwiseAligner,substitution_matrices
    aligner=PairwiseAligner();aligner.mode='local'
    aligner.substitution_matrix=substitution_matrices.load('BLOSUM62')
    aligner.open_gap_score=-10.;aligner.extend_gap_score=-.5
    alignment=aligner.align(query,structure)[0]
    pairs=[(int(a),int(b)) for a,b in alignment.indices.T if a>=0 and b>=0]
    mapping={b:a for a,b in pairs}
    identity=sum(query[a]==structure[b] for a,b in pairs)/max(1,len(pairs))
    coverage=len(pairs)/min(len(query),len(structure))
    contacts=np.flatnonzero(np.isfinite(distance).all(1)&np.any(distance<=4.,axis=1))
    if identity<.95 or coverage<.80:raise ValueError('construct alignment below 95% identity / 80% shorter-sequence coverage')
    if not len(contacts):raise ValueError('no mapped native contacts')
    if any(index not in mapping or query[mapping[index]]!=structure[index] for index in contacts):
        raise ValueError('native contact residue missing or mutated relative to generator target')
    return {'structure_to_query':mapping,'identity':identity,'shorter_construct_coverage':coverage,
        'contact_residues_identical':True,'n_contact_residues':len(contacts),'alignment_policy':'BLOSUM62 local, gap open10/extend0.5; all 4Å contacts identical'}


def prepare(root):
    from bindra.manuscript.structures import fetch,load_complex
    from bindra.generation.analog import sequences
    import requests
    root=Path(root);directory=root/'docking';directory.mkdir(exist_ok=True)
    destination=directory/'expanded_cases.json'
    source=root/'generator/queries.parquet'
    if destination.exists():
        result=json.loads(destination.read_text())
        if result['query_sha256']!=sha256(source):raise ValueError('docking query selection changed')
        return result
    queries=pd.read_parquet(source);queries=queries[queries.endpoint=='Kd']
    ids=set(queries.seed_observation_id)|set(queries.product_observation_id)
    annotations=[]
    for path in sorted(Path('data/processed/202610/observations').glob('*.parquet')):
        annotations.append(pd.read_parquet(path,columns=['observation_id','sequence_sha256','uniprot_primary'],
            filters=[('observation_id','in',sorted(ids))]))
    annotations=pd.concat(annotations,ignore_index=True)
    target_of={}
    for digest,block in annotations.groupby('sequence_sha256'):
        targets=sorted(set(block.uniprot_primary.dropna().astype(str)))
        if len(targets)==1:target_of[digest]=targets[0]
    groups={}
    for row in queries.itertuples():
        if row.sequence_sha256 in target_of:groups.setdefault(target_of[row.sequence_sha256],[]).append(row)
    selected=[{'pdb_id':'6YOJ','component':'P4N','target':'Q05397','folder':'6YOJ_P4N',
        'structure_directory':str(root/'structures/6YOJ_P4N'),'sequence_sha256':hashlib.sha256(json.loads((root/'structures/6YOJ_P4N/mapping.json').read_text())['sequence'].encode()).hexdigest(),
        'eligible_query_sequence_sha256':[],'eligible_kd_query_coverage':0,'selection':'prespecified focal native redocking control; no eligible held-out generator query'}]
    lookup=sequences();excluded=[]
    for accession,rows in sorted(groups.items(),key=lambda item:(-len(item[1]),item[0])):
        if accession=='Q05397':continue
        query={'query':{'type':'group','logical_operator':'and','nodes':[
            {'type':'terminal','service':'text','parameters':{'attribute':'rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession','operator':'exact_match','value':accession}},
            {'type':'terminal','service':'text','parameters':{'attribute':'exptl.method','operator':'exact_match','value':'X-RAY DIFFRACTION'}},
            {'type':'terminal','service':'text','parameters':{'attribute':'rcsb_entry_info.resolution_combined','operator':'less_or_equal','value':2.5}},
            {'type':'terminal','service':'text','parameters':{'attribute':'rcsb_entry_info.nonpolymer_entity_count','operator':'greater_or_equal','value':1}}]},
            'return_type':'entry','request_options':{'paginate':{'start':0,'rows':10},'sort':[{'sort_by':'rcsb_entry_info.resolution_combined','direction':'asc'}]}}
        search_path=directory/'selection_sources'/f'{accession}.json'
        if search_path.exists():response=json.loads(search_path.read_text())
        else:
            request=requests.post('https://search.rcsb.org/rcsbsearch/v2/query',json=query,timeout=90)
            if request.status_code==204:response={'result_set':[]}
            else:request.raise_for_status();response=request.json()
            write_json(search_path,response)
        chosen=None
        for hit in response.get('result_set',[]):
            pdb=hit['identifier'];asset=Path('data/external/structures')/pdb
            entry=json.loads(fetch(f'https://data.rcsb.org/rest/v1/core/entry/{pdb}',asset/'entry.json').read_text())
            components=[]
            for entity_id in entry['rcsb_entry_container_identifiers'].get('non_polymer_entity_ids',[]):
                entity=json.loads(fetch(f'https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb}/{entity_id}',asset/f'entity-{entity_id}.json').read_text())
                component=entity['pdbx_entity_nonpoly']['comp_id']
                chemical=json.loads(fetch(f'https://data.rcsb.org/rest/v1/core/chemcomp/{component}',asset/f'{component}.json').read_text())
                if 200<=chemical['chem_comp'].get('formula_weight',0)<=900:components.append(component)
            for component in sorted(set(components)):
                try:
                    metadata,distance,coordinates=load_complex(pdb,component)
                    if accession not in metadata['reference_accessions']:raise ValueError('ligand chain does not map to selected target')
                    from rdkit import Chem
                    if Chem.MolFromSmiles(metadata['smiles']).GetNumAtoms()>64:raise ValueError('native ligand exceeds generator atom cap')
                    mappings={}
                    for row in rows:
                        try:mappings[row.sequence_sha256]=map_construct(lookup[row.sequence_sha256],metadata['sequence'],distance)
                        except ValueError as exc:excluded.append({'pdb_id':pdb,'component':component,'query':row.pair_id,'reason':str(exc)})
                    if not mappings:raise ValueError('no compatible eligible Kd query constructs')
                    folder=directory/'receptors'/f'{pdb}_{component}';folder.mkdir(parents=True,exist_ok=True)
                    write_json(folder/'mapping.json',metadata);write_json(folder/'query_mappings.json',mappings)
                    np.savez_compressed(folder/'contacts.npz',distance=distance,ligand_coordinates=coordinates)
                    chosen={'pdb_id':pdb,'component':component,'target':accession,'folder':folder.name,'structure_directory':str(folder),
                        'sequence_sha256':sorted(mappings)[0],'eligible_query_sequence_sha256':sorted(mappings),
                        'structure_sequence_sha256':hashlib.sha256(metadata['sequence'].encode()).hexdigest(),
                        'resolution':metadata['resolution'],'eligible_kd_query_coverage':sum(row.sequence_sha256 in mappings for row in rows),
                        'selection':'query coverage / accession priority; resolution order; component-code tie break; exact native-contact residue QC; no scores'}
                    break
                except (ValueError,KeyError,RuntimeError) as exc:excluded.append({'pdb_id':pdb,'component':component,'target':accession,'reason':str(exc)})
            if chosen:break
        if chosen:selected.append(chosen)
        if len(selected)==3:break
    result={'cases':selected,'shortfall':3-len(selected),'query_sha256':sha256(source),'exclusions':excluded,'at':timestamp(),
        'scope':'FAK1 plus two eligible Kd groups; receptors may lie outside the independent 30-complex attention panel',
        'history':'expanded after auditing initial exact-construct-only selection; the earlier FAK1 redocking result never enters eligibility or ranking'}
    write_json(destination,result);return result


if __name__=='__main__':
    result=prepare('runs/manuscript/20261017/ensemble-case-studies')
    print([(row['pdb_id'],row['component'],row['target']) for row in result['cases']])
