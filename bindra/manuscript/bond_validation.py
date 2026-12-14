"""Ligand-only bond-map stability and learned-parameter controls."""
from pathlib import Path
import ast
import json
import numpy as np
import torch
from bindra.manuscript.artifacts import write_json,sha256,timestamp


def reordered_smiles(smiles):
    from rdkit import Chem
    molecule=Chem.MolFromSmiles(smiles)
    order=list(reversed(range(molecule.GetNumAtoms())))
    renumbered=Chem.RenumberAtoms(molecule,order)
    text=Chem.MolToSmiles(renumbered,canonical=False,isomericSmiles=True)
    output_order=ast.literal_eval(renumbered.GetProp('_smilesAtomOutputOrder'))
    new_to_old=[order[i] for i in output_order]
    rebuilt=Chem.MolFromSmiles(text)
    if Chem.MolToSmiles(rebuilt,isomericSmiles=True)!=Chem.MolToSmiles(molecule,isomericSmiles=True):
        raise ValueError('atom renumbering changed chemical identity/stereochemistry')
    for atom,old in zip(rebuilt.GetAtoms(),new_to_old):
        if atom.GetAtomicNum()!=molecule.GetAtomWithIdx(old).GetAtomicNum():raise ValueError('atom-order mapping changed element')
    for bond in rebuilt.GetBonds():
        old=molecule.GetBondBetweenAtoms(new_to_old[bond.GetBeginAtomIdx()],new_to_old[bond.GetEndAtomIdx()])
        if old is None or old.GetBondType()!=bond.GetBondType():raise ValueError('atom-order mapping changed bond topology')
    return text,new_to_old


def compare(left,right):
    from scipy.stats import spearmanr
    a,b=np.asarray(left).ravel(),np.asarray(right).ravel()
    def rho(mask):
        x,y=a[mask],b[mask]
        return float(spearmanr(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None
    correlation=rho(np.ones(len(a),bool))
    supported=(a!=0)|(b!=0)
    off_diagonal=supported.copy()
    if np.shape(left)==np.shape(right) and np.ndim(left)==2 and np.shape(left)[0]==np.shape(left)[1]:
        off_diagonal &= ~np.eye(np.shape(left)[0],dtype=bool).ravel()
    return {'spearman':correlation,'max_absolute_difference':float(np.max(np.abs(a-b))),
            'relative_L2':float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)),'cells':len(a),
            'supported_edge_spearman':rho(supported),'supported_edge_cells':int(supported.sum()),
            'supported_nondiagonal_spearman':rho(off_diagonal),'supported_nondiagonal_cells':int(off_diagonal.sum())}


def export_bond_map(attention,distance,graph):
    """Numeric exports scatter on CPU; move weights and indices together."""
    from bindra.ibam.bond_map import build_bond_map
    return build_bond_map(tuple(layer.detach().float().cpu() for layer in attention),
                          distance.detach().float().cpu(),graph.to('cpu'))


def run(root,session=None):
    from bindra.ensemble import BenchmarkEnsembleSession
    from bindra.ibam.bond_map import build_bond_map
    root=Path(root);torch.set_num_threads(3)
    session=session or BenchmarkEnsembleSession(root/'ensemble.json',device='cpu',cache_root=root/'cache')
    folders=sorted((root/'structures').glob('*/validation.json'))
    records={p.parent.name:[] for p in folders}
    for member in range(3):
        model=session._model(member);arm=session.ligand_arm() if hasattr(session,'ligand_arm') else model.backbone.ligand_encoder
        original={k:v.clone() for k,v in arm.state_dict().items()}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261001)
            fresh=type(arm)(arm.config).state_dict()
        def encode(text):
            batch=session._graphs([text]);native=arm.encode_for_fusion(batch,return_attention=True)
            distance=arm.module.model.dist_attn_layer(arm.module.model._featurize_path(batch.graphs,batch.graphs.path))
            bond=export_bond_map(native.attention,distance,batch.graphs)
            graph=session._parts[text].graph
            tokens=[tuple(sorted(atoms)) for atoms,role in zip(graph.triplet_to_atoms,graph.vavn.tolist()) if role<=0]
            return bond,tokens
        try:
            with torch.inference_mode():
                for number,path in enumerate(folders,1):
                    folder=path.parent;metadata=json.loads((folder/'mapping.json').read_text());smiles=metadata['smiles']
                    arm.load_state_dict(original);arm.eval()
                    base,tokens=encode(smiles);matrix=base.by_layer_head[-1].mean(0)
                    renamed,new_to_old=reordered_smiles(smiles)
                    changed,new_tokens=encode(renamed)
                    keys=[tuple(sorted(new_to_old[i] for i in atoms)) for atoms in new_tokens]
                    if len(set(keys))!=len(keys) or set(keys)!=set(tokens):raise ValueError('physical bond/atom token mapping ambiguous')
                    permutation=[keys.index(key) for key in tokens]
                    aligned=changed.by_layer_head[-1].mean(0)[np.ix_(permutation,permutation)]
                    controls=[]
                    n_layers=arm.config.n_mol_layers
                    for count in (1,n_layers//2,n_layers):
                        replacement=dict(original)
                        prefixes=tuple(f'module.model.mol_T_layers.{i}.' for i in range(n_layers-count,n_layers))
                        replacement.update({k:v for k,v in fresh.items() if k.startswith(prefixes)})
                        arm.load_state_dict(replacement)
                        randomized,_=encode(smiles)
                        controls.append({'reinitialized_last_layers':count,**compare(matrix,randomized.by_layer_head[-1].mean(0))})
                    arm.load_state_dict(fresh)
                    randomized,_=encode(smiles)
                    controls.append({'reinitialized':'entire ligand encoder',**compare(matrix,randomized.by_layer_head[-1].mean(0))})
                    records[folder.name].append({'member':member+1,'seed':session.members[member]['seed'],
                        'atom_order_stability':compare(matrix,aligned),'parameter_randomization':controls,
                        'knowledge_mass_mean':float(base.knowledge_mass.mean()),'distance_bias_squared_linear_correlation':base.distance_r2})
                    if number%5==0:print(f'ligand-only bond validation: member {member+1}/3; {number}/{len(folders)} complexes',flush=True)
        finally:arm.load_state_dict(original);arm.eval().requires_grad_(False)
    for name,result in records.items():
        folder=root/'structures'/name
        write_json(folder/'bond_validation.json',{'members':result,'precision':str(session.device)+' fp32 bond controls; native attention renders use their declared precision',
            'encoder_shared_across_members':hasattr(session,'ligand_arm'),
            'parameters_restored':True,'scope':'ligand self-attention before target conditioning; atom-order alignment verified by topology/stereochemical identity',
            'source_mapping_sha256':sha256(folder/'mapping.json'),'at':timestamp()})
    write_json(root/'structures/bond_validation.json',{'complete':True,'n_complexes':len(records),'members_per_complex':3,
        'statistics_schema':'full-and-supported-edge-correlations-v2',
        'secondary_control_history':'nonzero-support and diagonal-excluded analyses added after inspecting full-matrix correlations; original full-matrix statistics retained',
        'randomization':'fresh original-architecture initialization: last 1, 4, 8 transformer layers, then whole ligand encoder',
        'interpretation':'learned-parameter dependence and representation stability; neither is a test of chemical binding mechanism'})
    return records


def analog_edits(root,session=None):
    """Map retained scaffold bonds for all frozen strict-Kd query examples."""
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from bindra.ensemble import BenchmarkEnsembleSession
    from bindra.ibam.bond_map import build_bond_map
    root=Path(root);torch.set_num_threads(3)
    session=session or BenchmarkEnsembleSession(root/'ensemble.json',device='cpu',cache_root=root/'cache')
    source=root/'generator/queries.parquet';queries=pd.read_parquet(source)
    queries=queries[queries.primary_strict_kd];rows=[]
    for member in range(3):
        arm=session.ligand_arm() if hasattr(session,'ligand_arm') else session._model(member).backbone.ligand_encoder
        for query in queries.itertuples():
            seed,product=map(Chem.MolFromSmiles,(query.seed_smiles,query.product_smiles))
            core=MurckoScaffold.GetScaffoldForMol(seed)
            a=min(seed.GetSubstructMatches(core,useChirality=True,uniquify=False))
            b=min(product.GetSubstructMatches(core,useChirality=True,uniquify=False))
            mapping=dict(zip(a,b));matrices=[];tokens=[];masses=[]
            with torch.inference_mode():
                for text in (query.seed_smiles,query.product_smiles):
                    batch=session._graphs([text]);features=arm.encode_for_fusion(batch,return_attention=True)
                    distance=arm.module.model.dist_attn_layer(arm.module.model._featurize_path(batch.graphs,batch.graphs.path))
                    graph=session._parts[text].graph
                    keys=[tuple(sorted(atoms)) for atoms,role in zip(graph.triplet_to_atoms,graph.vavn.tolist()) if role<=0]
                    exported=export_bond_map(features.attention,distance,batch.graphs)
                    matrices.append(exported.by_layer_head[-1].mean(0));tokens.append(keys);masses.append(exported.knowledge_mass)
            kept=[];paired=[]
            for i,atoms in enumerate(tokens[0]):
                if atoms and all(atom in mapping for atom in atoms):
                    key=tuple(sorted(mapping[atom] for atom in atoms))
                    if key in tokens[1]:kept.append(i);paired.append(tokens[1].index(key))
            if not kept:raise ValueError('mapped scaffold has no corresponding physical tokens')
            folder=root/'structures/bond_analog_edits'/query.pair_id;folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'member_{member+1}.npz',seed=matrices[0],product=matrices[1],
                seed_retained_tokens=kept,product_retained_tokens=paired,seed_knowledge_mass=masses[0],product_knowledge_mass=masses[1])
            row={'pair_id':query.pair_id,'member':member+1,'endpoint':query.endpoint,'target_sequence_sha256':query.sequence_sha256,
                'seed_smiles':query.seed_smiles,'product_smiles':query.product_smiles,'core_atom_mapping':mapping,
                'retained_physical_tokens':len(kept),'mapped_core_attention_change':compare(matrices[0][np.ix_(kept,kept)],matrices[1][np.ix_(paired,paired)]),
                'delta_assay_verified':bool(query.delta_eligible),'source_proxy_group':query.comparability_group_id}
            write_json(folder/f'member_{member+1}.json',row);rows.append(row)
    write_json(root/'structures/bond_analog_edits.json',{'complete':True,'queries':len(queries),'members':3,'results':rows,
        'query_sha256':sha256(source),'selection':'all frozen strict-Kd query examples; no attention/prediction-based selection',
        'interpretation':'ligand representation response to mapped known edits; not target-dependent contacts or measured improvement'})
    return rows


if __name__=='__main__':
    run('runs/manuscript/20261017/ensemble-case-studies')
    analog_edits('runs/manuscript/20261017/ensemble-case-studies')
