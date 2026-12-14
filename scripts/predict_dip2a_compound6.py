"""Reproduce two DIP2A predictions with the retained, checksum-pinned ensembles."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors

from bindra.manuscript.artifacts import sha256, timestamp, write_json
from bindra.manuscript.ensemble_cases import _bond_exports
from bindra.manuscript.final_session import FinalEnsembleSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'output/dip2a_compound6_20261101')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out = args.out.resolve()
    inputs = json.loads((out/'inputs.json').read_text())
    seq = inputs['sequence']
    assert seq and not (set(seq)-set('ACDEFGHIKLMNPQRSTVWY'))
    compounds = inputs['compounds']
    rows = []
    for compound in compounds:
        mol = Chem.MolFromSmiles(compound['smiles'])
        assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
        compound.update(canonical_isomeric_smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
                        formula=rdMolDescriptors.CalcMolFormula(mol),
                        molecular_weight=Descriptors.MolWt(mol), n_atoms=mol.GetNumAtoms(),
                        n_bonds=mol.GetNumBonds())
    write_json(out/'chemical_identity.json', {'sequence_length':len(seq),
        'sequence_sha256':hashlib.sha256(seq.encode()).hexdigest(), 'compounds':compounds,
        'preprocessing':'Exact user SMILES used, including specified stereochemistry and neutral charge state; no salt/tautomer/protonation editing.'})
    (out/'DIP2A.fasta').write_text('>DIP2A_user_supplied\n'+'\n'.join(seq[i:i+80] for i in range(0,len(seq),80))+'\n')
    frame = pd.DataFrame([{'compound_id':c['id'],'sequence':seq,'smiles':c['smiles']} for c in compounds])
    frame.to_csv(out/'pairs.csv', index=False)
    manifests = {role:ROOT/f'runs/manuscript/20261023/final-model-studies/{role}/ensemble.json'
                 for role in ('primary','attention')}
    feature_root = out/'features'
    summaries = {}
    for role, manifest in manifests.items():
        print(f'Loading {role} ensemble on {args.device}; sequence length {len(seq)}', flush=True)
        session = FinalEnsembleSession(manifest, feature_root=feature_root, device=args.device)
        session.prepare_inputs(frame)
        print(f'Features ready for {role}', flush=True)
        if role == 'primary':
            result = session.predict_many_details(seq, [c['smiles'] for c in compounds], batch_size=1)
            predictions = np.asarray(result['member_predictions'])
        else:
            values = []
            for c in compounds:
                print(f'Explaining {c["name"]}', flush=True)
                export, details = session.explain(seq,c['smiles'])
                folder=out/'maps'/c['id'];folder.mkdir(parents=True,exist_ok=True)
                export.write(folder)
                for i, member in enumerate(details.members,1):
                    member.export.write(folder/f'member_{i}')
                np.savez_compressed(folder/'native_attention.npz',
                    p2l_by_layer_head=np.stack([m.export.attention_by_layer_head for m in details.members]),
                    l2p_by_layer_head=np.stack([m.l2p_by_layer_head for m in details.members]))
                write_json(folder/'bond_map_metadata.json', _bond_exports(details,folder))
                # Labels and CSV coordinates follow the original, exact input SMILES.
                mol=Chem.MolFromSmiles(c['smiles'])
                physical=[i for i,k in enumerate(export.token_types) if k in ('atom','bond')]
                bond_columns=[];bond_rows=[]
                for physical_index,token in enumerate(physical):
                    atoms=export.token_to_atom[token]
                    bond=mol.GetBondBetweenAtoms(*atoms) if len(atoms)==2 else None
                    bond_id=bond.GetIdx()+1 if bond is not None else None
                    bond_columns.append(f'B{bond_id}' if bond_id is not None else f'T{token+1}')
                    bond_rows.append({'physical_token_index_0based':physical_index,'token_index_0based':token,
                        'bond_id_1based':bond_id,'atom_1_1based':atoms[0]+1,'atom_2_1based':atoms[1]+1 if len(atoms)>1 else None,
                        'atom_1_element':mol.GetAtomWithIdx(atoms[0]).GetSymbol(),
                        'atom_2_element':mol.GetAtomWithIdx(atoms[1]).GetSymbol() if len(atoms)>1 else None,
                        'bond_type':str(bond.GetBondType()) if bond else None,
                        'mean_protein_to_bond_attention':float(export.residue_token[:,token].mean()),
                        'ligand_encoder_bond_hub':float(details.members[0].bond_map.hub[physical_index])})
                pd.DataFrame(bond_rows).to_csv(folder/'bond_index.csv',index=False)
                labels=[f'{aa}{i+1}' for i,aa in enumerate(seq)]
                for name,matrix in [('protein_to_bond_iBAM',export.residue_token[:,physical]),
                                    ('bond_to_protein_iBAM',export.token_residue[physical].T)]:
                    table=pd.DataFrame(matrix,index=labels,columns=bond_columns);table.index.name='DIP2A_residue'
                    table.to_csv(folder/f'{name}.csv')
                pd.DataFrame(details.members[0].bond_map.matrix,index=bond_columns,columns=bond_columns).to_csv(folder/'ligand_encoder_bond_map.csv',index_label='query_bond')
                scores=export.residue_scores
                physical_scores=export.token_residue[physical].mean(0)
                residue=pd.DataFrame({'position_1based':np.arange(len(seq))+1,'amino_acid':list(seq),
                    'all_token_ligand_to_protein_salience':scores,
                    'physical_bond_mean_ligand_to_protein_attention':physical_scores})
                residue.to_csv(folder/'residue_attention.csv',index=False)
                residue.sort_values('physical_bond_mean_ligand_to_protein_attention',ascending=False,kind='stable').head(30).to_csv(folder/'top30_residues.csv',index=False)
                assert export.residue_token.shape[0] == len(seq)
                assert np.isfinite(export.residue_token).all() and np.isfinite(export.token_residue).all()
                assert np.allclose(export.residue_token.sum(1),1,atol=.02)
                assert np.allclose(export.token_residue.sum(1),1,atol=.02)
                assert np.array_equal(export.residue_positions,np.arange(len(seq)))
                assert len({x['bond_id_1based'] for x in bond_rows})==mol.GetNumBonds()
                values.append(details.member_predictions)
                print(f'{c["name"]}: attention pKd={details.prediction_pKd:.6f}',flush=True)
            predictions=np.stack(values,axis=1)
        assert predictions.shape==(3,2) and np.isfinite(predictions).all()
        for i,c in enumerate(compounds):
            mean=float(predictions[:,i].mean());sd=float(predictions[:,i].std(ddof=1))
            rows.append({'model_role':role,'architecture':session.manifest['arm'],'compound_id':c['id'],
                'compound_name':c['name'],'predicted_pKd':mean,'member_sd':sd,
                **{f'member_{m+1}_pKd':float(predictions[m,i]) for m in range(3)},
                'inferred_Kd_uM':10**(6-mean),'ensemble_sha256':session.checksum,
                'member_sd_status':'descriptive disagreement; not a calibrated prediction interval'})
        paired=predictions[:,1]-predictions[:,0]
        summaries[role]={'ensemble_sha256':session.checksum,'manifest':str(manifest),
            'delta_pKd_biotinylated_minus_parent':float(paired.mean()),
            'paired_member_deltas':paired.tolist(),'paired_delta_member_sd':float(paired.std(ddof=1)),
            'Kd_ratio_biotinylated_over_parent':float(10**(-paired.mean()))}
        pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
        for model in session._models.values():model.cpu()
        if session._ligand_arm is not None:session._ligand_arm.cpu()
        del session
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    provenance={'completed_at':timestamp(),'client_date':'2026-11-01','sequence_length':len(seq),
        'sequence_sha256':hashlib.sha256(seq.encode()).hexdigest(),'models':summaries,
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'rdkit':rdBase.rdkitVersion,
                       'device':args.device,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None},
        'input_sha256':sha256(out/'inputs.json'),'inference_script_sha256':sha256(Path(__file__)),
        'primary_selection':'Three-seed validation-selected C-matched pooled BINDRA ensemble; F is retained attention companion.',
        'interpretation':['Exploratory predictions for this supplied DIP2A sequence; target-specific accuracy has not been validated.',
            'Attention iBAMs belong to the F companion and its own predictions, not the pooled primary predictor.',
            'Ligand encoder bond-to-bond maps are independent of DIP2A and shared by all three downstream members.',
            'pKd=-log10(Kd in molar); inferred Kd is transformed from ensemble mean pKd, not an arithmetic mean of member Kd.',
            'Member sample SD is descriptive; no DIP2A-calibrated uncertainty interval.',
            'Attention does not establish physical contacts, a binding pose, causal mechanism, or experimental binding.']}
    write_json(out/'summary.json',provenance)
    print(f'Complete: {out}',flush=True)


if __name__=='__main__':main()
