from pathlib import Path
import numpy as np
import pytest
from bindra.manuscript.structures import load_complex

def test_crystal_mapping_fak1_p4n():
    if not Path('data/external/structures/6YOJ/complex.cif').exists():pytest.skip('downloaded crystal unavailable')
    metadata,distance,xyz=load_complex()
    assert len(metadata['sequence'])==282
    assert distance.shape==(282,34)
    assert xyz.shape==(34,3)
    assert np.isfinite(distance).any()
    assert round(metadata['resolution'],2)==1.36
    assert len(metadata['residue_mapping'])==282
    assert len(set(metadata['atom_names_in_smiles_order']))==34
    assert 'Q05397' in metadata['reference_accessions']
    assert any(not item['resolved'] for item in metadata['residue_mapping'])
    assert all('deposited_residue' in item and 'selected_alternate_locations' in item for item in metadata['residue_mapping'])

def test_contact_scores_exclude_unresolved_residue_mass():
    from types import SimpleNamespace
    from bindra.manuscript.structures import contact_scores
    export=SimpleNamespace(token_types=('bond','fp'),token_to_atom=((0,1),()),
        token_residue=np.array([[.8,.2,1000.],[.1,.1,1000.]]),
        residue_atom=np.array([[.9,.1],[.1,0.],[0.,1000.]]),per_atom=np.array([1.,1000.1]))
    distance=np.array([[3.,7.],[7.,7.],[np.nan,np.nan]])
    scores,_,_,observed=contact_scores(export,distance)
    assert observed.tolist()==[True,True,False]
    assert scores['4.0']['ligand_atom_contact_ap']==pytest.approx(1.)
    assert scores['4.0']['ligand_atom_uniform_ap']==pytest.approx(.5)
    assert len(scores['4.0']['permuted_ligand_atom_ap'])==200
