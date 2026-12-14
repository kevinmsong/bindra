"""Measured-vs-presumed controls, docking gates and multi-format figure geometry."""
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from bindra.manuscript.ensemble_cases import classification_table,choose_queries,CasePolicy,screening_metrics
from bindra.manuscript.ensemble_docking import top_pose_rmsd,redocking_gate


def test_locked_structural_mapping_reuses_missing_coordinates(tmp_path):
    from bindra.manuscript.ensemble_cases import lock_json
    path=tmp_path/'mapping.json'
    value={'ca_coordinates':[[1.,2.,3.],[float('nan')]*3],'shape':(2,3)}
    lock_json(path,value)
    assert lock_json(path,value)['ca_coordinates'][1]==[None,None,None]
    value['ca_coordinates'][0][0]=8.
    with pytest.raises(ValueError):lock_json(path,value)


def test_exposure_join_checks_annotations_and_never_treats_missing_as_clean():
    from bindra.manuscript.ensemble_exposure import attach_exposure
    reference=pd.DataFrame({'identity_key':['a','b'],'exposed':[False,True]})
    pools=pd.DataFrame({'identity_key':['a','b'],'exposed':pd.Series([None,True],dtype=object)})
    assert attach_exposure(pools,reference,['exposed']).exposed.tolist()==[False,True]
    pools.loc[1,'exposed']=False
    with pytest.raises(ValueError):attach_exposure(pools,reference,['exposed'])
    with pytest.raises(ValueError):attach_exposure(pd.DataFrame({'identity_key':['missing']}),reference,['exposed'])


def test_discordant_exact_measurements_are_not_collapsed_into_fake_actives():
    frame=pd.DataFrame({'sequence_sha256':['s']*5,'identity_key':['a','a','b','b','c'],
        'p_value':[8.,4.,7.,7.5,4.9],'endpoint':['Kd']*5,'is_exact':[True]*5,
        'primary_regression_eligible':[True]*5,'standardized_smiles':['C','C','CC','CC','CCC'],
        'uniprot_primary':['P1',None,'P2','P2','P3']})
    result=classification_table(frame).set_index('identity_key')
    assert result.loc['a','tier']=='intermediate_or_discordant'
    assert result.loc['b','tier']=='measured_active'
    assert result.loc['c','tier']=='measured_weak'
    assert result.loc['a','uniprot_primary']=='P1'


def test_seed_is_removed_before_minimum_active_coverage():
    rows=[]
    for i in range(10):rows.append({'sequence_sha256':'s','identity_key':f'a{i}','tier':'measured_active','standardized_smiles':'C','protein_group':'g'})
    for i in range(10):rows.append({'sequence_sha256':'s','identity_key':f'w{i}','tier':'measured_weak','standardized_smiles':'CC','protein_group':'g'})
    chosen,excluded=choose_queries(pd.DataFrame(rows))
    assert chosen==[] and excluded
    rows.append({'sequence_sha256':'s','identity_key':'a10','tier':'measured_active','standardized_smiles':'CCC','protein_group':'g'})
    chosen,_=choose_queries(pd.DataFrame(rows))
    assert len(chosen)==1 and chosen[0]['seed_identity'].startswith('a')


def test_redocking_requires_two_valid_top_poses_not_best_of_all_poses():
    records=[{'seed':1,'pose_valid':True,'top1_RMSD_A':1.9},
             {'seed':2,'pose_valid':True,'top1_RMSD_A':2.1},
             {'seed':3,'pose_valid':False,'top1_RMSD_A':.1}]
    assert not redocking_gate(records)['passed']
    records[1]['top1_RMSD_A']=2.
    assert redocking_gate(records)['passed']
    with pytest.raises(ValueError):redocking_gate(records[:2])


def test_native_rmsd_preserves_receptor_frame_instead_of_aligning_away_errors():
    molecule=Chem.MolFromSmiles('CCO');conformer=Chem.Conformer(3)
    for i,xyz in enumerate(((0,0,0),(1.5,0,0),(2.5,1,0))):conformer.SetAtomPosition(i,xyz)
    molecule.AddConformer(conformer)
    assert top_pose_rmsd(Chem.RenumberAtoms(molecule,[2,0,1]),molecule)==pytest.approx(0.)
    shifted=Chem.Mol(molecule)
    for i in range(3):
        xyz=np.array(shifted.GetConformer().GetAtomPosition(i));shifted.GetConformer().SetAtomPosition(i,xyz+[3.,0,0])
    assert top_pose_rmsd(shifted,molecule)==pytest.approx(3.)


def test_colorbar_geometry_is_identical_across_600dpi_formats(tmp_path):
    from bindra.manuscript.figures import plt,save,inspect_exports
    fig,ax=plt.subplots(figsize=(3.5,3.),layout='constrained')
    im=ax.imshow(np.arange(16).reshape(4,4),cmap='viridis')
    fig.colorbar(im,ax=ax,label='Attention weight');ax.set(xlabel='Source token',ylabel='Receiving token')
    source=tmp_path/'values.csv';source.write_text('value\n1\n')
    stem=tmp_path/'map';save(fig,stem,[source],'Synthetic layout test.')
    report=inspect_exports(stem)
    assert report['rasters']['png']['pixels']==report['rasters']['tiff']['pixels']
    assert report['automatic_checks']=='passed'


def test_figure_geometry_rejects_overlapping_text():
    from bindra.manuscript.figures import plt,text_geometry
    fig,ax=plt.subplots()
    ax.text(.5,.5,'First label');ax.text(.5,.5,'Second label')
    assert text_geometry(fig)['overlapping_text']
    plt.close(fig)


@pytest.mark.parametrize('smiles',['CCOc1ccccc1','C[C@H](O)c1ccccn1','O=C1CCCN1'])
def test_bond_map_atom_order_mapping_preserves_topology_and_stereochemistry(smiles):
    from bindra.manuscript.bond_validation import reordered_smiles
    renamed,mapping=reordered_smiles(smiles)
    assert sorted(mapping)==list(range(Chem.MolFromSmiles(smiles).GetNumAtoms()))
    assert Chem.MolToSmiles(Chem.MolFromSmiles(renamed))==Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_docking_construct_mapping_rejects_mutated_native_contact():
    from bindra.manuscript.docking_receptors import map_construct
    query='MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ'
    structure='AYIAKQRQISFVKSHFSRQL'
    distance=np.full((len(structure),2),8.);distance[5,0]=3.
    result=map_construct(query,structure,distance)
    assert result['contact_residues_identical'] and result['identity']==1.
    position=result['structure_to_query'][5]
    mutation=query[:position]+('W' if query[position]!='W' else 'A')+query[position+1:]
    with pytest.raises(ValueError):map_construct(mutation,structure,distance)


def test_bond_export_knowledge_mass_uses_same_last_layer_as_matrix(tmp_path):
    from types import SimpleNamespace
    from bindra.manuscript.ensemble_cases import _bond_exports
    maps=np.array([[[[.1,.2],[.3,.1]]],[[[.4,.1],[.2,.6]]]])
    bond=SimpleNamespace(by_layer_head=maps,knowledge_mass=np.array([.6,.4]),distance_r2=.5,distance_r2_by_layer=(.4,.6))
    _bond_exports(SimpleNamespace(members=[SimpleNamespace(bond_map=bond)]*3),tmp_path)
    data=np.load(tmp_path/'member_1_bond_map.npz')
    assert np.allclose(data['knowledge_mass'],1-data['matrix'].sum(1))


def test_bond_distance_control_masks_edges_before_flattening_heads():
    import torch
    from bindra.ibam.bond_map import distance_control
    bias=torch.tensor([[1.,8.],[10.,8.],[3.,4.]])
    attention=torch.tensor([[2.,16.],[9.,200.],[6.,8.]])
    assert distance_control((attention,),bias,torch.tensor([True,False,True]))==pytest.approx(1.,abs=1e-6)


def test_focal_chemical_colors_follow_atom_pairs_instead_of_token_order():
    from bindra.manuscript.focal_molecule_maps import mapped_bond_weights
    molecule=Chem.MolFromSmiles('CCO')
    values=mapped_bond_weights(molecule,['bond','knowledge','bond'],[[2,1],[],[0,1]],[.8,.2])
    np.testing.assert_allclose(values,[.2,.8])
    with pytest.raises(ValueError,match='duplicate'):
        mapped_bond_weights(molecule,['bond','bond'],[[0,1],[1,0]],[.2,.8])


def test_repeated_scientific_exports_have_stable_pdf_and_svg_identities(tmp_path):
    from bindra.manuscript.figures import plt,save
    from bindra.manuscript.artifacts import sha256
    source=tmp_path/'data.csv';source.write_text('x,y\n0,1\n')
    identities=[]
    for index in range(2):
        fig,ax=plt.subplots(figsize=(2,2),layout='constrained');ax.plot([0,1],[1,0])
        stem=tmp_path/f'figure-{index}';save(fig,stem,[source],'Deterministic test figure.')
        identities.append([sha256(stem.with_suffix('.'+extension)) for extension in ('pdf','svg')])
    assert identities[0]==identities[1]
