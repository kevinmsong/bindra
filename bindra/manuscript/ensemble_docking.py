"""Bounded, separately scored docking plausibility checks; no affinity fitting."""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import sha256, timestamp, write_json

SEARCH_SEEDS=(20261001,20261002,20261003)
POLICY={'version':'bindra-docking-v1','exhaustiveness':32,'num_modes':20,'redocking_top1_RMSD_A':2.,
        'minimum_successful_search_seeds':2,'box_padding_A_each_side':6.,'max_generated_per_query_arm_seed':5,
        'preparation':'rigid deposited protein chain; remove waters/heterogens; Meeko residue templates; preserve ligand input formal charges/stereo; no state optimization against docking outcome',
        'selection':'FAK1 focal plus two coverage-selected Kd target groups; generated compounds selected by identity hash, not pKd or docking scores',
        'interpretation':'secondary structural plausibility; not binding confirmation or a model optimization signal'}


def vina_scores(text):
    return [float(value) for value in re.findall(r'REMARK VINA RESULT:\s*([-+0-9.eE]+)',text)]


def assets():
    path=Path('tools/docking/assets.json')
    if not path.exists():raise FileNotFoundError('run scripts.prepare_docking_assets first')
    value=json.loads(path.read_text())
    if sha256(value['vina_path'])!=value['vina_sha256']:raise ValueError('Vina asset checksum mismatch')
    sys.path.insert(0,value['package_directory'])
    from importlib.metadata import version
    if any(version(name)!=expected for name,expected in value['packages'].items()):raise ValueError('docking dependency version mismatch')
    return value


def top_pose_rmsd(pose, reference):
    """Symmetry-aware heavy-atom RMSD in the receptor frame; no superposition."""
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign
    a,b=Chem.RemoveHs(pose),Chem.RemoveHs(reference)
    if a.GetNumAtoms()!=b.GetNumAtoms():raise ValueError('native ligand atom count changed')
    return float(rdMolAlign.CalcRMS(a,b))


def redocking_gate(records):
    if len(records)!=3 or len({r['seed'] for r in records})!=3:
        raise ValueError('redocking requires three distinct search seeds')
    successes=sum(bool(r.get('pose_valid')) and r.get('top1_RMSD_A') is not None and r['top1_RMSD_A']<=2. for r in records)
    return {'passed':successes>=2,'successful_search_seeds':successes,'required':2,'n_search_seeds':3,
            'top1_RMSD_cutoff_A':2.}


def prepare_case(root, item):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from Bio.PDB import MMCIFParser,PDBIO,Select
    from meeko import MoleculePreparation,PDBQTWriterLegacy
    value=assets();root=Path(root);folder=root/'docking'/item['folder'];folder.mkdir(parents=True,exist_ok=True)
    structure_folder=Path(item.get('structure_directory',root/'structures'/item['folder']))
    mapping=json.loads((structure_folder/'mapping.json').read_text())
    xyz=np.load(structure_folder/'contacts.npz')['ligand_coordinates']
    ligand=Chem.MolFromSmiles(mapping['smiles'])
    conformer=Chem.Conformer(ligand.GetNumAtoms())
    for i,coordinate in enumerate(xyz):conformer.SetAtomPosition(i,coordinate)
    ligand.AddConformer(conformer)
    with Chem.SDWriter(str(folder/'native.sdf')) as writer:writer.write(ligand)
    protein=MMCIFParser(QUIET=True).get_structure(item['pdb_id'],f"data/external/structures/{item['pdb_id']}/complex.cif")
    chain=mapping['protein_author_chain']
    class ProteinOnly(Select):
        def accept_model(self,model):return model.id==0
        def accept_chain(self,c):return c.id==chain
        def accept_residue(self,residue):return residue.id[0]==' '
        def accept_atom(self,atom):return atom.element not in ('H','D') and (not atom.is_disordered() or atom.get_altloc() in ('A',' '))
    writer=PDBIO();writer.set_structure(protein);writer.save(str(folder/'receptor.pdb'),ProteinOnly())
    env={**os.environ,'PYTHONPATH':value['package_directory']+os.pathsep+str(Path.cwd())}
    command=[sys.executable,'-m','meeko.cli.mk_prepare_receptor','--read_pdb',str(folder/'receptor.pdb'),'-o',str(folder/'receptor'),'-p','--default_altloc','A']
    result=subprocess.run(command,env=env,capture_output=True,text=True)
    (folder/'receptor_preparation.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode or not (folder/'receptor.pdbqt').exists():
        raise ValueError('Meeko receptor preparation failed; see receptor_preparation.log')
    # Redocking starts from an independently embedded conformer, not crystal coordinates.
    start=Chem.AddHs(Chem.MolFromSmiles(mapping['smiles']))
    parameters=AllChem.ETKDGv3();parameters.randomSeed=SEARCH_SEEDS[0]
    if AllChem.EmbedMolecule(start,parameters)!=0:raise ValueError('native independent conformer embedding failed')
    setups=MoleculePreparation().prepare(start)
    if len(setups)!=1:raise ValueError('ambiguous native molecule setup')
    pdbqt,success,reason=PDBQTWriterLegacy.write_string(setups[0])
    if not success:raise ValueError('native ligand preparation: '+str(reason))
    (folder/'native_start.pdbqt').write_text(pdbqt)
    center=(xyz.min(0)+xyz.max(0))/2;size=np.maximum(xyz.max(0)-xyz.min(0)+12,20)
    write_json(folder/'preparation.json',{'mapping_sha256':sha256(structure_folder/'mapping.json'),
        'receptor_sha256':sha256(folder/'receptor.pdbqt'),'native_sha256':sha256(folder/'native.sdf'),
        'center':center.tolist(),'size':size.tolist(),'policy':POLICY,'assets':value})
    return folder,ligand,center,size


def dock_ligand(folder,ligand_path,stem,center,size,reference=None):
    from meeko import PDBQTMolecule,RDKitMolCreate
    from rdkit import Chem
    from posebusters import PoseBusters
    value=assets();records=[]
    for seed in SEARCH_SEEDS:
        output=folder/f'{stem}-seed-{seed}.pdbqt';log=folder/f'{stem}-seed-{seed}.log'
        command=[value['vina_path'],'--receptor',str(folder/'receptor.pdbqt'),'--ligand',str(ligand_path),
            '--out',str(output),'--seed',str(seed),'--exhaustiveness','32','--num_modes','20','--cpu','4']
        for axis,c,s in zip('xyz',center,size):command.extend([f'--center_{axis}',str(c),f'--size_{axis}',str(s)])
        if not output.exists():
            process=subprocess.run(command,capture_output=True,text=True)
            log.write_text(process.stdout+'\n'+process.stderr,encoding='utf-8')
            if process.returncode:
                records.append({'seed':seed,'pose_valid':False,'failure':'Vina process failed'});continue
        try:
            molecules=RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule.from_file(str(output),skip_typing=True))
            if len(molecules)!=1 or molecules[0] is None:raise ValueError('ambiguous docked molecule identity')
            molecule=molecules[0];sdf=folder/f'{stem}-seed-{seed}.sdf'
            with Chem.SDWriter(str(sdf)) as writer:
                for conf in molecule.GetConformers():writer.write(molecule,confId=conf.GetId())
            top=Chem.Mol(molecule);keep=Chem.Conformer(molecule.GetConformer(0));top.RemoveAllConformers();top.AddConformer(keep)
            validation=PoseBusters(config='redock' if reference is not None else 'dock',top_n=1).bust(top,mol_true=reference,mol_cond=str(folder/'receptor.pdb'),full_report=True)
            validation.to_csv(folder/f'{stem}-seed-{seed}-posebusters.csv',index=False)
            checks=PoseBusters(config='redock' if reference is not None else 'dock',top_n=1).bust(top,mol_true=reference,mol_cond=str(folder/'receptor.pdb'))
            bools=checks.select_dtypes(include=['bool','boolean'])
            valid=bool(bools.to_numpy().all()) if bools.size else False
            energy=molecule.GetProp('vina_results') if molecule.HasProp('vina_results') else None
            scores=vina_scores(output.read_text())
            records.append({'seed':seed,'pose_valid':valid,'top1_RMSD_A':top_pose_rmsd(top,reference) if reference is not None else None,
                'sdf':str(sdf),'pdbqt_sha256':sha256(output),'vina_metadata':energy,
                'vina_scores_kcal_mol':scores,'top1_vina_score_kcal_mol':scores[0] if scores else None})
        except (ValueError,RuntimeError,KeyError) as exc:records.append({'seed':seed,'pose_valid':False,'failure':str(exc)})
    return records


def run_docking(root, *, native_only=False):
    root=Path(root);directory=root/'docking';directory.mkdir(parents=True,exist_ok=True)
    from bindra.manuscript.generator_schedule import resolve_root
    gen=resolve_root(root/'generator')
    assets();from bindra.manuscript.ensemble_cases import lock_json
    if not native_only:
        from bindra.manuscript.generator_schedule import required_runs
        generator_runs=required_runs(gen)
        if any(not (gen/arm/f'seed-{seed}/complete.json').exists() for arm,seed in generator_runs):
            raise ValueError('finish all generator arms/seeds before marking generated docking assessment complete')
    lock_json(directory/'policy.json',POLICY)
    query_path=gen/'queries.parquet'
    if not query_path.exists():raise ValueError('freeze generator queries before selecting docking cases')
    from bindra.manuscript.docking_receptors import prepare as prepare_receptors
    selection=prepare_receptors(root);chosen=selection['cases']
    cases_path=directory/'cases.json'
    if cases_path.exists() and json.loads(cases_path.read_text()).get('selection_version') is None:
        history=directory/'history';history.mkdir(exist_ok=True)
        original=history/'initial-exact-construct-cases.json'
        if original.exists():raise ValueError('docking selection migration already exists')
        cases_path.rename(original)
    lock_json(cases_path,{'cases':chosen,'shortfall':3-len(chosen),'selection_version':'coverage-and-contact-mapped-receptors-v2',
        'source_sha256':sha256(directory/'expanded_cases.json'),'selection':'eligible Kd coverage, accession, resolution and contact-residue mapping; no docking or affinity scores'})
    results=[]
    for item in chosen:
        folder=directory/item['folder'];result_path=folder/'redocking.json'
        if result_path.exists():
            data=json.loads(result_path.read_text());data['case']=item
            preparation=folder/'preparation.json'
            if preparation.exists():
                old=json.loads(preparation.read_text())
                mapping=Path(item.get('structure_directory',root/'structures'/item['folder']))/'mapping.json'
                if sha256(mapping)!=old['mapping_sha256']:raise ValueError('native docking mapping changed')
            for trial in data.get('searches',[]):
                if trial.get('sdf') and sha256(Path(trial['sdf']).with_suffix('.pdbqt'))!=trial['pdbqt_sha256']:
                    raise ValueError('native docking output checksum changed')
        else:
            try:
                folder,native,center,size=prepare_case(root,item)
                trials=dock_ligand(folder,folder/'native_start.pdbqt','native',center,size,reference=native)
                data={'case':item,'searches':trials,'gate':redocking_gate(trials)}
            except (ValueError,RuntimeError,OSError) as exc:data={'case':item,'gate':{'passed':False},'failure':str(exc)}
            write_json(result_path,data)
        for search in data.get('searches',[]):
            if search.get('sdf'):
                scores=vina_scores(Path(search['sdf']).with_suffix('.pdbqt').read_text())
                search.update(vina_scores_kcal_mol=scores,top1_vina_score_kcal_mol=scores[0] if scores else None)
        write_json(result_path,data)
        results.append(data)
    if native_only:
        summary={'state':'native_redocking_complete','results':results,'generated_assessment_complete':False,'case_shortfall':3-len(chosen)}
    else:
        generated=[]
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from meeko import MoleculePreparation,PDBQTWriterLegacy
        training=pd.read_parquet(root/'generator/cohort/analog_pairs.parquet');train=training[training.partition=='train'];seen=set(train.seed_smiles)|set(train.product_smiles)
        for result in results:
            if not result['gate']['passed']:continue
            item=result['case'];folder=directory/item['folder'];preparation=json.loads((folder/'preparation.json').read_text())
            for path in gen.glob('*/seed-*/evaluation/*/samples.parquet'):
                if (path.parents[3].name,int(path.parents[2].name.removeprefix('seed-'))) not in set(generator_runs):continue
                sample_meta=json.loads(path.with_name('manifest.json').read_text())
                if sample_meta['sequence_sha256'] not in item.get('eligible_query_sequence_sha256',[item['sequence_sha256']]):continue
                samples=pd.read_parquet(path);valid=samples[samples.raw_valid & ~samples.seed_copy & ~samples.duplicate].copy()
                valid=valid[~valid.smiles.isin(seen)];valid['_hash']=valid.smiles.map(lambda s:hashlib.sha256(s.encode()).hexdigest());valid=valid.sort_values('_hash').head(5)
                for row in valid.itertuples():
                    stem=hashlib.sha256(f'{path}|{row.sample_id}'.encode()).hexdigest()[:20]
                    try:
                        molecule=Chem.AddHs(Chem.MolFromSmiles(row.smiles));params=AllChem.ETKDGv3();params.randomSeed=SEARCH_SEEDS[0]
                        if AllChem.EmbedMolecule(molecule,params)!=0:raise ValueError('3D embedding failed')
                        setup=MoleculePreparation().prepare(molecule)
                        if len(setup)!=1:raise ValueError('ambiguous ligand setup')
                        pdbqt,success,reason=PDBQTWriterLegacy.write_string(setup[0])
                        if not success:raise ValueError(str(reason))
                        ligand=folder/f'{stem}.pdbqt';ligand.write_text(pdbqt)
                        records=dock_ligand(folder,ligand,stem,preparation['center'],preparation['size'])
                        generated.append({'case':item['pdb_id'],'sample_source':str(path),'sample_id':row.sample_id,'smiles':row.smiles,'searches':records})
                    except (ValueError,RuntimeError) as exc:generated.append({'case':item['pdb_id'],'sample_source':str(path),'sample_id':row.sample_id,'failure':str(exc)})
        summary={'state':'complete','native':results,'generated':generated,'generated_assessment_complete':True,'case_shortfall':3-len(chosen)}
    summary.update(policy=POLICY,completed_at=timestamp(),case_shortfall_reason='No eligible native complex met coverage, quality and exact-contact mapping criteria in the fixed resolution-ordered search budget; all exclusions exported' if len(chosen)<3 else None)
    write_json(directory/'summary.json',summary)
    return summary
