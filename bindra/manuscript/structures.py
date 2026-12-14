"""Crystal contacts with explicit PDB residue and chemical atom mappings."""
from __future__ import annotations
from pathlib import Path
import io
import numpy as np
from bindra.manuscript.artifacts import write_json, sha256

def fetch(url, path):
    import requests
    path = Path(path)
    if not path.exists():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary=path.with_suffix(path.suffix+".tmp")
        temporary.write_bytes(response.content)
        temporary.replace(path)
    return path

def load_complex(pdb_id="6YOJ", component="P4N", *, root="data/external/structures", ligand_asym=None):
    import json
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from rdkit import Chem
    root=Path(root)/pdb_id.upper()
    cif=fetch(f"https://files.rcsb.org/download/{pdb_id}.cif",root/"complex.cif")
    ccd=fetch(f"https://files.rcsb.org/ligands/download/{component}.cif",root/f"{component}.cif")
    entry=json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}",root/"entry.json").read_text())
    d=MMCIF2Dict(str(cif));c=MMCIF2Dict(str(ccd))
    resolution=min(entry["rcsb_entry_info"].get("resolution_combined",[float("inf")]))
    if "X-RAY DIFFRACTION" not in [x["method"] for x in entry.get("exptl",[])]:raise ValueError("not an X-ray structure")
    if resolution>2.5:raise ValueError("resolution exceeds 2.5 A")
    # Refuse covalent links to the bound component, including noncovalent
    # entries whose chosen instance is covalently attached.
    for i,kind in enumerate(d.get("_struct_conn.conn_type_id",[])):
        if kind.startswith("covale") and component in [d.get(f"_struct_conn.ptnr{k}_label_comp_id",[])[i] for k in (1,2)]:
            raise ValueError("covalently attached ligand")
    n=len(d["_atom_site.id"])
    rows=[{key:d[f"_atom_site.{key}"][i] for key in ["label_comp_id","label_asym_id","label_atom_id","label_seq_id","auth_asym_id","auth_seq_id","pdbx_PDB_ins_code","type_symbol","Cartn_x","Cartn_y","Cartn_z","occupancy","label_alt_id","pdbx_PDB_model_num"]} for i in range(n)]
    rows=[r for r in rows if r["pdbx_PDB_model_num"]=="1" and r["type_symbol"] not in ("H","D")]
    ligand_rows=[r for r in rows if r["label_comp_id"]==component]
    if not ligand_rows:raise ValueError("component absent")
    asym=ligand_asym or sorted({r["label_asym_id"] for r in ligand_rows})[0]
    ligand_rows=[r for r in ligand_rows if r["label_asym_id"]==asym]
    auth=ligand_rows[0]["auth_asym_id"]
    def best_alt(records):
        chosen={}
        groups={}
        for r in records:groups.setdefault((r["label_asym_id"],r["label_seq_id"]),[]).append(r)
        consistent=[]
        for block in groups.values():
            alternatives={r["label_alt_id"] for r in block if r["label_alt_id"] not in (".","?")}
            selected=min(alternatives,key=lambda alt:(-sum(float(r["occupancy"]) for r in block if r["label_alt_id"]==alt),alt)) if alternatives else None
            consistent.extend(r for r in block if r["label_alt_id"] in (".","?",selected))
        for r in sorted(consistent,key=lambda x:(-float(x["occupancy"]),x["label_alt_id"])):
            chosen.setdefault((r["label_asym_id"],r["label_seq_id"],r["label_atom_id"]),r)
        return list(chosen.values())
    ligand_rows=best_alt(ligand_rows)
    if any(float(r["occupancy"])<.8 for r in ligand_rows):raise ValueError("ligand occupancy below 0.8")
    # Chemical topology comes from CCD, never from an arbitrary geometric bond threshold.
    names=c["_chem_comp_atom.atom_id"];symbols=c["_chem_comp_atom.type_symbol"]
    mol=Chem.RWMol();atom_lookup={}
    for i,(name,symbol) in enumerate(zip(names,symbols)):
        if symbol in ("H","D"):continue
        atom=Chem.Atom(symbol.title())
        atom.SetFormalCharge(int(c["_chem_comp_atom.charge"][i]))
        atom_lookup[name]=mol.AddAtom(atom)
    orders={"SING":Chem.BondType.SINGLE,"DOUB":Chem.BondType.DOUBLE,"TRIP":Chem.BondType.TRIPLE,"AROM":Chem.BondType.AROMATIC}
    for a,b,order in zip(c["_chem_comp_bond.atom_id_1"],c["_chem_comp_bond.atom_id_2"],c["_chem_comp_bond.value_order"]):
        if a in atom_lookup and b in atom_lookup:mol.AddBond(atom_lookup[a],atom_lookup[b],orders[order])
    name_by_index={i:name for name,i in atom_lookup.items()}
    coords_by_name={r["label_atom_id"]:np.array([float(r[k]) for k in ("Cartn_x","Cartn_y","Cartn_z")]) for r in ligand_rows}
    if set(atom_lookup)!=set(coords_by_name):raise ValueError("incomplete ligand coordinates")
    ligand=mol.GetMol();Chem.SanitizeMol(ligand)
    descriptor_path=fetch(f"https://data.rcsb.org/rest/v1/core/chemcomp/{component}",root/f"{component}.json")
    descriptor=json.loads(descriptor_path.read_text())["rcsb_chem_comp_descriptor"]
    smiles=descriptor.get("SMILES_stereo") or descriptor["SMILES"]
    standard=Chem.MolFromSmiles(smiles)
    if standard is None:raise ValueError("invalid CCD stereo descriptor")
    smiles=Chem.MolToSmiles(standard,isomericSmiles=True);standard=Chem.MolFromSmiles(smiles)
    conformer=Chem.Conformer(ligand.GetNumAtoms())
    for i,name in name_by_index.items():conformer.SetAtomPosition(i,coords_by_name[name].tolist())
    ligand.AddConformer(conformer)
    Chem.AssignStereochemistryFrom3D(ligand)
    matches=ligand.GetSubstructMatches(standard,uniquify=False,useChirality=True,maxMatches=4096)
    if not matches:raise ValueError("CCD/crystal-to-stereochemical-SMILES mapping failed")
    match=min(matches)
    atom_names=[name_by_index[i] for i in match]
    if set(atom_names)!=set(coords_by_name):raise ValueError("incomplete ligand coordinates")
    ligand_coords=np.stack([coords_by_name[name] for name in atom_names])
    polymer=[r for r in rows if r["auth_asym_id"]==auth and r["label_seq_id"] not in (".","?")]
    if not polymer:raise ValueError("no uniquely associated protein chain")
    chains={r["label_asym_id"] for r in polymer}
    if len(chains)!=1:raise ValueError("ambiguous associated polymer chain")
    label_chain=next(iter(chains))
    polymer=best_alt([r for r in polymer if r["label_asym_id"]==label_chain])
    entity_ids={d["_atom_site.label_entity_id"][i] for i in range(n) if d["_atom_site.label_asym_id"][i]==label_chain}
    if len(entity_ids)!=1:raise ValueError("ambiguous associated polymer entity")
    entity_id=next(iter(entity_ids))
    entity_path=fetch(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{entity_id}",root/f"polymer-{entity_id}.json")
    entity=json.loads(entity_path.read_text())
    accessions=[x["database_accession"] for x in entity.get("rcsb_polymer_entity_container_identifiers",{}).get("reference_sequence_identifiers",[]) if x.get("database_name")=="UniProt"]
    discrepancies=[]
    for i,chain in enumerate(d.get("_struct_ref_seq_dif.pdbx_pdb_strand_id",[])):
        if auth not in chain.split(","):continue
        discrepancies.append({key:d.get(f"_struct_ref_seq_dif.{key}",[None]*len(d["_struct_ref_seq_dif.pdbx_pdb_strand_id"]))[i]
            for key in ("seq_num","mon_id","db_mon_id","db_seq_num","details","pdbx_auth_seq_num","pdbx_pdb_ins_code")})
    scheme=d["_pdbx_poly_seq_scheme.asym_id"]
    seq_scheme=[i for i,x in enumerate(scheme) if x==label_chain]
    from Bio.SeqUtils import seq1
    sequence="".join(seq1(d["_pdbx_poly_seq_scheme.mon_id"][i],custom_map={"MSE":"M"}) for i in seq_scheme)
    mappings=[];distance=np.full((len(sequence),len(atom_names)),np.nan);ca_coordinates=np.full((len(sequence),3),np.nan)
    for i in seq_scheme:
        position=int(d["_pdbx_poly_seq_scheme.seq_id"][i])-1
        atoms=[r for r in polymer if int(r["label_seq_id"])-1==position]
        mappings.append({"sequence_index":position,"label_seq_id":position+1,
            "auth_seq_id":d["_pdbx_poly_seq_scheme.auth_seq_num"][i],
            "pdb_seq_num":d["_pdbx_poly_seq_scheme.pdb_seq_num"][i],
            "deposited_residue":d["_pdbx_poly_seq_scheme.mon_id"][i],
            "observed_residue_names":sorted({r["label_comp_id"] for r in atoms}),
            "selected_alternate_locations":sorted({r["label_alt_id"] for r in atoms}),
            "insertion_code":d["_pdbx_poly_seq_scheme.pdb_ins_code"][i],"resolved":bool(atoms)})
        if atoms:
            xyz=np.array([[float(r[k]) for k in ("Cartn_x","Cartn_y","Cartn_z")] for r in atoms])
            distance[position]=np.linalg.norm(xyz[:,None,:]-ligand_coords[None,:,:],axis=-1).min(0)
            ca=[r for r in atoms if r["label_atom_id"]=="CA"]
            if ca:ca_coordinates[position]=[float(ca[0][k]) for k in ("Cartn_x","Cartn_y","Cartn_z")]
    if np.isfinite(distance[:,0]).mean()<.8:raise ValueError("less than 80% of construct resolved")
    metadata={"pdb_id":pdb_id,"component":component,"sequence":sequence,"smiles":smiles,
        "resolution":resolution,"protein_label_chain":label_chain,"protein_author_chain":auth,
        "ligand_label_asym":asym,"atom_names_in_smiles_order":atom_names,
        "equivalent_atom_mappings":len(matches),"atom_mapping_rule":"lexicographically minimum full CCD graph match",
        "residue_mapping":mappings,"reference_accessions":accessions,"sequence_discrepancies":discrepancies,
        "deposited_mutation_annotation":entity.get("entity_poly",{}).get("pdbx_mutation"),
        "sources":{str(p):sha256(p) for p in (cif,ccd,descriptor_path,entity_path,root/"entry.json")},
        "ca_coordinates":ca_coordinates.tolist(),"stereochemistry_source":"CCD stereochemical SMILES; crystal-coordinate chirality checked during mapping",
        "source_url":f"https://www.rcsb.org/structure/{pdb_id}"}
    return metadata,distance,ligand_coords

def contact_scores(export,distance,*,seed=20261001):
    from sklearn.metrics import average_precision_score
    from scipy.stats import spearmanr
    physical=np.array([x in ("atom","bond") for x in export.token_types])
    if export.token_residue is None:raise ValueError("ligand-to-protein attention is required")
    l2p=export.token_residue[physical]
    residue=l2p.mean(0)
    pair=np.zeros_like(export.residue_atom)
    for values,atoms in zip(l2p,[a for a,m in zip(export.token_to_atom,physical) if m]):
        for atom in atoms:pair[:,atom]+=values/len(atoms)
    if distance.shape!=pair.shape:raise ValueError("attention-to-crystal atom/sequence mapping shape mismatch")
    observed=np.isfinite(distance).all(1)
    rng=np.random.default_rng(seed);results={}
    for cutoff in (3.5,4.,5.):
        contacts=distance[observed]<=cutoff;positive=contacts.any(1)
        def ap(truth,score):return float(average_precision_score(truth,score)) if truth.any() and not truth.all() else None
        r=residue[observed];a=pair[observed]
        atom_salience=export.residue_atom[observed].sum(0)
        entry={"resolved_residues":int(observed.sum()),"contact_residues":int(positive.sum()),
            "residue_ap":ap(positive,r),"residue_uniform_ap":float(positive.mean()),
            "pair_l2p_ap":ap(contacts.ravel(),a.ravel()),"pair_p2l_ap":ap(contacts.ravel(),export.residue_atom[observed].ravel()),
            "pair_uniform_ap":float(contacts.mean()),"ligand_atom_contact_ap":ap(contacts.any(0),atom_salience),
            "ligand_atom_l2p_ap":ap(contacts.any(0),a.sum(0)),"ligand_atom_uniform_ap":float(contacts.any(0).mean()),
            "top10_enrichment":float(positive[np.argsort(-r,kind="stable")[:10]].mean()/positive.mean()) if positive.any() else None,
            "permuted_residue_ap":[],"permuted_pair_ap":[],"permuted_ligand_atom_ap":[]}
        for _ in range(200):
            order=rng.permutation(len(r));entry["permuted_residue_ap"].append(ap(positive,r[order]))
            entry["permuted_pair_ap"].append(ap(contacts.ravel(),a[order].ravel()))
            entry["permuted_ligand_atom_ap"].append(ap(contacts.any(0),atom_salience[rng.permutation(len(atom_salience))]))
        results[str(cutoff)]=entry
    return results,residue,pair,observed

def validate_complex(session,pdb_id="6YOJ",component="P4N",*,out="runs/manuscript/structures", endpoint="Ki",swap_sequence=None):
    from bindra.manuscript.figures import style,save,plt
    metadata,distance,xyz=load_complex(pdb_id,component)
    root=Path(out)/pdb_id
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/"mapping.json",metadata)
    np.savez_compressed(root/"contacts.npz",distance=distance,ligand_coordinates=xyz)
    export,model_out=session.explain(metadata["sequence"],metadata["smiles"],endpoint)
    export.write(root)
    report,residue,pair,observed=contact_scores(export,distance)
    gradient=session.gradient_attribution(metadata["sequence"],metadata["smiles"],endpoint)
    from sklearn.metrics import average_precision_score
    from scipy.stats import spearmanr
    physical=np.array([x in ('atom','bond') for x in export.token_types])
    head=export.attention_by_layer_head[-1][:,observed][:,:,physical]
    fusion=model_out.fusion
    ligand_mask=fusion.ligand_mask[0];protein_mask=fusion.protein_mask[0]
    import torch
    l2p=torch.stack([layer[0][:,ligand_mask][:,:,protein_mask] for layer in fusion.l2p_attention]).detach().float().cpu().numpy()
    l2p_head=l2p[-1][:,physical][:,:,observed]
    np.savez_compressed(root/'attention_directions.npz',protein_to_ligand=export.attention_by_layer_head,
        ligand_to_protein=l2p,physical_token_mask=physical,resolved_residue_mask=observed)
    report["sensitivity"]={"gradient_residue_ap_4A":float(average_precision_score((distance[observed]<=4).any(1),gradient[observed])),
        "gradient_attention_spearman":float(spearmanr(gradient[observed],residue[observed]).statistic),
        "prediction":session.predict(metadata["sequence"],metadata["smiles"],endpoint),
        "head_pairwise_spearman":[[float(spearmanr(a.ravel(),b.ravel()).statistic) for b in head] for a in head],
        "l2p_head_pairwise_spearman":[[float(spearmanr(a.ravel(),b.ravel()).statistic) for b in l2p_head] for a in l2p_head],
        "head_agreement_scope":"last layer, physical tokens and resolved construct residues; both directions exported unaveraged"}
    report["controls"]=sensitivity_controls(session,metadata,export,residue,observed,endpoint,swap_sequence)
    write_json(root/"validation.json",report)
    style();fig,axes=plt.subplots(2,1,figsize=(7.1,4.7),layout="constrained",height_ratios=[1,1.5])
    positions=np.arange(len(residue));axes[0].plot(positions+1,residue,color="#0072B2",lw=1)
    contact=(distance[observed]<=4).any(1)
    hit_positions=positions[observed][contact]
    axes[0].scatter(hit_positions+1,residue[hit_positions],s=8,color="#E69F00",label="Crystal contact (4 Å)",zorder=3)
    case="FAK1–P4N" if pdb_id=="6YOJ" else f"{pdb_id}–{component}"
    axes[0].set(xlabel="Deposited construct residue",ylabel="Physical-token attention",title=f"{case} | {metadata['resolution']:.2f} Å")
    axes[0].legend(frameon=False,fontsize=7)
    image=axes[1].imshow(pair[observed].T,aspect="auto",cmap="viridis",vmin=0)
    contour=(distance[observed]<=4).T
    yy,xx=np.where(contour);axes[1].scatter(xx,yy,s=2,facecolors="none",edgecolors="white",lw=.25)
    axes[1].set(xlabel="Resolved residue index (mapping supplied)",ylabel="Ligand atom index",title="Derived ligand-to-protein attention; crystal contacts outlined")
    fig.colorbar(image,ax=axes[1],label="Attention contribution")
    save(fig,root/"structural_validation",[root/"mapping.json",root/"validation.json",root/"ibam_matrices.npz"],
        "Attention is an explanation signal; agreement with crystal contacts does not establish a physical mechanism.")
    # Coordinate overlay is a rendering of the experimental structure, not a predicted pose.
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    ca=np.array([[np.nan if v is None else v for v in row] for row in metadata["ca_coordinates"]],float)
    resolved=np.isfinite(ca).all(1)
    segments=[];values=[]
    for i in range(len(ca)-1):
        if resolved[i] and resolved[i+1] and np.linalg.norm(ca[i]-ca[i+1])<5:
            segments.append([ca[i],ca[i+1]]);values.append((residue[i]+residue[i+1])/2)
    fig=plt.figure(figsize=(4.2,3.6),layout="constrained");ax=fig.add_subplot(111,projection="3d")
    lines=Line3DCollection(segments,cmap="viridis",linewidth=1.5);lines.set_array(np.array(values));lines.set_clim(0,max(residue));ax.add_collection3d(lines)
    from rdkit import Chem
    mol=Chem.MolFromSmiles(metadata["smiles"])
    for bond in mol.GetBonds():
        coordinates=xyz[[bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()]]
        ax.plot(*coordinates.T,color="#D55E00",lw=1.5)
    ax.scatter(*xyz.T,s=10,color="#E69F00",label=f"Crystal ligand {component}")
    all_coords=np.vstack([ca[resolved],xyz]);center=all_coords.mean(0);radius=np.ptp(all_coords,axis=0).max()/2
    ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
    ax.set_box_aspect((1,1,1));ax.set_axis_off();ax.view_init(25,35)
    ax.set_title(f"{case} | experimental coordinates",fontsize=9);ax.legend(frameon=False,fontsize=7)
    fig.colorbar(lines,ax=ax,shrink=.65,pad=.02,label="Residue attention")
    save(fig,root/"crystal_attention_overlay",[root/"mapping.json",root/"ibam_matrices.npz"],
        "Experimental crystal backbone and ligand coordinates with model residue salience; not a predicted binding pose or interaction energy.")
    return report

def sensitivity_controls(session,metadata,export,residue,observed,endpoint,swap_sequence=None):
    """Prediction sensitivity and explanation stability; no causal claims."""
    import torch
    from rdkit import Chem
    from scipy.stats import spearmanr
    from bindra.heads.affinity import ENDPOINT_INDEX
    from bindra.model import BindraModel
    physical=np.array([x in ("atom","bond") for x in export.token_types])
    sequence,smiles=metadata["sequence"],metadata["smiles"]
    baseline=session.predict(sequence,smiles,endpoint)[endpoint]
    result={"prediction_pX":baseline,"interpretation":"model sensitivity, not experimental mutation effects or a causal mechanism",
        "input_representation":[],"feature_occlusion":[]}
    for variant in Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(smiles),2,randomSeed=20261001):
        altered,_=session.explain(sequence,variant,endpoint)
        mask=np.array([x in ("atom","bond") for x in altered.token_types])
        salience=altered.token_residue[mask].mean(0)
        result["input_representation"].append({"smiles":variant,
            "residue_spearman":float(spearmanr(residue[observed],salience[observed]).statistic),
            "prediction_pX":session.predict(sequence,variant,endpoint)[endpoint]})
    features=session.protein(sequence).residue_features.to(session.device,dtype=torch.float32)
    ligand=session.model.ligand_encoder.collate_smiles([smiles]).to(session.device)
    original_mask=torch.ones(1,len(sequence),dtype=torch.bool,device=session.device)
    rng=np.random.default_rng(20261001);ranked=np.flatnonzero(observed)[np.argsort(-residue[observed],kind="stable")]
    for count in (1,5,10):
        for rule,selected in (("highest_attention",ranked[:count]),("matched_random",rng.choice(np.flatnonzero(observed),count,replace=False))):
            modified=features.clone();modified[torch.as_tensor(selected.copy(),device=session.device)]=0
            with torch.no_grad():output=session.model(modified[None],original_mask,ligand,assay=session.assay(endpoint))
            score=float(output.prediction.values[0,ENDPOINT_INDEX[endpoint]])
            result["feature_occlusion"].append({"rule":rule,"count":count,"sequence_indices":selected.tolist(),"prediction_pX":score,"delta_from_unperturbed":score-baseline})
    result["ligand_swap"]={"smiles":"CC(=O)Oc1ccccc1C(=O)O","predictions":session.predict(sequence,"CC(=O)Oc1ccccc1C(=O)O",endpoint),"binding_status":"unmeasured control, not a negative"}
    if swap_sequence:
        result["target_swap"]={"sequence":swap_sequence,"predictions":session.predict(swap_sequence,smiles,endpoint),"binding_status":"unmeasured control, not a negative"}
    else:result["target_swap"]={"status":"not_run","reason":"no prespecified countertarget construct supplied"}
    original=session.model
    try:
        torch.manual_seed(20261001)
        randomized=BindraModel(session.config).to(session.device).eval().requires_grad_(False)
        session.model=randomized
        altered,_=session.explain(sequence,smiles,endpoint)
        salience=altered.token_residue[physical].mean(0)
        result["parameter_randomization"]={"seed":20261001,"scope":"all downstream ligand/adapters/fusion/affinity weights; fixed ESM unchanged",
            "residue_spearman":float(spearmanr(residue[observed],salience[observed]).statistic),"prediction":session.predict(sequence,smiles,endpoint)}
    finally:session.model=original
    return result

PANEL_TARGETS = ("Q05397","P00533","P24941","P15056","P28482","P35968","P31749",
    "P03367","P00734","P00374","P07900","P00918","P41143","P10275","P03372","P00742",
    "P08238","P10636","P37231","P08684")
PANEL_QC_VERSION="stereo-conformer-associated-uniprot-v3"

def select_panel(out="runs/manuscript/20261012/structures"):
    """Lock quality-selected structures before any model prediction is read."""
    import json,requests
    out=Path(out);path=out/"panel.json"
    if path.exists():
        previous=json.loads(path.read_text())
        if previous.get("quality_control_version")==PANEL_QC_VERSION:return previous
        if list(out.glob("*/validation.json")):raise ValueError("panel QC changed after scoring; use a new study directory")
        archived=out/"panel.before-qc-v3.json"
        if not archived.exists():write_json(archived,previous)
    focal=load_complex("6YOJ","P4N")[0]
    if "Q05397" not in focal["reference_accessions"]:raise ValueError("focal ligand is not associated with the FAK1 entity")
    selected=[{"pdb_id":"6YOJ","component":"P4N","target":"Q05397","selection":"prespecified focal case"}]
    exclusions=[]
    for target in PANEL_TARGETS:
        query={"query":{"type":"group","logical_operator":"and","nodes":[
            {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession","operator":"exact_match","value":target}},
            {"type":"terminal","service":"text","parameters":{"attribute":"exptl.method","operator":"exact_match","value":"X-RAY DIFFRACTION"}},
            {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_entry_info.resolution_combined","operator":"less_or_equal","value":2.5}},
            {"type":"terminal","service":"text","parameters":{"attribute":"rcsb_entry_info.nonpolymer_entity_count","operator":"greater_or_equal","value":1}}]},
            "return_type":"entry","request_options":{"paginate":{"start":0,"rows":20},"sort":[{"sort_by":"rcsb_entry_info.resolution_combined","direction":"asc"}]}}
        response=requests.post("https://search.rcsb.org/rcsbsearch/v2/query",json=query,timeout=90)
        if response.status_code==204:exclusions.append({"target":target,"reason":"no qualifying entries"});continue
        response.raise_for_status()
        ids=sorted(response.json().get("result_set",[]),key=lambda x:(x.get("score",0),x["identifier"]))
        # Search already orders by resolution; retain it instead of score ordering.
        ids=response.json().get("result_set",[])
        count=sum(x["target"]==target for x in selected)
        for hit in ids:
            pdb=hit["identifier"]
            if any(x["pdb_id"]==pdb for x in selected):continue
            root=Path("data/external/structures")/pdb
            entry=json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}",root/"entry.json").read_text())
            components=[]
            for entity in entry["rcsb_entry_container_identifiers"].get("non_polymer_entity_ids",[]):
                obj=json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb}/{entity}",root/f"entity-{entity}.json").read_text())
                comp=obj["pdbx_entity_nonpoly"]["comp_id"]
                info=json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp}",root/f"{comp}.json").read_text())
                mass=info["chem_comp"].get("formula_weight",0)
                if 200<=mass<=900:components.append(comp)
            for comp in sorted(set(components)):
                try:
                    metadata,_,_=load_complex(pdb,comp)
                    if target not in metadata["reference_accessions"]:raise ValueError("ligand-associated chain is not the queried UniProt target")
                    from rdkit import Chem
                    if Chem.MolFromSmiles(metadata["smiles"]).GetNumAtoms()>64:raise ValueError("over 64 heavy atoms")
                    selected.append({"pdb_id":pdb,"component":comp,"target":target,"resolution":metadata["resolution"],
                        "selection":"resolution-ordered query; component code tie-break; chemical and mapping QC"})
                    count+=1;break
                except (ValueError,KeyError,RuntimeError) as exc:
                    exclusions.append({"pdb_id":pdb,"component":comp,"target":target,"reason":str(exc)})
            if count>=3:break
        if len(selected)>=30 and len({x["target"] for x in selected})>=10:break
    # Round-robin selection prevents the earliest targets exhausting the quota.
    groups={t:[x for x in selected if x["target"]==t] for t in PANEL_TARGETS}
    balanced=[groups[t][i] for i in range(3) for t in PANEL_TARGETS if len(groups[t])>i][:30]
    panel={"selection_locked_before_predictions":True,"quality_control_version":PANEL_QC_VERSION,"complexes":balanced,"exclusions":exclusions,
        "target_groups":len({x["target"] for x in balanced}),"group_definition":"UniProt accession; family dependence analyzed separately",
        "target_shortfall":max(0,10-len({x["target"] for x in balanced})),"complex_shortfall":max(0,30-len(balanced))}
    write_json(path,panel);return panel
