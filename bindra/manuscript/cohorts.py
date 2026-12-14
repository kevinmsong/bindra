"""Training exposure audits, FAK1 observations, and series-disjoint analogs."""
from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from bindra.manuscript.artifacts import write_json,sha256

def prepare_cohorts(out="runs/manuscript/20261012",processed="data/processed/202610",splits="data/splits/202610",max_per_group=32,max_pairs=100000):
    from bindra.data.splits import read_split
    processed=Path(processed);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cold,cold_assignment=read_split(Path(splits)/"cold_drug")
    reference,reference_assignment=read_split(Path(splits)/"random_pair")
    columns=["observation_id","ligand_ref","sequence_sha256","endpoint","p_value","is_exact",
        "assay_condition_bucket","scaffold_key","analog_pair_eligible","comparability_group_id",
        "replicate_group_id","primary_regression_eligible","uniprot_primary","leakage_key","identity_key","pair_key"]
    frames=[];fak=[];train_entities=[]
    for path in sorted((processed/"observations").glob("*.parquet")):
        frame=pd.read_parquet(path,columns=columns)
        frame["reference_partition"]=frame.observation_id.map(reference_assignment)
        train_entities.append(frame[frame.reference_partition=="train"][["ligand_ref","sequence_sha256","leakage_key","identity_key","pair_key"]].drop_duplicates())
        focal=frame[frame.uniprot_primary=="Q05397"].copy()
        if len(focal):fak.append(focal)
        eligible=frame[frame.analog_pair_eligible.astype(bool)&frame.is_exact.astype(bool)&frame.primary_regression_eligible.astype(bool)].copy()
        eligible["partition"]=eligible.observation_id.map(cold_assignment)
        eligible=eligible[eligible.partition.isin(["train","val","test"])]
        if len(eligible):frames.append(eligible)
    pd.concat(train_entities,ignore_index=True).drop_duplicates().to_parquet(out/"reference_training_entities.parquet",index=False)
    ligands=pd.concat([pd.read_parquet(p,columns=["ligand_ref","standardized_smiles","status"]) for p in sorted((processed/"ligands").glob("*.parquet"))],ignore_index=True)
    ligands=ligands[ligands.status=="OK"].drop_duplicates("ligand_ref").set_index("ligand_ref")
    if fak:
        focal=pd.concat(fak,ignore_index=True).join(ligands.standardized_smiles,on="ligand_ref")
        focal["cold_partition"]=focal.observation_id.map(cold_assignment)
        focal.to_parquet(out/"fak1_observations.parquet",index=False)
    observations=pd.concat(frames,ignore_index=True).join(ligands.standardized_smiles,on="ligand_ref",how="inner")
    # Same coarse pH/temperature bucket does NOT establish same assay; group
    # by the curator's comparability proxy, retaining its imperfect provenance.
    observations=observations.drop_duplicates(["partition","replicate_group_id","ligand_ref"])
    rng=np.random.default_rng(20261001);rows=[];groups=0
    keys=["sequence_sha256","endpoint","comparability_group_id","scaffold_key","partition"]
    # Bound construction BEFORE creating pairs. Enumerating the entire corpus
    # then repeatedly filtering it by scaffold was quadratic in series count.
    sizes=observations.groupby(keys,sort=False,dropna=False).identity_key.nunique().rename("n").reset_index()
    sizes["budget"]=np.minimum(sizes.n*(sizes.n-1),max_per_group)
    budgets=sizes.groupby(["partition","scaffold_key"]).budget.sum().reset_index()
    allowed=set()
    for partition,block in budgets.groupby("partition",sort=True):
        block=block[block.budget>0].copy()
        block["order"]=block.scaffold_key.map(lambda s:hashlib.sha256(str(s).encode()).hexdigest())
        block=block.sort_values("order");cumulative=block.budget.cumsum()
        selected=block[cumulative<=max_pairs]
        if selected.empty and len(block):selected=block.iloc[:1]
        allowed.update(zip(selected.partition,selected.scaffold_key))
    mask=[(p,s) in allowed for p,s in zip(observations.partition,observations.scaffold_key)]
    observations=observations.loc[mask]
    print(f"Analog cohort: {len(observations):,} observations in reserved series before pair construction",flush=True)
    for group,block in observations.groupby(keys,sort=True,dropna=False):
        block=block.groupby("identity_key",sort=True).agg({"ligand_ref":"first","p_value":"median","standardized_smiles":"first","observation_id":"first","leakage_key":"first"}).reset_index()
        n=len(block)
        if n<2 or not group[3]:continue
        groups+=1
        if n*(n-1)<=max_per_group:pairs=[(a,b) for a in range(n) for b in range(n) if a!=b]
        else:
            pairset=set()
            while len(pairset)<max_per_group//2:
                a,b=sorted(rng.choice(n,2,replace=False));pairset.add((int(a),int(b)))
            pairs=[(a,b) for a,b in sorted(pairset) for a,b in ((a,b),(b,a))]
        for a,b in pairs:
            seed,product=block.iloc[a],block.iloc[b]
            key=hashlib.sha256(f"{group}|{seed.ligand_ref}|{product.ligand_ref}".encode()).hexdigest()
            rows.append({"pair_id":key,"sequence_sha256":group[0],"endpoint":group[1],"comparability_group_id":group[2],
                "scaffold_key":group[3],"partition":group[4],"seed_smiles":seed.standardized_smiles,"product_smiles":product.standardized_smiles,
                "seed_observation_id":seed.observation_id,"product_observation_id":product.observation_id,
                "seed_identity":seed.identity_key,"product_identity":product.identity_key,"delta":float(product.p_value-seed.p_value)})
    pairs=pd.DataFrame(rows)
    if (pairs.seed_identity==pairs.product_identity).any():raise ValueError("self analog pair after identity aggregation")
    # Whole-series budgets and ordering above never depend on measured delta.
    def entities(partition):
        x=pairs[pairs.partition==partition];return set(x.seed_identity)|set(x.product_identity)
    violations={f"{a}_{b}":len(entities(a)&entities(b)) for a,b in (("train","val"),("train","test"),("val","test"))}
    series_violations={f"{a}_{b}":len(set(pairs[pairs.partition==a].scaffold_key)&set(pairs[pairs.partition==b].scaffold_key)) for a,b in (("train","val"),("train","test"),("val","test"))}
    if any(violations.values()) or any(series_violations.values()):raise ValueError(f"cold-drug analog leakage: {violations}, {series_violations}")
    pairs.to_parquet(out/"analog_pairs.parquet",index=False)
    split_payload=__import__('json').loads((Path(splits)/"cold_drug/manifest.json").read_text())
    qc=__import__('json').loads((processed/"qc_report.json").read_text())
    write_json(out/"cohort_manifest.json",{"split":"cold_drug","split_id":cold.split_id,
        "split_manifest_sha256":split_payload["manifest_sha256"],"split_sha256":sha256(Path(splits)/"cold_drug/manifest.json"),
        "observations_combined_sha256":qc["artifacts"]["observations"]["combined_sha256"],"pair_table_sha256":sha256(out/"analog_pairs.parquet"),
        "counts":pairs.partition.value_counts().to_dict(),"groups_before_cap":groups,"max_pairs_per_comparability_scaffold":max_per_group,
        "max_pairs_per_partition":max_pairs,"identity_overlap":violations,"series_overlap":series_violations,"pair_schema":"identity-aggregated-v2",
        "assay_policy":"same curated comparability_group_id, construct and endpoint; this is an assay proxy, not experimentally verified assay identity",
        "reference_split_id":reference.split_id,"companion_scope":"cold_drug train; its ligand pretraining must use that same scope",
        "primary_outcome":"DTA prediction performance; analog and structural validation are supporting outcomes"})
    return pairs

def audit_benchmark(benchmark,exposure,processed="data/processed/202610"):
    from bindra.data.bindingdb.standardize import standardize_smiles
    from bindra.features.types import sequence_digest
    exposure=pd.read_parquet(exposure)
    drugs={}
    for i,s in benchmark.frame.drop_duplicates("drug_index")[["drug_index","smiles"]].itertuples(index=False):
        ligand=standardize_smiles(s)
        drugs[i]=(ligand.identity_key,ligand.leakage_key)
    pairs=set(zip(exposure.sequence_sha256,exposure.identity_key))
    normalized_pairs=set(zip(exposure.sequence_sha256,exposure.leakage_key))
    molecules=set(exposure.identity_key);normalized=set(exposure.leakage_key);constructs=set(exposure.sequence_sha256)
    groups=pd.read_parquet(Path(processed)/"protein_groups.parquet")
    group_by_sequence=dict(zip(groups.sequence_sha256,groups.protein_group))
    train_groups={group_by_sequence[s] for s in constructs if s in group_by_sequence}
    frame=benchmark.frame.copy();exact=[];broad=[];ligand_flags=[];normalized_flags=[];sequence_flags=[];family_flags=[]
    for row in frame.itertuples():
        identity,parent=drugs[row.drug_index];sequence=sequence_digest(row.sequence)
        exact.append((sequence,identity) in pairs);broad.append((sequence,parent) in normalized_pairs)
        ligand_flags.append(identity in molecules);normalized_flags.append(parent in normalized)
        sequence_flags.append(sequence in constructs)
        family_flags.append(group_by_sequence.get(sequence) in train_groups if sequence in group_by_sequence else None)
    frame["training_pair_exact"]=exact;frame["training_pair_normalized"]=broad
    frame["training_ligand_exact"]=ligand_flags;frame["training_ligand_normalized"]=normalized_flags
    frame["training_construct"]=sequence_flags;frame["training_family_existing_alignment"]=family_flags
    frame["family_audit_status"]="existing alignment only; novel external sequences require alignment before family-clean claims"
    return frame
