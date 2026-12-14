"""FAK1 fishing with endpoint separation, reserved-series pools and controls."""
from pathlib import Path
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json

def ranking_metrics(labels,scores):
    from sklearn.metrics import average_precision_score
    labels=np.asarray(labels,bool);scores=np.asarray(scores,float)
    if len(labels)!=len(scores) or not np.isfinite(scores).all():raise ValueError("ranking identity/score mismatch")
    if not labels.any() or labels.all():return {"status":"undefined","reason":"ranking requires measured positives and negatives","n":len(labels)}
    order=np.argsort(-scores,kind="stable");top=max(1,int(np.ceil(.01*len(labels))))
    return {"n":len(labels),"n_actives":int(labels.sum()),"prevalence":float(labels.mean()),
        "average_precision":float(average_precision_score(labels,scores)),
        "ef1pct":float(labels[order[:top]].mean()/labels.mean()),
        **{f"recall_at_{k}":float(labels[order[:k]].sum()/labels.sum()) for k in (10,50,100)},
        "unlabeled_candidates_in_denominator":False}

def run_case(checkpoint,out="runs/manuscript/20261012",device=None):
    from bindra.platform import BindraSession
    from bindra.manuscript.structures import load_complex
    from bindra.manuscript.figures import style,save,plt,COLORS
    from rdkit import Chem,DataStructs
    from rdkit.Chem import Descriptors,rdFingerprintGenerator
    from sklearn.ensemble import RandomForestRegressor
    out=Path(out);root=out/"fishing";root.mkdir(parents=True,exist_ok=True)
    observations=pd.read_parquet(out/"fak1_observations.parquet")
    target=load_complex()[0];seed=target["smiles"];seed_mol=Chem.MolFromSmiles(seed)
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    seed_fp=fpgen.GetFingerprint(seed_mol)
    session=BindraSession(checkpoint,device=device)
    if session.payload["provenance"]["split_regime"]!="cold_drug":raise ValueError("fishing requires the clean companion")
    seqs=pd.read_parquet("data/processed/202610/sequences_raw.parquet").set_index("sequence_sha256").sequence.to_dict()
    report={"target":"FAK1/PTK2","seed_component":"P4N","pdb_id":"6YOJ","primary_endpoint":"Ki",
        "checkpoint_sha256":session.checksum,"pool_policy":"cold_drug test series only; known measured exact primary rows; seed/exact duplicates excluded",
        "assay_policy":"retain comparability proxy; mixed-assay pools cannot establish precise seed-to-analog potency changes","endpoints":{}}
    for endpoint in ("Ki","IC50"):
        data=observations[(observations.endpoint==endpoint)&observations.is_exact&observations.primary_regression_eligible].copy()
        test=data[data.cold_partition=="test"]
        if test.empty:
            report["endpoints"][endpoint]={"status":"insufficient_data","n_test":0};continue
        digest=test.groupby("sequence_sha256").ligand_ref.nunique().sort_values(ascending=False).index[0]
        test=test[test.sequence_sha256==digest].copy();training=data[(data.cold_partition=="train")&(data.sequence_sha256==digest)]
        # Cross-assay disagreement is unknown, not averaged into certainty.
        grouped=test.groupby("standardized_smiles").p_value.agg(["min","max","count"])
        grouped["active"]=(grouped["min"]>=7);grouped["inactive"]=(grouped["max"]<=5)
        n_ambiguous=int((~(grouped.active|grouped.inactive)).sum())
        grouped=grouped[grouped.active|grouped.inactive].copy()
        grouped=grouped[[Chem.MolToSmiles(Chem.MolFromSmiles(s),isomericSmiles=True)!=Chem.MolToSmiles(seed_mol,isomericSmiles=True) for s in grouped.index]]
        counts={"n_candidates":len(grouped),"n_actives":int(grouped.active.sum()),"n_measured_inactives":int(grouped.inactive.sum()),"construct":digest,
            "n_uncertain_or_intermediate_excluded":n_ambiguous,"n_training_measurements":len(training),"active_rule":"all exact pX >=7","weak_rule":"all exact pX <=5"}
        if counts["n_actives"]<10 or counts["n_measured_inactives"]<10:
            report["endpoints"][endpoint]={"status":"insufficient_data",**counts,"minimum_per_class":10}
            continue
        pool=pd.DataFrame({"smiles":grouped.index,"active":grouped.active.to_numpy(),"minimum_measured_pX":grouped['min'].to_numpy(),
            "maximum_measured_pX":grouped['max'].to_numpy(),"n_exact_measurements":grouped['count'].to_numpy()})
        test[test.standardized_smiles.isin(pool.smiles)].to_parquet(root/f"{endpoint}_pool_measurements.parquet",index=False)
        pool["affinity_score"]=session.predict_many(seqs[digest],pool.smiles.tolist(),endpoint)
        fingerprints=[];properties=[];similarity=[]
        def inputs(smiles):
            mol=Chem.MolFromSmiles(smiles);fp=fpgen.GetFingerprint(mol);array=np.zeros(2048,np.float32);DataStructs.ConvertToNumpyArray(fp,array)
            values=np.array([Descriptors.MolWt(mol),Descriptors.MolLogP(mol),Descriptors.TPSA(mol),Descriptors.NumRotatableBonds(mol),Chem.GetFormalCharge(mol)],np.float32)
            return array,values,fp
        for s in pool.smiles:
            array,values,fp=inputs(s);fingerprints.append(array);properties.append(values);similarity.append(DataStructs.TanimotoSimilarity(seed_fp,fp))
        pool["seed_similarity"]=similarity
        training=training.groupby(["comparability_group_id","standardized_smiles"]).p_value.median().reset_index()
        baselines={}
        if len(training)>=30:
            train_inputs=[inputs(s) for s in training.standardized_smiles]
            for name,train_x,test_x in [("fingerprint",[x[0] for x in train_inputs],fingerprints),("properties",[x[1] for x in train_inputs],properties)]:
                rf=RandomForestRegressor(n_estimators=500,min_samples_leaf=2,n_jobs=4,random_state=20261001)
                rf.fit(train_x,training.p_value);pool[f"{name}_score"]=rf.predict(test_x)
                baselines[name]=ranking_metrics(pool.active,pool[f"{name}_score"])
        else:baselines["status"]="insufficient comparable training observations for fitted controls"
        # Seed similarity changes only the analog-fishing order, not the measured pool.
        ranks=pool.affinity_score.rank(pct=True).to_numpy();sim_ranks=pool.seed_similarity.rank(pct=True).to_numpy()
        pool["analog_score"]=(ranks+sim_ranks)/2
        pool.to_parquet(root/f"{endpoint}_pool.parquet",index=False)
        report["endpoints"][endpoint]={"status":"scored",**counts,
            "target_only":ranking_metrics(pool.active,pool.affinity_score),
            "seed_assisted":ranking_metrics(pool.active,pool.analog_score),"similarity_only":ranking_metrics(pool.active,pool.seed_similarity),
            "fitted_baselines":baselines,"analog_rule":"equal mean of full-pool affinity and similarity percentile ranks; prespecified, not tuned on outcomes"}
        report["endpoints"][endpoint]["fingerprint_baseline_scope"]="one fixed target construct: adding its constant sequence descriptor supplies no additional ranking information"
        style();fig,ax=plt.subplots(figsize=(3.5,2.8),layout="constrained")
        for i,(name,column) in enumerate([("Target-only BINDRA","affinity_score"),("P4N-assisted","analog_score"),("Similarity","seed_similarity")]):
            order=np.argsort(-pool[column].to_numpy(),kind="stable")
            recall=np.cumsum(pool.active.to_numpy()[order])/pool.active.sum()
            ax.plot(np.arange(1,len(pool)+1)/len(pool),recall,label=name,color=COLORS[i])
        ax.plot([0,1],[0,1],ls="--",color="grey",lw=.8)
        ax.set(xlabel="Fraction of candidate pool screened",ylabel="Recall of measured actives",title=f"FAK1 fishing | {endpoint}")
        ax.legend(frameon=False,fontsize=7)
        save(fig,root/f"{endpoint}_enrichment",[root/f"{endpoint}_pool.parquet"],"Reserved-series measured candidates; seed-assisted and target-only results remain distinct.")
    write_json(root/"case_study.json",report);return report
