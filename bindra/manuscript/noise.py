"""Estimate loss scales without using held-out measurements."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bindra.manuscript.artifacts import write_json,sha256

def training_noise(root="runs/manuscript/20261012",processed="data/processed/202610",split="data/splits/202610/cold_drug"):
    from bindra.data.splits import read_split
    path=Path(root)/"training_noise.json"
    manifest=json.loads((Path(split)/"manifest.json").read_text())["manifest_sha256"]
    if path.exists():
        if json.loads(path.read_text())["split_manifest_sha256"]!=manifest:raise ValueError("noise table split mismatch")
        return path
    _,assignments=read_split(split);training={o for o,p in assignments.items() if p=="train"}
    frames=[]
    for source in sorted((Path(processed)/"observations").glob("*.parquet")):
        x=pd.read_parquet(source,columns=["observation_id","endpoint","p_value","is_exact","primary_regression_eligible","comparability_group_id","ligand_ref"])
        x=x[x.observation_id.isin(training)&x.is_exact&x.primary_regression_eligible]
        frames.append(x)
    x=pd.concat(frames,ignore_index=True)
    groups=x.groupby(["endpoint","comparability_group_id","ligand_ref"]).p_value.agg(["count","std"])
    sigma={};details={}
    for endpoint in ("Kd","Ki","IC50"):
        if endpoint in groups.index.get_level_values(0):
            part=groups.loc[endpoint];part=part[(part['count']>=2)&part['std'].notna()]
        else:part=pd.DataFrame(columns=["count","std"])
        degrees=part['count'].to_numpy()-1
        estimate=float(np.sqrt(np.sum(degrees*part['std'].to_numpy()**2)/degrees.sum())) if len(part) and degrees.sum() else 0
        # A fixed scale is explicit and label-independent when replication is absent.
        sigma[endpoint]=estimate if estimate>0 and len(part)>=10 else 1.
        details[endpoint]={"replicate_groups":len(part),"estimate":estimate if estimate else None,
            "source":"training-only pooled within-comparability-group SD" if sigma[endpoint]==estimate else "prespecified 1 p-unit Huber scale; not an estimated noise floor"}
    write_json(path,{"sigma_rep":sigma,"details":details,"split_manifest_sha256":manifest,
        "split_manifest_file_sha256":sha256(Path(split)/"manifest.json"),"training_rows":len(x),
        "held_out_labels_used":False,"assay_identity":"curated proxy; genuine replicates not guaranteed"})
    return path
