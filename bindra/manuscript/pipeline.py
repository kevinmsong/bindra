"""Sequential, resumable study execution. Status never equates launch with success."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import hashlib
import zipfile
import numpy as np
from bindra.manuscript.artifacts import write_json,timestamp,sha256
from bindra.manuscript.protocol import SEEDS,benchmark_stages,study_amendments

DEFAULT_OUT="runs/manuscript/20261012"

def source_snapshot():
    """Record working-tree source bytes, including uncommitted implementation."""
    return {str(path):sha256(path) for path in sorted(Path("bindra").rglob("*.py"))}

def archive_source(root):
    files=[*sorted(Path('bindra').rglob('*.py')),*sorted(Path('scripts').glob('*.py')),
        *sorted(Path('tests').rglob('*.py')),*sorted(Path('docs').rglob('*.md')),Path('pyproject.toml')]
    files.extend(path for path in (Path('tools/docking/requirements.lock'),) if path.exists())
    snapshot={str(path):sha256(path) for path in files}
    digest=hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()
    directory=Path(root)/'sources';directory.mkdir(parents=True,exist_ok=True)
    destination=directory/f'{digest}.zip'
    if not destination.exists():
        temporary=destination.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:archive.write(path,arcname=path.as_posix())
        temporary.replace(destination)
    write_json(directory/f'{digest}.json',{'files':snapshot,'archive_sha256':sha256(destination)})
    return {'path':str(destination),'sha256':sha256(destination)}

def _command(root,name,arguments):
    root=Path(root);log=root/"logs"/f"{name}.log";log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a",encoding="utf-8") as handle:
        handle.write(f"\nStarted {timestamp()}\n");handle.flush()
        env={**os.environ,"PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
        command=[sys.executable,"-u","-m","bindra",*arguments]
        process=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,env=env)
        while process.poll() is None:
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    from scripts.training_progress import ensure_monitor
                    ensure_monitor(root)
                except (OSError,ValueError) as exc:
                    handle.write(f"Progress monitor unavailable: {exc}\n");handle.flush()
        if process.returncode:raise subprocess.CalledProcessError(process.returncode,command)

def companion(root):
    root=Path(root)
    from bindra.manuscript.noise import training_noise
    noise=training_noise(root)
    selection_pretrain=root/"pretrain-cold_drug-companion-pretrain"
    pretrain=selection_pretrain/"refit-all-eligible"
    if not (pretrain/"complete.json").exists():
        args=["pretrain","--regime","cold_drug","--out",str(root),"--tag","companion-pretrain","--epochs","30","--patience","5","--verbose","--refit-all"]
        if (selection_pretrain/"last.pt").exists():args += ["--resume",str(selection_pretrain/"last.pt")]
        _command(root,"companion-pretrain",args)
        if not (pretrain/"complete.json").exists():raise RuntimeError("full-corpus companion pretraining did not complete")
    variants={"base":[],"ranking":["--ranking-weight","0.1"],"mean_pooling":["--no-attention-pooling"],"endpoint_balanced":["--balance-exact-endpoints"]}
    metrics=[]
    for name,flags in variants.items():
        path=root/f"cold_drug-refine-{name}"
        if not (path/"complete.json").exists():
            args=["train","--regime","cold_drug","--out",str(root),"--tag",f"refine-{name}",
                "--ligand-checkpoint",str(pretrain/"last.pt"),"--training-noise-table",str(noise),"--assay-conditioning","--strict-oom","--epochs","20","--patience","5","--lr","0.0001",*flags]
            if (path/"last.pt").exists():args += ["--resume",str(path/"last.pt")]
            _command(root,f"refine-{name}",args);write_json(path/"complete.json",{"finished_at":timestamp()})
        import torch
        checkpoint=torch.load(path/"best.pt",map_location="cpu",weights_only=False)
        metrics.append({"variant":name,"validation_pooled_rmse":checkpoint["best_metric"],"path":str(path/"best.pt"),"flags":flags})
    chosen=min(metrics,key=lambda x:x["validation_pooled_rmse"])
    write_json(root/"refinement_selection.json",{"all_variants":metrics,"chosen":chosen,"selection":"validation primary exact pooled RMSE; endpoint-specific errors also reported","test_used":False})
    for seed in SEEDS:
        path=root/f"cold_drug-companion-{seed}"
        if not (path/"complete.json").exists():
            args=["train","--regime","cold_drug","--out",str(root),"--tag",f"companion-{seed}",
                "--ligand-checkpoint",str(pretrain/"last.pt"),"--training-noise-table",str(noise),"--assay-conditioning","--strict-oom","--epochs","20","--patience","5","--lr","0.0001",
                "--seed",str(seed),*chosen["flags"]]
            if (path/"last.pt").exists():args += ["--resume",str(path/"last.pt")]
            _command(root,f"companion-{seed}",args);write_json(path/"complete.json",{"finished_at":timestamp()})
        if not (path/"heldout_test.json").exists():
            _command(root,f"companion-test-{seed}",["evaluate",str(path/"best.pt"),"--regime","cold_drug","--partition","test",
                "--i-mean-it","--out",str(path/"heldout_test.json")])
    return root/f"cold_drug-companion-{SEEDS[0]}"/"best.pt"

def generator_suite(root):
    from bindra.generation.analog import AnalogConfig,train,generate,sequences,aligned_graphs,supported_delta
    import torch
    from bindra.platform import BindraSession
    import pandas as pd
    root=Path(root);checkpoint=root/f"cold_drug-companion-{SEEDS[0]}"/"best.pt"
    pairs=pd.read_parquet(root/"analog_pairs.parquet")
    train_chemistry=set(pairs[pairs.partition=="train"].seed_smiles)|set(pairs[pairs.partition=="train"].product_smiles)
    # Fixed hash order, one seed per (target,endpoint,series); no accuracy selection.
    available=pairs[pairs.partition=="test"].sort_values("pair_id").drop_duplicates(["sequence_sha256","endpoint","scaffold_key"])
    eligible=[];exclusions=[]
    for row in available.itertuples():
        try:aligned_graphs(row.seed_smiles,row.product_smiles);eligible.append(row.Index)
        except (ValueError,RuntimeError) as exc:exclusions.append({"pair_id":row.pair_id,"reason":str(exc)})
        if len(eligible)==50:break
    queries=available.loc[eligible]
    write_json(root/"generation_query_selection.json",{"rule":"hash-ordered, one query per target/endpoint/series; graph QC before predictions",
        "selected":len(queries),"exclusions":exclusions,"shortfall":50-len(queries)})
    queries.to_parquet(root/"generation_queries.parquet",index=False)
    seqs=sequences()
    for arm in ("structured","global","uniform","shuffled","seed_only","target_shuffled"):
        for seed in SEEDS:
            path=root/"generator"/arm/f"seed-{seed}"
            if (path/"complete.json").exists():continue
            train(root/"analog_pairs.parquet",checkpoint,out=path,config=AnalogConfig(seed=seed,arm=arm),condition_cache=root/"generator"/"condition_cache")
            session=BindraSession(checkpoint)
            session.bundle(path/"best.pt",path/"bundle.json")
            generator_payload=torch.load(path/"best.pt",map_location="cpu",weights_only=False)
            reports=[]
            for query in queries.itertuples():
                output=path/"evaluation"/query.pair_id
                requested=1.0 if supported_delta(generator_payload,seqs[query.sequence_sha256],query.endpoint,1.0) else None
                samples=generate(session,path/"best.pt",seqs[query.sequence_sha256],query.seed_smiles,query.endpoint,
                    n=100,delta=requested,random_seed=seed,out=output)
                measured=pairs[(pairs.partition=="test")&(pairs.sequence_sha256==query.sequence_sha256)&(pairs.endpoint==query.endpoint)&
                    (pairs.seed_smiles==query.seed_smiles)&(pairs.comparability_group_id==query.comparability_group_id)]
                recovered=set(samples.smiles.dropna())&set(measured.product_smiles)
                from rdkit import Chem,DataStructs
                from rdkit.Chem import rdFingerprintGenerator
                fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
                valid=sorted(set(samples.smiles.dropna()))
                fps=[fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in valid]
                seed_fp=fpgen.GetFingerprint(Chem.MolFromSmiles(query.seed_smiles))
                diversity=[1-DataStructs.TanimotoSimilarity(fps[i],fps[j]) for i in range(len(fps)) for j in range(i)]
                reports.append({"query":query.pair_id,"n_samples":len(samples),"raw_validity":float(samples.raw_valid.mean()),
                    "requested_delta":requested,"repaired_validity":float(samples.repaired_valid.mean()),
                    "uniqueness":float(samples.smiles.dropna().nunique()/max(1,samples.smiles.notna().sum())),
                    "novelty_vs_generator_training":sum(s not in train_chemistry for s in valid)/len(valid) if valid else None,
                    "novelty_scope_note":"generator pair corpus only; conditioning-model chemistry exposure requires a separate audit",
                    "mean_seed_similarity":float(np.mean([DataStructs.TanimotoSimilarity(seed_fp,f) for f in fps])) if fps else None,
                    "internal_diversity":float(np.mean(diversity)) if diversity else None,
                    "scaffold_retention_over_all_samples":float(samples.scaffold_preserved.mean()),
                    "measured_analog_recovered":len(recovered),"measured_analogs_available":measured.product_smiles.nunique(),
                    "recovered_smiles":sorted(recovered),"predicted_improvement_is_not_measured_improvement":True})
            write_json(path/"evaluation.json",{"queries":reports,"sample_budget":100,"arm":arm,"seed":seed})
            write_json(path/"complete.json",{"finished_at":timestamp()})

def structural_suite(root):
    from bindra.platform import BindraSession
    from bindra.manuscript.structures import select_panel,validate_complex,load_complex
    root=Path(root);session=BindraSession(root/f"cold_drug-companion-{SEEDS[0]}"/"best.pt")
    panel=select_panel(root/"structures");complexes=panel["complexes"];results=[];exclusions=[]
    for i,item in enumerate(complexes):
        path=root/"structures"/item["pdb_id"]/"validation.json"
        if path.exists():results.append(json.loads(path.read_text()));continue
        # Choose a different UniProt group, rather than another complex of the same target.
        next_case=next(case for case in complexes if case["target"]!=item["target"])
        try:
            load_complex(item["pdb_id"],item["component"])
            swap=load_complex(next_case["pdb_id"],next_case["component"])[0]["sequence"]
        except (ValueError,KeyError) as exc:
            exclusions.append({**item,"reason":str(exc),"stage":"mapping QC before scoring"});continue
        result=validate_complex(session,item["pdb_id"],item["component"],out=root/"structures",swap_sequence=swap)
        results.append(result)
    write_json(root/"structures"/"summary.json",{"complexes_scored":len(results),"panel":panel,"results":results,"exclusions":exclusions})

def prepare(root=DEFAULT_OUT):
    from bindra.manuscript.protocol import prepare as prepare_protocol
    from bindra.manuscript.cohorts import prepare_cohorts
    from bindra.manuscript.literature import build_registry
    from bindra.manuscript.structures import select_panel
    root=Path(root)
    if not (root/"protocol.json").exists():prepare_protocol(root)
    build_registry(root)
    if study_amendments(root).get('supporting_experiments_deferred'):return root
    if not (root/"analog_pairs.parquet").exists():prepare_cohorts(root)
    select_panel(root/"structures")
    return root

def run(root=DEFAULT_OUT,stage="all"):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    scheduled_benchmarks=benchmark_stages(root)
    supporting={'companion','generator','structures','fishing'}
    deferred=study_amendments(root).get('supporting_experiments_deferred',False)
    if deferred and stage in supporting:raise ValueError('supporting experiments are deferred from the active Davis-only study')
    if stage in ("davis_bindra","davis_global","kiba_bindra","kiba_global") and stage not in scheduled_benchmarks:
        raise ValueError(f"{stage} is excluded by the active execution policy")
    lock=root/"worker.lock"
    try:descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f"worker lock exists at {lock}; inspect active PID before resuming")
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    state_path=root/"status.json"
    state=json.loads(state_path.read_text()) if state_path.exists() else {"steps":{},"primary_outcome":"DTA prediction performance"}
    state.update(pid=os.getpid(),started_at=timestamp(),state="running")
    state.pop('error',None);state.pop('finished_at',None)
    operations={"prepare":lambda:prepare(root),
        "davis_bindra":lambda:_command(root,"davis_bindra",["manuscript","benchmark","--dataset","davis","--model","bindra","--out",str(root)]),
        "davis_global":lambda:_command(root,"davis_global",["manuscript","benchmark","--dataset","davis","--model","bindra_global","--out",str(root)]),
        "kiba_bindra":lambda:_command(root,"kiba_bindra",["manuscript","benchmark","--dataset","kiba","--model","bindra","--out",str(root)]),
        "kiba_global":lambda:_command(root,"kiba_global",["manuscript","benchmark","--dataset","kiba","--model","bindra_global","--out",str(root)]),
        "companion":lambda:companion(root),"generator":lambda:generator_suite(root),
        "structures":lambda:structural_suite(root),
        "fishing":lambda:__import__('bindra.manuscript.fishing',fromlist=['run_case']).run_case(root/f"cold_drug-companion-{SEEDS[0]}"/"best.pt",root),
        "report":lambda:__import__('bindra.manuscript.report',fromlist=['build_report']).build_report(root)}
    try:
        try:
            from scripts.training_progress import ensure_monitor
            ensure_monitor(root)
        except (OSError,ValueError) as exc:print(f"Progress monitor unavailable: {exc}",flush=True)
        for name,operation in operations.items():
            if deferred and name in supporting:continue
            if stage!="all" and name!=stage:continue
            if name in ("davis_bindra","davis_global","kiba_bindra","kiba_global") and name not in scheduled_benchmarks:continue
            if state["steps"].get(name,{}).get("state")=="complete":continue
            state["active_step"]=name;state["steps"][name]={"state":"running","started_at":timestamp(),"source_sha256":source_snapshot(),"source_archive":archive_source(root)};write_json(state_path,state)
            operation()
            state["steps"][name].update(state="complete",finished_at=timestamp());write_json(state_path,state)
        state.update(state="complete" if stage=="all" else "stage_complete",finished_at=timestamp(),active_step=None)
    except BaseException as exc:
        state.update(state="failed",error=f"{type(exc).__name__}: {exc}",finished_at=timestamp())
        if state.get("active_step"):state["steps"][state["active_step"]].update(state="failed",error=state["error"])
        raise
    finally:
        write_json(state_path,state);lock.unlink(missing_ok=True)
        if state["state"]=="complete" and (root/"report_status.json").exists():
            report=json.loads((root/"report_status.json").read_text())
            report["all_experiments_complete"]=not report.get("pending") and report.get("supporting_experiments_complete",False)
            write_json(root/"report_status.json",report)
    return state
