"""Manuscript experiment runner and unified BINDRA design interface."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

def main(argv=None):
    parser=argparse.ArgumentParser(prog="bindra manuscript",description="Binding INference Design Retrieval and Attention: DTA-first manuscript studies")
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser('followup-study',help='Queued frozen-encoder architecture/generalization study; existing ensemble study has GPU priority.')
    from bindra.manuscript.followup_study import STAGES as FOLLOWUP_STAGES
    p.add_argument('--out',default='runs/manuscript/20261018/architecture-generalization')
    p.add_argument('--stage',choices=['all',*FOLLOWUP_STAGES],default='all');p.add_argument('--device',default='auto')
    p.add_argument('--wait-for-current',action='store_true')
    p=sub.add_parser('ensemble-study',help='Execute the fixed three-model Davis ensemble supporting study.')
    p.add_argument('--out',default='runs/manuscript/20261017/ensemble-case-studies')
    from bindra.manuscript.ensemble_study import STAGES
    p.add_argument('--stage',choices=['all',*STAGES],default='all');p.add_argument('--device',default=None)
    for name in ('broad','prepare-broad','cache-protein-last','optimize-davis'):
        p=sub.add_parser(name);p.add_argument('--out',default='runs/manuscript/20261012/broad-esmc-last')
    for name in ("prepare","run","status","report"):
        p=sub.add_parser(name);p.add_argument("--out",default="runs/manuscript/20261012")
        if name=="run":p.add_argument("--stage",default="all",choices=["all","prepare","davis_bindra","davis_global","companion","generator","structures","fishing","report"])
    p=sub.add_parser("benchmark");p.add_argument("--out",default="runs/manuscript/20261012");p.add_argument("--dataset",choices=["davis"],required=True)
    p.add_argument("--model",choices=["bindra","bindra_global"],default="bindra");p.add_argument("--device",default=None)
    p.add_argument('--ligand-pretraining');p.add_argument('--protein-last-initial');p.add_argument('--protein-upstream-cache')
    from bindra.manuscript.benchmark_training import BINDRA_PROFILES
    p.add_argument('--architecture',choices=list(BINDRA_PROFILES),default=None)
    p=sub.add_parser("design");p.add_argument("--bundle",required=True);p.add_argument("--sequence",required=True);p.add_argument("--seed-smiles",required=True)
    p.add_argument("--endpoint",choices=["Kd","Ki","IC50"],default="Ki");p.add_argument("--samples",type=int,default=100)
    p.add_argument("--delta",type=float,default=None);p.add_argument("--random-seed",type=int,default=20261001);p.add_argument("--out",required=True)
    args=parser.parse_args(argv)
    if args.action=='followup-study':
        from bindra.manuscript.followup_study import run
        run(args.out,args.stage,device=args.device,wait=args.wait_for_current)
    elif args.action=='ensemble-study':
        from bindra.manuscript.ensemble_study import run
        run(args.out,args.stage,args.device)
    elif args.action=='optimize-davis':
        from bindra.manuscript.davis_optimization import run
        run(args.out)
    elif args.action in ('broad','prepare-broad','cache-protein-last'):
        from bindra.manuscript import broad
        {'broad':broad.run,'prepare-broad':broad.prepare_corpus,'cache-protein-last':broad.cache_proteins}[args.action](args.out)
    elif args.action=="benchmark":
        from bindra.manuscript.benchmark_training import run_model
        run_model(args.dataset,args.model,out=args.out,device=args.device,ligand_pretraining=args.ligand_pretraining,
            protein_last_initial=args.protein_last_initial,protein_upstream_cache=args.protein_upstream_cache,architecture=args.architecture)
    elif args.action=="design":
        from bindra.platform import BindraSession
        from bindra.manuscript.artifacts import sha256
        manifest=json.loads(Path(args.bundle).read_text())
        ensemble=manifest.get('kind')=='bindra-platform-bundle-v2'
        if ensemble:
            from bindra.platform import BenchmarkEnsembleSession
            session=BenchmarkEnsembleSession(manifest['affinity'])
            if sha256(manifest['generator']['path'])!=manifest['generator']['sha256']:raise ValueError('bundle checksum mismatch')
        else:
            for component in ("affinity","generator"):
                if sha256(manifest[component]["path"])!=manifest[component]["sha256"]:raise ValueError("bundle checksum mismatch")
            session=BindraSession(manifest["affinity"]["path"])
        frame=session.generate(manifest["generator"]["path"],args.sequence,args.seed_smiles,args.endpoint,n=args.samples,
            delta=args.delta,random_seed=args.random_seed,out=args.out)
        for row in frame[frame.raw_valid&~frame.seed_copy&~frame.duplicate].sort_values("predicted_pKd" if ensemble else "predicted_pX",ascending=False).head(5).itertuples():
            export,_=session.explain(args.sequence,row.smiles,'Kd' if ensemble else args.endpoint)
            export.write(Path(args.out)/"ibam"/str(row.sample_id))
        print(f"{len(frame)} samples exported, {int(frame.raw_valid.sum())} raw valid")
    elif args.action=="status":
        path=Path(args.out)/"status.json"
        print(path.read_text() if path.exists() else json.dumps({"state":"not_started"}))
    elif args.action=="report":
        from bindra.manuscript.report import build_report
        print(build_report(args.out))
    else:
        from bindra.manuscript.pipeline import prepare,run
        if args.action=="prepare":prepare(args.out)
        else:run(args.out,args.stage)
    return 0
