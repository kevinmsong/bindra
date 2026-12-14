"""Predict pKd with the immutable three-model BINDRA ensemble."""
import argparse
from pathlib import Path
import json
import pandas as pd


def main(argv=None):
    parser=argparse.ArgumentParser(prog='bindra predict',description=__doc__)
    parser.add_argument('--ensemble',default='runs/manuscript/20261017/ensemble-case-studies/ensemble.json')
    parser.add_argument('--sequence');parser.add_argument('--smiles');parser.add_argument('--input',help='CSV with sequence and smiles columns')
    parser.add_argument('--endpoint',choices=['Kd'],default='Kd');parser.add_argument('--out');parser.add_argument('--device')
    parser.add_argument('--explain',help='Export mapped ensemble and member iBAMs for a single pair')
    args=parser.parse_args(argv)
    if args.input:
        if args.sequence or args.smiles:parser.error('use an input CSV or a single sequence/SMILES pair')
        frame=pd.read_csv(args.input)
        if not {'sequence','smiles'}.issubset(frame):parser.error('input requires sequence and smiles columns')
    elif args.sequence and args.smiles:frame=pd.DataFrame([{'sequence':args.sequence,'smiles':args.smiles}])
    else:parser.error('supply --sequence and --smiles, or --input')
    if frame.empty or any(frame[column].isna().any() or not frame[column].map(lambda value:isinstance(value,str) and bool(value.strip())).all()
                          for column in ('sequence','smiles')):
        parser.error('every input row requires a nonempty sequence and SMILES string')
    if args.explain and len(frame)!=1:parser.error('--explain requires exactly one pair')
    from bindra.platform import BenchmarkEnsembleSession
    session=BenchmarkEnsembleSession(args.ensemble,device=args.device)
    result=frame.copy()
    for _,indices in frame.groupby('sequence',sort=False).groups.items():
        block=frame.loc[indices]
        details=session.predict_many_details(block.sequence.iloc[0],block.smiles.tolist())
        result.loc[indices,'predicted_pKd']=details['mean']
        result.loc[indices,'member_sd']=details['member_sd']
        for member in range(3):result.loc[indices,f'member_{member+1}_pKd']=details['member_predictions'][member]
    result['ensemble_sha256']=session.checksum
    result['member_sd_status']='descriptive; not calibrated uncertainty'
    if args.out:
        target=Path(args.out);target.parent.mkdir(parents=True,exist_ok=True)
        if target.suffix=='.parquet':result.to_parquet(target,index=False)
        else:result.to_csv(target,index=False)
    else:print(result.to_json(orient='records',indent=2))
    if args.explain:
        pair=frame.iloc[0];export,details=session.explain(pair.sequence,pair.smiles)
        export.write(args.explain)
        for index,member in enumerate(details.members,1):member.export.write(Path(args.explain)/f'member_{index}')
    return 0


if __name__=='__main__':raise SystemExit(main())
