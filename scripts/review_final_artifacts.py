"""CPU-only integrity checks and exact-PDF review sheets for final study exports."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bindra.manuscript.artifacts import sha256,timestamp,write_json

STUDY=ROOT/'runs/manuscript/20261023/final-model-studies'
OUT=ROOT/'output/qa/final-20261024'


def integrity(root=STUDY, *, record=True):
    import pandas as pd
    import torch
    from bindra.manuscript.generator_schedule import required_runs
    root=Path(root);gen=root/'attention/generator';ensemble=json.loads((root/'attention/ensemble.json').read_text())['sha256']
    expected=set(pd.read_parquet(gen/'queries.parquet').pair_id);errors=[];run_records=[];draws=0
    cohort_hash=sha256(gen/'cohort/analog_pairs.parquet')
    for arm,seed in required_runs(gen):
        folder=gen/arm/f'seed-{seed}';trained=json.loads((folder/'training_complete.json').read_text())
        digest=sha256(folder/'best.pt')
        if digest!=trained['checkpoint_sha256']:errors.append(f'{arm}/{seed}: checkpoint changed')
        payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=False,mmap=True)
        if payload['identity']['affinity_sha256']!=ensemble or payload['identity']['pair_sha256']!=cohort_hash:
            errors.append(f'{arm}/{seed}: model/cohort mismatch')
        if not payload.get('optimizer',{}).get('state') or payload.get('rng') is None:errors.append(f'{arm}/{seed}: missing resume state')
        markers=list((folder/'evaluation').glob('*/complete.json'))
        if {p.parent.name for p in markers}!=expected:errors.append(f'{arm}/{seed}: mismatched query set')
        for marker in markers:
            value=json.loads(marker.read_text());directory=marker.parent
            if value['generator_sha256']!=digest or value['affinity_ensemble_sha256']!=ensemble:
                errors.append(str(directory)+': identity mismatch')
            for name,expected_hash in value['artifacts'].items():
                if sha256(directory/name)!=expected_hash:errors.append(str(directory/name)+': checksum mismatch')
            frame=pd.read_parquet(directory/'samples.parquet')
            if len(frame)!=100 or frame.sample_id.duplicated().any():errors.append(str(directory)+': draw count/order mismatch')
            if not (frame.raw_valid==frame.repaired_valid).all():errors.append(str(directory)+': unexpected repairs')
            draws+=len(frame)
        run_records.append({'arm':arm,'seed':seed,'checkpoint_sha256':digest,'queries':len(markers),'epochs':trained['epochs']})
    if draws!=90000:errors.append(f'wrong total draws: {draws}')
    result={'at':timestamp(),'passed':not errors,'errors':errors,'draws':draws,'query_runs':sum(r['queries'] for r in run_records),
        'trained_runs':len(run_records),'runs':run_records,'conditioning_ensemble_sha256':ensemble}
    if record:write_json(root/'qa/generator-integrity.json',result)
    if errors:raise ValueError(errors)
    return result


def sheets(root=STUDY,out=OUT):
    import pymupdf
    from PIL import Image,ImageDraw
    root=Path(root);out=Path(out);renders=out/'pdf-renders';renders.mkdir(parents=True,exist_ok=True)
    paths=[Path(p) for p in json.loads((root/'acceptance.json').read_text())['figure_review_required']]
    manifest=[]
    for start in range(0,len(paths),6):
        selection=paths[start:start+6];canvas=Image.new('RGB',(1600,1590),'#e5e5e5');draw=ImageDraw.Draw(canvas);records=[]
        for index,path in enumerate(selection):
            with pymupdf.open(path) as document:
                if len(document)!=1:raise ValueError('expected single-page figure')
                pix=document[0].get_pixmap(dpi=150,alpha=False);source=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            name='--'.join(path.relative_to(root.relative_to(ROOT)).with_suffix('').parts) if not path.is_absolute() else path.stem
            render=renders/(name+'.png');source.save(render);source.thumbnail((790,490))
            column,row=index%2,index//2;canvas.paste(source,(column*800+(800-source.width)//2,row*530+30))
            draw.text((column*800+8,row*530+7),name,fill='black')
            records.append({'pdf':str(path.resolve()),'sha256':sha256(path),'render':str(render)})
        destination=out/f'sheet-{start//6+1:02}.png';canvas.save(destination)
        manifest.append({'sheet':str(destination),'sha256':sha256(destination),'figures':records})
    write_json(out/'sheets.json',manifest)
    return {'figures':len(paths),'sheets':len(manifest),'path':str(out/'sheets.json')}


if __name__=='__main__':
    print(json.dumps({'integrity':{k:v for k,v in integrity().items() if k!='runs'},'review_sheets':sheets()}))
