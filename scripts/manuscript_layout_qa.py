"""Synthetic figure-layout checks. These outputs are never manuscript evidence."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from bindra.manuscript import figures,supporting_report
from bindra.manuscript.report import literature_figures
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.protocol import SEEDS

root=Path('runs/manuscript/20261012/preflight/report-layout-qa')
root.mkdir(parents=True,exist_ok=True)
original=figures.save
def synthetic_save(fig,stem,sources,caption):
    fig.text(.5,.5,'SYNTHETIC LAYOUT QA\nNOT EXPERIMENTAL RESULTS',ha='center',va='center',rotation=20,fontsize=20,color='grey',alpha=.3)
    return original(fig,stem,sources,'SYNTHETIC LAYOUT QA ONLY. '+caption)
figures.save=synthetic_save;supporting_report.save=synthetic_save
registry=json.loads(Path('runs/manuscript/20261012/literature_registry.json').read_text())
literature=[]
for model in registry['models']:
    for dataset in ('davis','kiba'):
        m=model.get(dataset,{})
        literature.append({'dataset':dataset,'model':model['name'],'MSE':m.get('mse'),'CI':m.get('ci'),'comparison_group':model.get('comparison_group')})
own=[{'dataset':dataset,'model':model,'MSE':.4,'CI':.75,'MSE_seed_SD':.03,'CI_seed_SD':.02}
    for dataset in ('davis','kiba') for model in ('bindra','bindra_global')]
pd.DataFrame(literature).to_csv(root/'reported_literature.csv',index=False)
pd.DataFrame(own).to_csv(root/'bindra_benchmark_summary.csv',index=False)
literature_figures(root,literature,own)
for arm in supporting_report.ARMS:
    for seed in SEEDS:
        queries=[]
        for i in range(3):
            queries.append({'query':str(i),'n_samples':100,'raw_validity':.6,'uniqueness':.7,'novelty_vs_generator_training':.8,
                'scaffold_retention_over_all_samples':.6,'internal_diversity':.3,'measured_analog_recovered':0,'measured_analogs_available':2})
        write_json(root/'generator'/arm/f'seed-{seed}'/'evaluation.json',{'queries':queries})
supporting_report.generator_report(root)
cases=[]
for i in range(10):
    case={'pdb_id':f'FIX{i}','component':'FIX','target':f'target-{i}','resolution':1.5};cases.append(case)
    entry={'residue_ap':.3,'residue_uniform_ap':.1,'pair_l2p_ap':.2,'pair_p2l_ap':.15,'pair_uniform_ap':.02,
        'top10_enrichment':2.,'ligand_atom_contact_ap':.7,'resolved_residues':200,'contact_residues':20,
        'permuted_residue_ap':[.1,.15],'permuted_pair_ap':[.02,.04]}
    write_json(root/'structures'/case['pdb_id']/'validation.json',{'4.0':entry,'sensitivity':{'gradient_residue_ap_4A':.2}})
write_json(root/'structures'/'panel.json',{'complexes':cases})
supporting_report.structural_report(root)
write_json(root/'EXCLUDED.json',{'reason':'Synthetic layout fixtures; no trained BINDRA or generator results. Never use as manuscript evidence.'})
from PIL import Image,ImageOps,ImageDraw
paths=sorted((root/'figures').glob('*.preview.png'))
sheet=Image.new('RGB',(1200,440*((len(paths)+1)//2)),'white')
draw=ImageDraw.Draw(sheet)
for i,path in enumerate(paths):
    with Image.open(path) as img:
        thumbnail=ImageOps.contain(img.convert('RGB'),(590,405))
        x=(i%2)*600;y=(i//2)*440
        sheet.paste(thumbnail,(x,y+25));draw.text((x+5,y+5),path.stem[:85],fill='black')
sheet.save(root/'contact-sheet.png')
print(root/'contact-sheet.png')
