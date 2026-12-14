"""Final controlled BINDRA overview, bound to the actual retained checkpoints."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import torch

from bindra.manuscript.artifacts import sha256,write_json
from bindra.manuscript.figures import inspect_exports,render_pdf,text_geometry

STUDY=ROOT/'runs/manuscript/20261023/final-model-studies'
OUT=ROOT/'docs/architecture'


def contract(study=STUDY):
    from bindra.manuscript.final_session import validate_manifest
    from bindra.manuscript.followup_models import FollowupModel,FollowupModelConfig
    from bindra.generation.ensemble_analog import EnsembleAnalogModel,EnsembleAnalogConfig
    study=Path(study);roles={};sources=[]
    for role in ('primary','attention'):
        path=study/role/'ensemble.json';manifest=validate_manifest(json.loads(path.read_text()));sources.append(path)
        counts=[];heads=[]
        for member in manifest['members']:
            payload=torch.load(member['path'],map_location='cpu',weights_only=False,mmap=True)
            config=FollowupModelConfig(**payload['identity']['model_config'])
            if config.arm!=manifest['arm']:raise ValueError('architecture/checkpoint mismatch')
            with torch.random.fork_rng(devices=[]):model=FollowupModel(config)
            model.load_state_dict(payload['model'],strict=True)
            counts.append(model.trainable_parameters)
            heads.append([config.pair_blocks*config.model_dim,*[m.out_features for m in model.score if isinstance(m,torch.nn.Linear)]])
        if len(set(counts))!=1 or any(head!=heads[0] for head in heads):raise ValueError('member shapes differ')
        roles[role]={'arm':manifest['arm'],'model_config':asdict(config),'regression':heads[0],
            'trainable_parameters_per_member_in_DTA_fit':counts[0],'ensemble_sha256':manifest['sha256'],
            'members':manifest['members'],'encoder_contract':manifest['encoder_contract']}
    if roles['primary']['arm']!='C-matched' or roles['attention']['arm']!='F':raise ValueError('unexpected retained roles')
    if roles['primary']['encoder_contract']!=roles['attention']['encoder_contract']:raise ValueError('encoders are not shared')
    source=study/'attention/generator/config.json';cfg=EnsembleAnalogConfig(**json.loads(source.read_text()));sources.append(source)
    with torch.random.fork_rng(devices=[]):generator=EnsembleAnalogModel(cfg)
    roles['generator']={'config':asdict(cfg),'trainable_parameters':sum(p.numel() for p in generator.parameters() if p.requires_grad)}
    return roles,sources


def render(out=OUT,study=STUDY):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);data,sources=contract(study)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none',
                        'svg.hashsalt':'BINDRA-final-architecture-v1','savefig.facecolor':'white'})
    fig=plt.figure(figsize=(7.1,5.5));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,710),ylim=(550,0));ax.axis('off')
    ink='#183344';line='#536977'
    def text(x,y,s,size=9,weight='normal',align='left',**kwargs):
        return ax.text(x,y,s,ha=align,va='center',fontsize=size,fontweight=weight,color=ink,linespacing=1.3,**kwargs)
    def box(x,y,w,h,color='#E8F1F8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=5',facecolor=color,edgecolor=line,lw=.8))
    def arrow(points,style='-',color=line):
        for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.9,ls=style)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=9,lw=.9,color=color,linestyle=style))
    text(355,25,'BINDRA: prediction, attention and analog design',14,'bold','center')
    text(355,47,'Binding INference Design Retrieval and Attention',9,align='center')
    text(15,71,'A  Shared frozen encoders',10,'bold')
    box(15,85,322,71);box(373,85,322,71)
    text(176,102,'Protein: pretrained ESM-C 600M',10,'bold','center')
    text(176,128,'Sequence → residue features (1,152D)\nOverlapping windows; cached encodings',9,align='center')
    text(534,102,'Ligand: five-epoch LiGhT-mini',10,'bold','center')
    text(534,128,'Bond/atom + FP/descriptor knowledge tokens\n96D tokens; three 96D global readouts',9,align='center')
    box(15,174,680,34,'#FFF2DB')
    text(355,191,'Member-specific adapters: residues 1,152 → 192; ligand tokens and readouts 96 → 192',9,align='center')
    arrow([(176,156),(176,173)]);arrow([(534,156),(534,173)])
    arrow([(355,208),(355,219),(176,219),(176,233)])
    arrow([(355,219),(534,219),(534,233)])
    box(15,234,322,155,'#F6F8FA');box(373,234,322,155,'#F6F8FA')
    text(176,252,'B  BINDRA · primary predictor',10,'bold','center')
    text(176,278,'Masked pooling + three ligand globals\nConcatenate five 192D readouts',9,align='center')
    primary=data['primary'];attention=data['attention']
    text(176,311,'Davis head: '+' → '.join(f'{n:,}' for n in primary['regression']),9,align='center')
    text(176,333,f"{primary['trainable_parameters_per_member_in_DTA_fit']:,} trainable parameters/member",9,align='center')
    box(30,350,292,26,'#E4F3EC');text(176,363,'Three seeds → equal mean pKd',9,'bold','center')
    text(534,252,'C  BINDRA-iBAM · attention companion',10,'bold','center')
    text(534,278,'Bidirectional cross-attention: 2 layers, 8 heads\nPooling + ligand-global/protein bypasses',9,align='center')
    text(534,311,'Davis head: '+' → '.join(f'{n:,}' for n in attention['regression']),9,align='center')
    text(534,333,f"{attention['trainable_parameters_per_member_in_DTA_fit']:,} trainable parameters/member",9,align='center')
    box(388,350,292,26,'#E4F3EC');text(534,363,'Three seeds → equal mean pKd',9,'bold','center')
    text(176,406,'Ligand-only bond maps: shared frozen encoder',8.5,align='center')
    text(534,406,'iBAMs: aligned residue ↔ physical-token attention',8.5,align='center')
    arrow([(373,280),(355,280),(355,420),(534,420),(534,450)],'--')
    text(349,337,'Frozen member features',8.5,align='center',rotation=90)
    text(15,435,'D  Independent target-conditioned analog generator',10,'bold')
    box(15,451,680,62,'#F4EAF2')
    text(355,467,'Target + actual seed graph/tokens + endpoint + member-specific fusion/iBAM context',9,align='center')
    text(355,491,'Graph diffusion: width 128, 3 layers, 4 heads · scaffold-preserving sampling\nSix conditioning controls × three seeds · separate parameters, optimizer and checkpoints',9,align='center')
    text(355,532,'Predictions are averaged; independent member latent coordinates remain separate.',8.5,align='center')
    geometry=text_geometry(fig)
    if geometry['overlapping_text']:raise ValueError('architecture text overlap: '+str(geometry['overlapping_text']))
    stem=out/'bindra_architecture'
    for extension in ('pdf','svg','png','tiff'):
        metadata={'CreationDate':None,'ModDate':None} if extension=='pdf' else {'Date':None} if extension=='svg' else None
        fig.savefig(stem.with_suffix('.'+extension),dpi=600,metadata=metadata)
    plt.close(fig);qa=inspect_exports(stem);render_pdf(stem.with_suffix('.pdf'))
    write_json(stem.with_suffix('.contract.json'),data)
    caption=('BINDRA uses pooled representations for its validation-selected primary predictor. BINDRA-iBAM uses bidirectional cross-attention without FiLM, retaining protein and ligand-global bypasses. '
             'Both use the original frozen ESM-C and five-epoch LiGhT encoders; downstream parameters were fitted independently for each seed. '
             'The independent generator reads detached, separate BINDRA-iBAM member features, target residues, seed graph/tokens and endpoint. It does not receive measured product features. '
             'Bond maps describe the shared ligand encoder before target conditioning. Attention agreement and docking do not establish binding mechanism or experimental activity.')
    write_json(stem.with_suffix('.sources.json'),{'caption':caption,'dpi':600,'visual_review_status':'pending',
        'export_qa':{**qa,**geometry},'sources':[{'path':str(p),'sha256':sha256(p)} for p in [Path(__file__),*sources,stem.with_suffix('.contract.json')]],
        'artifacts':{e:sha256(stem.with_suffix('.'+e)) for e in ('pdf','svg','png','tiff')},'pdf_sha256':sha256(stem.with_suffix('.pdf'))})
    write_json(stem.with_suffix('.qa.json'),{**qa,**geometry,'content':'final controlled ensembles and independent generator'})
    write_json(stem.with_suffix('.provenance.json'),{'model_contract':data,'figure_inches':[7.1,5.5],
        'minimum_font_points':8.5,'visual_review_status':'pending','sources_manifest':str(stem.with_suffix('.sources.json')),
        'sources':{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),*sources,stem.with_suffix('.contract.json')]},
        'artifacts':{stem.with_suffix('.'+e).name:sha256(stem.with_suffix('.'+e)) for e in ('pdf','svg','png','tiff')},
        'layout_check':geometry})
    if out.resolve()==OUT.resolve():
        target=ROOT/'output/pdf/bindra_architecture.pdf';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(stem.with_suffix('.pdf'),target)
    print(json.dumps({'output':str(stem),'minimum_body_font':qa['minimum_body_font_points'],
        'primary_parameters':primary['trainable_parameters_per_member_in_DTA_fit'],
        'attention_parameters':attention['trainable_parameters_per_member_in_DTA_fit'],
        'generator_parameters':data['generator']['trainable_parameters']}))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--study',type=Path,default=STUDY);args=parser.parse_args();render(args.out,args.study)
