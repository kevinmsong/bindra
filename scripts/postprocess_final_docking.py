"""Expose all selected-instance failures and conditional docking QC denominators."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bindra.manuscript.artifacts import write_json,sha256


def main():
    import pandas as pd
    from bindra.manuscript.figures import style,save,plt
    root=ROOT/'runs/manuscript/20261023/final-model-studies';branch=root/'attention'
    source=branch/'docking/summary.json';data=json.loads(source.read_text());cache={};instances=[];poses=[]
    for index,item in enumerate(data['generated']):
        sample=Path(item['sample_source'])
        if str(sample) not in cache:cache[str(sample)]=pd.read_parquet(sample).set_index('sample_id')
        row=cache[str(sample)].loc[item['sample_id']]
        common={'instance':index,'case':item['case'],'arm':sample.parents[3].name,'training_seed':int(sample.parents[2].name.removeprefix('seed-')),
            'query':sample.parent.name,'sample_id':item['sample_id'],'smiles':row.smiles,'sample_source':str(sample)}
        instances.append({**common,'prepared':bool(item.get('searches')),'preparation_failure':item.get('failure')})
        for trial in item.get('searches',[]):poses.append({**common,**trial})
    table=root/'tables';table.mkdir(exist_ok=True)
    instance_path=table/'docking_compound_instances.csv';pose_path=table/'docking_pose_checks.csv'
    frame=pd.DataFrame(instances);checks=pd.DataFrame(poses);frame.to_csv(instance_path,index=False);checks.to_csv(pose_path,index=False)
    n=len(frame);prepared=int(frame.prepared.sum());failed=n-prepared;passed=int(checks.pose_valid.sum());rejected=len(checks)-passed
    assert n==90 and prepared==35 and len(checks)==105 and passed==91
    style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),layout='constrained')
    for ax,first,second,total,labels,title in ((axes[0],prepared,failed,n,('Prepared','Prep. failed'),'A  Selected compound instances'),
        (axes[1],passed,rejected,len(checks),('QC passed','QC failed'),'B  Poses from prepared compounds')):
        ax.bar(0,first,width=.8,color='#0072B2');ax.bar(0,second,bottom=first,width=.8,color='#E69F00')
        for value,bottom,label in ((first,0,labels[0]),(second,first,labels[1])):
            ax.text(0,bottom+value/2,f'{label}: {value} ({100*value/total:.1f}%)',ha='center',va='center',fontsize=9)
        ax.set(xticks=[0],xticklabels=[f'n = {total}'],xlim=(-.65,.65),ylim=(0,total*1.06),ylabel='Count',title=title)
    fig.suptitle('Generated-compound docking | 9F3V; one eligible held-out query',fontsize=10)
    stem=branch/'figures/docking_generated_QC'
    save(fig,stem,[source,instance_path,pose_path,Path(__file__)],
         'Ninety hash-selected compound instances across six conditioning arms and three training seeds; up to five per query/run. Fifty-five fail preparation, and 35 yield three-seed searches (105 poses); 91/105 pass overall PoseBusters checks. Pose checks are correlated within compounds and are conditional on successful preparation. Failed native receptors and the absence of an eligible FAK1 generator query limit coverage to the qualifying 9F3V-associated query. No score-based candidate selection, binding confirmation or potency-improvement claim.')
    acceptance=json.loads((root/'acceptance.json').read_text());path=str(stem.with_suffix('.pdf').relative_to(ROOT))
    if path not in acceptance['figure_review_required']:acceptance['figure_review_required'].append(path)
    write_json(root/'acceptance.json',acceptance)
    print(json.dumps({'selected_instances':n,'unique_chemical_identities':frame.smiles.nunique(),
        'prepared_instances':prepared,'prepared_unique_identities':frame[frame.prepared].smiles.nunique(),
        'poses':len(checks),'QC_passes':passed,'figure':str(stem)}))


if __name__=='__main__':main()
