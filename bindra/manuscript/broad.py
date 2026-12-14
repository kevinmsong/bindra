"""Separate broad-ligand-pretraining + ESM-C-last-block benchmark track."""
from __future__ import annotations
import gzip,json,os
from pathlib import Path
import pandas as pd
from bindra.manuscript.artifacts import write_json,sha256,timestamp
from bindra.manuscript.protocol import load_benchmark,benchmark_datasets,study_amendments

DEFAULT_ROOT='runs/manuscript/20261012/broad-esmc-last'

def prepare_corpus(root=DEFAULT_ROOT):
    from bindra.data.bindingdb.standardize import standardize_smiles
    from rdkit import Chem
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    parent=root.parent;source=parent/'pretrain-cold_drug-companion-pretrain/molecules.txt.gz'
    meta=json.loads(source.with_name('molecules.json').read_text())
    if meta.get('scope_version')!='identity-safe-v2':raise ValueError('require audited training-only BindingDB corpus')
    with gzip.open(source,'rt',encoding='utf-8') as handle:safe=set(line.strip() for line in handle if line.strip())
    identity=set();normalized=set();scaffolds=set();exact=set();benchmark_rows=[]
    for dataset in benchmark_datasets(root):
        benchmark=load_benchmark(dataset)
        for smiles in sorted(set(benchmark.frame.smiles)):
            ligand=standardize_smiles(smiles);exact.add(smiles)
            candidates=[ligand]
            if not ligand.ok:
                mol=Chem.MolFromSmiles(smiles)
                if mol is not None:candidates.extend(standardize_smiles(Chem.MolToSmiles(f)) for f in Chem.GetMolFrags(mol,asMols=True))
            for item in candidates:
                if item.ok:
                    identity.add(item.identity_key);normalized.add(item.leakage_key);scaffolds.add(item.scaffold_key);exact.add(item.standardized_smiles)
            benchmark_rows.append({'dataset':dataset,'smiles':smiles,'status':ligand.status,'identity_key':ligand.identity_key,
                'leakage_key':ligand.leakage_key,'scaffold_key':ligand.scaffold_key,'fragment_fallback':not ligand.ok})
        print(f'Broad corpus exclusions standardized: {dataset}',flush=True)
    table=pd.concat([pd.read_parquet(p,columns=['standardized_smiles','identity_key','leakage_key','scaffold_key','status'])
        for p in sorted(Path('data/processed/202610/ligands').glob('*.parquet'))],ignore_index=True)
    eligible=table[(table.status=='OK')&table.standardized_smiles.isin(safe)].copy()
    blocked=eligible.identity_key.isin(identity)|eligible.leakage_key.isin(normalized)|eligible.scaffold_key.isin(scaffolds)|eligible.standardized_smiles.isin(exact)
    forbidden_smiles=set(eligible.loc[blocked,'standardized_smiles'])
    molecules=sorted(safe-forbidden_smiles-exact)
    kept=eligible[eligible.standardized_smiles.isin(molecules)]
    overlaps={'exact_smiles':len(set(molecules)&exact),'chemical_identity':int(kept.identity_key.isin(identity).sum()),
        'normalized_identity':int(kept.leakage_key.isin(normalized).sum()),'benchmark_scaffold':int(kept.scaffold_key.isin(scaffolds).sum())}
    if any(overlaps.values()):raise ValueError(f'broad pretraining benchmark exposure: {overlaps}')
    destination=root/'broad_molecules.txt.gz'
    with gzip.open(destination,'wt',encoding='utf-8') as handle:handle.write('\n'.join(molecules))
    pd.DataFrame(benchmark_rows).to_csv(root/'benchmark_chemistry_exclusions.csv',index=False)
    audit={'schema':'bindingdb-train-only-benchmark-excluded-v1','timestamp':timestamp(),'scope_version':'identity-safe-v2',
        'source_path':str(source),'source_sha256':sha256(source),'source_split_id':meta['split_id'],'input_eligible_molecules':len(safe),
        'eligible_molecules':len(molecules),'excluded_benchmark_chemistry_or_series':len(safe)-len(molecules),
        'molecules_file':str(destination.resolve()),'molecules_sha256':sha256(destination),'benchmark_overlap_counts':overlaps,
        'benchmark_exclusion_policy':'all active benchmark molecules, normalized parents and Murcko series; before sampling or training',
        'benchmark_standardization_failures':[r for r in benchmark_rows if r['status']!='OK'],
        'labels_used':False,'affinity_selection_test_labels_used':False,'external_protein_pretraining_exposure':'historical ESM-C sequence exposure unknown'}
    write_json(root/'broad_corpus.json',audit)
    return audit

def cache_proteins(root=DEFAULT_ROOT):
    import torch
    from bindra.runtime.device import select_device,DeviceRequirement
    from bindra.encoders.protein_last import prepare_upstream_cache
    device=select_device(DeviceRequirement(min_memory_gib=12));torch.cuda.set_device(device);torch.set_num_threads(4)
    sequences=[]
    for dataset in benchmark_datasets(root):sequences.extend(load_benchmark(dataset).frame.sequence.unique())
    return prepare_upstream_cache(sequences,Path(root)/'protein_upstream',device)

def run(root=DEFAULT_ROOT):
    from bindra.manuscript.pipeline import _command,source_snapshot,archive_source
    from scripts.training_progress import ensure_monitor
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    lock=root/'worker.lock'
    try:descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('broad-track worker lock exists; inspect PID before resuming')
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    path=root/'status.json';state=json.loads(path.read_text()) if path.exists() else {'steps':{},'primary_outcome':'DTA prediction performance'}
    if state.get('state')=='paused':
        state.setdefault('resume_events',[]).append({'resumed_at':timestamp(),'previously_paused_at':state.get('paused_at'),
            'phase':state.get('resume_phase'),'authorization':'explicit user request to continue'})
    state.update(state='running',pid=os.getpid(),started_at=timestamp(),track='broad ligand pretraining + ESM-C final-block adaptation')
    state.pop('error',None);state.pop('finished_at',None);state.pop('pause_reason',None)
    initial=root/'protein_upstream/last_block_initial.pt'
    selection=root/'pretrain-cold_drug-broad-ligand';pretrained=selection/'refit-all-eligible/last.pt'
    def pretrain():
        for gate in ('esmc_last_gpu_validation.json','production_memory_profile.json'):
            if not json.loads((root/gate).read_text()).get('passed'):raise RuntimeError(f'broad track validation gate failed: {gate}')
        policy_path=root/'pretraining_schedule.json'
        policy=json.loads(policy_path.read_text()) if policy_path.exists() else {'max_epochs':20}
        epochs=int(policy['max_epochs'])
        if not 1<=epochs<=20:raise ValueError('broad ligand pretraining must be capped at 20 epochs')
        args=['pretrain','--regime','cold_drug','--out',str(root),'--tag','broad-ligand','--epochs',str(epochs),'--patience','5',
            '--batch-size','128','--featurize-workers','4','--molecule-corpus',str(root/'broad_corpus.json'),'--refit-all','--verbose']
        if policy.get('schedule_epochs'):args+=['--schedule-epochs',str(policy['schedule_epochs'])]
        if policy.get('refit_cap') is not None:args+=['--refit-max-epochs',str(policy['refit_cap'])]
        if policy.get('refit_schedule_epochs'):args+=['--refit-schedule-epochs',str(policy['refit_schedule_epochs'])]
        if (selection/'last.pt').exists():args+=['--resume',str(selection/'last.pt')]
        _command(root,'broad_ligand_pretraining',args)
        if not pretrained.exists():raise RuntimeError('full broad ligand refit missing')
    def benchmark(dataset):
        _command(root,f'{dataset}_bindra',['manuscript','benchmark','--dataset',dataset,'--model','bindra','--out',str(root),
            '--ligand-pretraining',str(pretrained),'--protein-last-initial',str(initial),'--protein-upstream-cache',str(root/'protein_upstream')])
    steps={'broad_corpus':lambda:prepare_corpus(root),'protein_upstream_cache':lambda:cache_proteins(root),
        'broad_ligand_pretraining':pretrain}
    for dataset in benchmark_datasets(root):
        steps[f'{dataset}_bindra']=lambda dataset=dataset:benchmark(dataset)
    if study_amendments(root).get('optimization',{}).get('enabled'):
        steps['davis_optimization']=lambda:_command(root,'davis_optimization',['manuscript','optimize-davis','--out',str(root)])
        steps['davis_report']=lambda:_command(root,'davis_report',['manuscript','report','--out',str(root)])
    try:
        ensure_monitor(root)
        state['dashboard_state']='running'
        for name,operation in steps.items():
            if state['steps'].get(name,{}).get('state')=='complete':continue
            state.update(active_step=name);state['steps'][name]={'state':'running','started_at':timestamp(),
                'source_sha256':source_snapshot(),'source_archive':archive_source(root)};write_json(path,state)
            operation();state['steps'][name].update(state='complete',finished_at=timestamp());write_json(path,state)
        state.update(state='complete',active_step=None,finished_at=timestamp())
    except BaseException as exc:
        state.update(state='failed',error=f'{type(exc).__name__}: {exc}',finished_at=timestamp())
        if state.get('active_step'):state['steps'][state['active_step']].update(state='failed',error=state['error'])
        raise
    finally:write_json(path,state);lock.unlink(missing_ok=True)
    return state
