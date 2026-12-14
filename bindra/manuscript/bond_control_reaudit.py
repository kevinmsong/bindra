"""Re-audit topology controls from saved native bond maps, without ESM inference."""
from pathlib import Path
import json
import numpy as np
import torch
from bindra.manuscript.artifacts import write_json,sha256,timestamp


def reaudit(root,device='cpu',session=None):
    from bindra.ensemble import BenchmarkEnsembleSession
    from bindra.ibam.bond_map import distance_control
    root=Path(root)
    session=session or BenchmarkEnsembleSession(root/'ensemble.json',device=device,cache_root=root/'cache')
    folders=sorted((root/'structures').glob('*/validation.json'))
    results={str(path.parent):[] for path in folders}
    torch.set_num_threads(4)
    for member in range(3):
        model=session._model(member)
        for path in folders:
            folder=path.parent;mapping=json.loads((folder/'mapping.json').read_text())
            batch=session._graphs([mapping['smiles']]);graph=batch.graphs
            physical=graph.vavn<=0
            live=physical[graph.edge_index[0]] & physical[graph.edge_index[1]]
            kept=physical.nonzero(as_tuple=True)[0]
            local=torch.full((len(physical),),-1,device=graph.edge_index.device,dtype=torch.long)
            local[kept]=torch.arange(len(kept),device=local.device)
            source,destination=(local[x[live]].cpu().numpy() for x in graph.edge_index)
            # Dense exports accumulate parallel edges; reject a noninvertible reconstruction.
            if len(set(zip(source,destination)))!=len(source):
                raise ValueError('parallel physical edges cannot be reconstructed from dense exports')
            saved=folder/f'member_{member+1}_bond_map.npz'
            maps=np.load(saved)['by_layer_head']
            attention=tuple(torch.from_numpy(layer[:,destination,source].T.copy()) for layer in maps)
            module=session.ligand_arm().module if hasattr(session,'ligand_arm') else model.backbone.ligand_encoder.module
            with torch.inference_mode(),session._autocast():
                bias=module.model.dist_attn_layer(module.model._featurize_path(graph,graph.path))[live].float().cpu()
            results[str(folder)].append({'member':member+1,'source_sha256':sha256(saved),
                'distance_bias_squared_linear_correlation':distance_control(attention,bias),
                'by_layer':[distance_control((layer,),bias) for layer in attention],
                'physical_edges':len(source),'heads':int(maps.shape[1]),'checkpoint_sha256':session.members[member]['sha256']})
        print(f'bond topology re-audit: member {member+1}/3; {len(folders)} complexes',flush=True)
    summary=[]
    for name,members in results.items():
        folder=Path(name)
        record={'members':members,'at':timestamp(),'device':device,
            'correction':'edge mask applied before flattening edge/head coordinates; supersedes distance correlation fields in initial validation.json',
            'attention_source':'unchanged saved physical per-layer/head attention; knowledge mass retained in original exports',
            'interpretation':'squared linear correlation with a learned distance-bias logit; not a variance decomposition or a test of chemical mechanism'}
        write_json(folder/'bond_control_reaudit.json',record)
        summary.append({'folder':folder.name,**record})
    write_json(root/'structures/bond_control_reaudit.json',{'complete':True,'n_complexes':len(summary),'results':summary})
    return summary


if __name__=='__main__':reaudit('runs/manuscript/20261017/ensemble-case-studies','cuda:0')
