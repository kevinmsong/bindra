"""Profile-gated batched frozen encoding; unchanged graph and token contracts."""
from dataclasses import replace
from pathlib import Path
import time

import pandas as pd
import torch

from .artifacts import write_json,timestamp
from .followup_features import prepare,digest,SCHEMA


def prepare_inputs(session,frame):
    from bindra.encoders.ligand_featurizers import LigandBatchBuilder
    from bindra.encoders.ligand_kpgt import KPGTConfig,_token_types,_token_to_bond
    from bindra.encoders.protein_last import atomic_torch_save
    root=session.feature_root
    # Preserve the original encoder's protein/windowing path verbatim. CCO is
    # one fixed placeholder, never a product or a learned normalization source.
    prepare(frame.assign(smiles='CCO'),root,ligand_checkpoint=session.manifest['ligand_checkpoint'],device=session.device)
    texts=sorted(set(frame.smiles));missing=[s for s in texts if not (root/'ligand'/(digest(s)+'.pt')).exists()]
    if not missing:
        session._refresh_store();return
    builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
    if Path('data/cache/knowledge/compact-keys.npy').exists():builder=replace(builder,knowledge_cache='data/cache/knowledge')
    arm=session.ligand_arm()
    def sync():
        if session.device.type=='cuda':torch.cuda.synchronize(session.device)
    def encode(parts):
        batch=builder.collate(parts).to(session.device)
        with torch.inference_mode(),session._autocast():return arm.encode_for_fusion(batch)
    def extract(output,row,parts):
        keep=output.token_mask[row];graph=parts.graph;kinds=_token_types(graph)
        if len(kinds)!=int(keep.sum()):raise ValueError('batched ligand mapping/count mismatch')
        return {'schema':SCHEMA,'encoder_identity':session.manifest['encoder_contract']['ligand_checkpoint_sha256'],
            'tokens':output.tokens[row,keep].detach().cpu().to(torch.bfloat16),
            'physical_mask':output.physical[row,keep].detach().cpu(),
            'graph_states':output.graph_states[row].detach().cpu().to(torch.bfloat16),
            'token_types':kinds,'token_to_atom':graph.triplet_to_atoms,'token_to_bond':_token_to_bond(graph),'num_atoms':graph.num_atoms}
    # Compare batched and single-graph encodings before writing any new entry.
    probe=[builder.featurize(s) for s in missing[:8]]
    encode(probe[:1]);sync();start=time.perf_counter()
    scalar=[extract(encode([p]),0,p) for p in probe];sync();scalar_seconds=time.perf_counter()-start
    start=time.perf_counter()
    try:
        output=encode(probe);batched=[extract(output,i,p) for i,p in enumerate(probe)];sync()
        batch_seconds=time.perf_counter()-start
        checks={k:all(torch.allclose(a[k].float(),b[k].float(),atol=.002,rtol=.02) for a,b in zip(scalar,batched))
                for k in ('tokens','graph_states')}
        size=8 if len(probe)>1 and all(checks.values()) and batch_seconds<scalar_seconds else 1
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache();checks={'memory':False};size=1;batch_seconds=None
    profile={'at':timestamp(),'encoder_sha256':session.manifest['encoder_contract']['ligand_checkpoint_sha256'],
        'selected_batch_size':size,'checks':checks,'atol':.002,'rtol':.02,
        'scalar_seconds':scalar_seconds,'batched_seconds':batch_seconds,
        'descriptor_cache':builder.knowledge_cache,'scope':'first eight missing molecules; numeric/throughput check only'}
    write_json(root/'ligand_batch_profile.json',profile)
    start=time.perf_counter();offset=0
    while offset<len(missing):
        names=missing[offset:offset+size];parts=[builder.featurize(s) for s in names]
        try:output=encode(parts)
        except torch.cuda.OutOfMemoryError:
            if size==1:raise
            size=max(1,size//2);torch.cuda.empty_cache()
            write_json(root/'ligand_batch_fallback.json',{'selected_batch_size':size,'reason':'CUDA memory limit','at':timestamp()})
            continue
        for row,(name,part) in enumerate(zip(names,parts)):
            record=extract(output,row,part);record['input_sha256']=digest(name)
            atomic_torch_save(record,root/'ligand'/(digest(name)+'.pt'))
        offset+=len(names)
        if offset%80<len(names) or offset==len(missing):
            write_json(root/'progress.json',{'phase':'ligand','completed':offset,'total':len(missing),'batch_size':size,
                'molecules_per_second':offset/max(time.perf_counter()-start,1e-9),'at':timestamp()})
    session._refresh_store()
    for text in texts:session._store.ligand(text)
    write_json(root/'complete.json',{'proteins':frame.sequence.nunique(),'ligands':len(texts),'at':timestamp(),
        'encoder_contract':session.manifest['encoder_contract'],'batch_profile':str(root/'ligand_batch_profile.json')})
