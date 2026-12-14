"""Train ESM-C block 36 over immutable per-window block-35 activations."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import copy,json
import numpy as np
import torch
from torch import nn
from bindra.encoders.protein_esmc import ESMCProteinEncoder,plan_windows,ESMC_600M_REVISION,ESMC_600M_WEIGHTS_SHA256
from bindra.features.types import sequence_digest
from bindra.manuscript.artifacts import write_json,sha256,timestamp,replace_with_retry

def atomic_torch_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary);replace_with_retry(temporary,path)

def prepare_upstream_cache(sequences,directory,device):
    """Cache before block 36, retaining BOS/EOS and independent overlapping windows."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    contract={'schema':'esmc-block35-window-input-v1','revision':ESMC_600M_REVISION,
        'source_weights_sha256':ESMC_600M_WEIGHTS_SHA256,'window_residues':2046,'overlap':256,
        'special_tokens':'retained for self-attention; stripped after trainable final block',
        'merge':'average overlapping residue outputs after block 36 and frozen final LayerNorm'}
    index_path=directory/'index.json';index=json.loads(index_path.read_text()) if index_path.exists() else {'contract':contract,'sequences':{}}
    if index['contract']!=contract:raise ValueError('upstream cache contract mismatch')
    unique=sorted(set(sequences),key=sequence_digest);missing=[s for s in unique if sequence_digest(s) not in index['sequences']]
    from bindra.manuscript.live import TrainingProgress
    progress=TrainingProgress(directory/'progress.json',stage='protein_upstream_cache',unit='sequences',total=len(unique))
    progress.update(force=True,phase='loading pretrained ESM-C',completed=len(unique)-len(missing))
    source=directory/'last_block_initial.pt'
    if not missing and source.exists():return source
    encoder=ESMCProteinEncoder(device=device);model=encoder.model;model.eval()
    if len(model.transformer.blocks)!=36:raise ValueError('expected 36 ESM-C blocks')
    if not source.exists():
        atomic_torch_save({'kind':'esmc-last-block-initial-v1','block':{k:v.detach().cpu() for k,v in model.transformer.blocks[-1].state_dict().items()},
            'norm':{k:v.detach().cpu() for k,v in model.transformer.norm.state_dict().items()},
            'hidden_size':1152,'heads':18,'contract':contract,'final_norm_trainable':False},source)
    captured=[]
    def capture(module,args):captured.append(args[0].detach().cpu().clone())
    hook=model.transformer.blocks[-1].register_forward_pre_hook(capture)
    try:
        for number,sequence in enumerate(missing,1):
            windows=[]
            for start,end in plan_windows(len(sequence),2046,256).windows:
                ids=encoder.tokenizer.encode(sequence[start:end]);special=encoder.tokenizer.get_special_tokens_mask(ids,already_has_special_tokens=True)
                keep=torch.tensor([not x for x in special],dtype=torch.bool)
                if int(keep.sum())!=end-start:raise ValueError('unambiguous residue token mapping required')
                captured.clear()
                with torch.no_grad():output=model(torch.tensor([ids],device=device))
                if len(captured)!=1:raise ValueError('block-35 input hook did not capture exactly one window')
                windows.append({'start':start,'end':end,'hidden':captured[0][0], 'keep':keep,
                    'reference':output.last_hidden_state[0].detach().cpu()})
            key=sequence_digest(sequence);destination=directory/f'{key}.pt'
            atomic_torch_save({'schema':contract['schema'],'sequence':sequence,'windows':windows},destination)
            index['sequences'][key]={'length':len(sequence),'windows':len(windows),'sha256':sha256(destination)}
            write_json(index_path,index)
            progress.update(completed=len(unique)-len(missing)+number,phase='caching frozen block-35 window inputs')
            print(f'ESM-C frozen upstream cache: {number}/{len(missing)} new sequences; {len(index["sequences"])} cached',flush=True)
    finally:hook.remove()
    write_json(directory/'complete.json',{'finished_at':timestamp(),'sequences':len(index['sequences']),'initial_sha256':sha256(source)})
    progress.update(force=True,completed=len(unique),phase='complete')
    return source

@dataclass
class LastWindowBatch:
    hidden:torch.Tensor
    token_mask:torch.Tensor
    selected_tokens:torch.Tensor
    residue_destination:torch.Tensor
    overlap_counts:torch.Tensor
    residue_mask:torch.Tensor
    pair_inverse:torch.Tensor
    def to(self,device):
        return LastWindowBatch(**{k:v.to(device,non_blocking=True) for k,v in self.__dict__.items()})

class UpstreamWindowCache:
    def __init__(self,directory):
        self.directory=Path(directory);self.index=json.loads((self.directory/'index.json').read_text());self.records={}
        if self.index.get('contract',{}).get('schema')!='esmc-block35-window-input-v1':raise ValueError('final output caches cannot initialize a trainable last block')
    def get(self,sequence):
        key=sequence_digest(sequence)
        if key not in self.index['sequences']:raise ValueError('missing upstream protein cache entry')
        if key not in self.records:
            path=self.directory/f'{key}.pt'
            if sha256(path)!=self.index['sequences'][key]['sha256']:raise ValueError('upstream cache checksum mismatch')
            record=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            if record['sequence']!=sequence:raise ValueError('upstream sequence mismatch')
            self.records[key]=record
        return self.records[key]
    def collate(self,sequences):
        unique,inverse=np.unique(sequences,return_inverse=True);records=[self.get(s) for s in unique]
        windows=[(i,w) for i,r in enumerate(records) for w in r['windows']]
        tokens=max(len(w['hidden']) for _,w in windows);width=max(map(len,unique));dim=windows[0][1]['hidden'].shape[-1]
        hidden=torch.zeros(len(windows),tokens,dim,dtype=windows[0][1]['hidden'].dtype)
        token_mask=torch.zeros(len(windows),tokens,dtype=torch.bool);counts=torch.zeros(len(unique),width,1)
        residue_mask=torch.zeros(len(unique),width,dtype=torch.bool);selected=[];destination=[]
        for n,(i,w) in enumerate(windows):
            size=len(w['hidden']);hidden[n,:size]=w['hidden'];token_mask[n,:size]=True
            indices=torch.where(w['keep'])[0];selected.extend((n*tokens+indices).tolist())
            destination.extend((i*width+torch.arange(w['start'],w['end'])).tolist())
            counts[i,w['start']:w['end']]+=1;residue_mask[i,:len(unique[i])]=True
        if bool((counts[residue_mask]<=0).any()):raise ValueError('missing residues in upstream windows')
        return LastWindowBatch(hidden,token_mask,torch.tensor(selected),torch.tensor(destination),counts,
            residue_mask,torch.tensor(inverse,dtype=torch.long))

class ESMCLastBlock(nn.Module):
    def __init__(self,initial_checkpoint=None,*,block=None,norm=None,activation_checkpointing=True,window_token_budget=8192):
        super().__init__();self.activation_checkpointing=activation_checkpointing;self.window_token_budget=window_token_budget
        if block is None:
            from esm.models.esmc.layers import EsmcUnifiedTransformerBlock
            payload=torch.load(initial_checkpoint,map_location='cpu',weights_only=False)
            if payload['kind']!='esmc-last-block-initial-v1':raise ValueError('invalid ESM-C last block initialization')
            block=EsmcUnifiedTransformerBlock(payload['hidden_size'],payload['heads'],expansion_ratio=8/3,use_te=False)
            norm=nn.LayerNorm(payload['hidden_size'],bias=False)
            block.load_state_dict(payload['block'],strict=True);norm.load_state_dict(payload['norm'],strict=True)
        self.block=block.float();self.norm=norm.float();self.norm.requires_grad_(False)
        self.block.requires_grad_(True)
    def forward(self,batch):
        def run(hidden,mask):return self.block(hidden,mask,output_attentions=False)[0]
        rows=max(1,self.window_token_budget//batch.hidden.shape[1]);pieces=[]
        for start in range(0,len(batch.hidden),rows):
            hidden=batch.hidden[start:start+rows];mask=batch.token_mask[start:start+rows,None,None,:]
            if self.training and self.activation_checkpointing:
                from torch.utils.checkpoint import checkpoint
                piece=checkpoint(run,hidden,mask,use_reentrant=False)
            else:piece=run(hidden,mask)
            pieces.append(piece)
        states=torch.cat(pieces,dim=0)
        states=self.norm(states).float();flat=states.reshape(-1,states.shape[-1])
        values=flat.index_select(0,batch.selected_tokens)
        count,width=batch.residue_mask.shape
        merged=values.new_zeros(count*width,values.shape[-1]).index_add(0,batch.residue_destination,values)
        merged=merged.view(count,width,-1)/batch.overlap_counts.clamp_min(1)
        return merged.index_select(0,batch.pair_inverse),batch.residue_mask.index_select(0,batch.pair_inverse)
