"""Frozen upstream features for controlled follow-up fits, never adapted states."""
from pathlib import Path
from collections import OrderedDict
import hashlib
import json
import torch
from bindra.manuscript.artifacts import sha256,write_json,timestamp
from bindra.encoders.protein_last import atomic_torch_save

SCHEMA='bindra-followup-frozen-encoders-v1'
PRETRAIN=Path('runs/manuscript/20261012/broad-esmc-last/pretrain-cold_drug-broad-ligand/refit-all-eligible/last.pt')


def digest(value):return hashlib.sha256(str(value).encode()).hexdigest()


def lock(path,value):
    path=Path(path);value=json.loads(json.dumps(value))
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError(f'immutable feature contract changed: {path}')
    if not path.exists():write_json(path,value)
    return value


class FrozenFeatureStore:
    def __init__(self,directory,*,protein_limit=64,ligand_limit=2048):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/'manifest.json').read_text())
        if self.manifest['schema']!=SCHEMA:raise ValueError('unsupported frozen feature schema')
        self.proteins=OrderedDict();self.ligands=OrderedDict()
        self.limits={'protein':protein_limit,'ligand':ligand_limit}

    def _load(self,kind,value):
        pool=self.proteins if kind=='protein' else self.ligands
        if value not in pool:
            path=self.directory/kind/(digest(value)+'.pt')
            data=torch.load(path,map_location='cpu',weights_only=False)
            if data['schema']!=SCHEMA or data['input_sha256']!=digest(value):raise ValueError('cached input/schema mismatch')
            expected=self.manifest['protein_contract'] if kind=='protein' else self.manifest['ligand_checkpoint_sha256']
            if data['encoder_identity']!=expected:raise ValueError('cached encoder identity mismatch')
            pool[value]=data
            while len(pool)>self.limits[kind]:pool.popitem(last=False)
        pool.move_to_end(value);return pool[value]

    def protein(self,sequence):return self._load('protein',sequence)
    def ligand(self,smiles):return self._load('ligand',smiles)

    def batch(self,frame,device):
        from bindra.manuscript.followup_models import CachedFeatures
        proteins=[self.protein(s)['features'] for s in frame.sequence]
        ligands=[self.ligand(s) for s in frame.smiles]
        size=len(frame);length=max(len(p) for p in proteins);tokens=max(len(l['tokens']) for l in ligands)
        p=torch.zeros(size,length,proteins[0].shape[-1]);pm=torch.zeros(size,length,dtype=torch.bool)
        l=torch.zeros(size,tokens,ligands[0]['tokens'].shape[-1]);lm=torch.zeros(size,tokens,dtype=torch.bool);physical=lm.clone()
        for i,(protein,ligand) in enumerate(zip(proteins,ligands)):
            p[i,:len(protein)]=protein.float();pm[i,:len(protein)]=True
            n=len(ligand['tokens']);l[i,:n]=ligand['tokens'].float();lm[i,:n]=True;physical[i,:n]=ligand['physical_mask']
        graph=torch.stack([item['graph_states'].float() for item in ligands])
        return CachedFeatures(p.to(device),pm.to(device),l.to(device),lm.to(device),physical.to(device),graph.to(device))


def prepare(frame,directory,*,ligand_checkpoint=PRETRAIN,device='cuda:0'):
    """Call only after the predecessor's GPU gate; all features are detached."""
    from bindra.features.cache import ProteinFeatureCache
    from bindra.encoders.protein_esmc import ESMCProteinEncoder
    from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
    from bindra.encoders.ligand_kpgt import KPGTConfig,_token_types,_token_to_bond
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);device=torch.device(device)
    upstream=[ProteinFeatureCache(p) for p in ('data/cache/proteins','data/cache/proteins_external','data/cache/proteins_manuscript') if (Path(p)/'index.json').exists()]
    fields=('weights_checksum','revision','feature_schema_version','output_dim','preprocessing_policy')
    contracts=[{key:c.metadata.to_dict().get(key) for key in fields} for c in upstream]
    if not contracts or any(c!=contracts[0] for c in contracts):raise ValueError('missing or incompatible original ESM-C frozen caches')
    if contracts[0]['output_dim']!=1152:raise ValueError('expected original ESM-C600M residue features')
    manifest=lock(directory/'manifest.json',{'schema':SCHEMA,'protein_contract':contracts[0],
        'ligand_checkpoint_sha256':sha256(ligand_checkpoint),'ligand_pretraining_epochs':5,
        'ligand_encoder':'LiGhT-mini; legacy internal KPGT filenames do not denote a substituted encoder',
        'learned_normalization':'fixed encoder preprocessing only; no supervised fit statistics in this cache',
        'protein_windowing':'original encoder windows and overlap merge; no residue truncation'})
    sequences=sorted(set(frame.sequence));smiles=sorted(set(frame.smiles));encoder=None
    for index,sequence in enumerate(sequences,1):
        target=directory/'protein'/(digest(sequence)+'.pt')
        if target.exists():continue
        feature=None
        for cache in upstream:
            key=cache.metadata.cache_key(sequence)
            if key in cache:feature=cache.get(key);break
        if feature is None:
            if encoder is None:encoder=ESMCProteinEncoder(device=device)
            feature=encoder.encode(sequence)
        actual={key:feature.encoder_metadata.to_dict().get(key) for key in fields}
        if actual!=manifest['protein_contract']:raise ValueError('new protein encoder/cache backend differs from frozen contract')
        values=feature.residue_features.detach().cpu().to(torch.bfloat16)
        if values.shape!=(len(sequence),1152):raise ValueError('protein position mapping is incomplete')
        atomic_torch_save({'schema':SCHEMA,'input_sha256':digest(sequence),'encoder_identity':actual,'features':values},target)
        if index%10==0 or index==len(sequences):write_json(directory/'progress.json',{'phase':'protein','completed':index,'total':len(sequences),'at':timestamp()})
    del encoder
    if device.type=='cuda':torch.cuda.empty_cache()
    missing=[s for s in smiles if not (directory/'ligand'/(digest(s)+'.pt')).exists()]
    if missing:
        model=KPGTLigandArmModule(KPGTConfig.mini())
        payload=torch.load(ligand_checkpoint,map_location='cpu',weights_only=False)
        model.module.load_state_dict(payload['model_state_dict'],strict=True);del payload
        model.to(device).eval().requires_grad_(False)
        for index,text in enumerate(missing,1):
            batch=model.collate_smiles([text]).to(device)
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                output=model.encode_for_fusion(batch)
            # The exact standardized graph supplies the mapping, not reparsed canonical bond order.
            parts=model.batch_builder.featurize(text) if hasattr(model,'batch_builder') else None
            from bindra.encoders.ligand_featurizers import LigandBatchBuilder
            if parts is None:parts=LigandBatchBuilder.for_config(KPGTConfig.mini()).featurize(text)
            graph=parts.graph
            kinds=_token_types(graph);atoms=graph.triplet_to_atoms
            if len(kinds)!=int(output.token_mask[0].sum()):raise ValueError('ligand token mapping/count mismatch')
            data={'schema':SCHEMA,'input_sha256':digest(text),'encoder_identity':manifest['ligand_checkpoint_sha256'],
                'tokens':output.tokens[0,output.token_mask[0]].detach().cpu().to(torch.bfloat16),
                'physical_mask':output.physical[0,output.token_mask[0]].detach().cpu(),
                'graph_states':output.graph_states[0].detach().cpu().to(torch.bfloat16),
                'token_types':kinds,'token_to_atom':atoms,'token_to_bond':_token_to_bond(graph),'num_atoms':graph.num_atoms}
            atomic_torch_save(data,directory/'ligand'/(digest(text)+'.pt'))
            if index%10==0 or index==len(missing):write_json(directory/'progress.json',{'phase':'ligand','completed':index,'total':len(missing),'at':timestamp()})
        del model
    if device.type=='cuda':torch.cuda.empty_cache()
    # A resume verifies every required entry through the same identity checks used by training.
    store=FrozenFeatureStore(directory)
    for sequence in sequences:store.protein(sequence)
    for text in smiles:store.ligand(text)
    write_json(directory/'complete.json',{'proteins':len(sequences),'ligands':len(smiles),'manifest_sha256':sha256(directory/'manifest.json'),'at':timestamp()})
    return store
