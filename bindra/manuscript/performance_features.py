"""Exact frozen-feature collation from resident ragged banks.

Only pretrained upstream outputs are cached. Trainable adapters, fusion states,
attention, normalization statistics, and labels never enter these banks.
"""
from dataclasses import fields
import time

import torch

from .followup_features import FrozenFeatureStore
from .followup_models import CachedFeatures


class ResidentFeatureStore(FrozenFeatureStore):
    def __init__(self, directory, *, protein_limit=512, ligand_limit=2048,
                 resident_budget_bytes=3*1024**3, backend='resident'):
        super().__init__(directory, protein_limit=protein_limit, ligand_limit=ligand_limit)
        self.resident_budget_bytes = resident_budget_bytes
        self.backend = backend
        self.banks = {}
        self.residency = {}
        self._pinned = {}

    def prepare_resident(self, frame, device):
        device = torch.device(device)
        key = str(device)
        sequences = sorted(set(frame.sequence))
        smiles = sorted(set(frame.smiles))
        if key in self.banks:
            bank = self.banks[key]
            if not set(sequences) <= bank['protein_lookup'].keys() or not set(smiles) <= bank['ligand_lookup'].keys():
                raise ValueError('resident cache does not contain requested entities')
            return self.residency[key]
        start = time.perf_counter()
        # Retain every entity in host memory as well, with the same identity checks.
        self.limits['protein'] = max(self.limits['protein'], len(sequences))
        self.limits['ligand'] = max(self.limits['ligand'], len(smiles))
        proteins = [self.protein(s)['features'] for s in sequences]
        ligands = [self.ligand(s) for s in smiles]
        bytes_needed = sum(t.numel()*t.element_size() for t in proteins)
        bytes_needed += sum(x[k].numel()*x[k].element_size()
                            for x in ligands for k in ('tokens','physical_mask','graph_states'))
        if bytes_needed > self.resident_budget_bytes:
            result = {'backend':'pinned','reason':'resident budget exceeded',
                      'bytes_required':bytes_needed,'seconds':time.perf_counter()-start}
            self.residency[key] = result
            return result
        def ragged(tensors):
            lengths = [len(t) for t in tensors]
            offsets = [0]
            for n in lengths[:-1]:
                offsets.append(offsets[-1]+n)
            return (torch.cat(tensors).detach().to(device),
                    torch.tensor(offsets, dtype=torch.long, device=device), lengths)
        p, po, pl = ragged(proteins)
        l, lo, ll = ragged([x['tokens'] for x in ligands])
        physical = torch.cat([x['physical_mask'] for x in ligands]).to(device)
        graph = torch.stack([x['graph_states'] for x in ligands]).detach().to(device)
        self.banks[key] = {'protein':p,'protein_offsets':po,'protein_lengths':pl,
                           'ligand':l,'ligand_offsets':lo,'ligand_lengths':ll,
                           'physical':physical,'graph':graph,
                           'protein_lookup':{s:i for i,s in enumerate(sequences)},
                           'ligand_lookup':{s:i for i,s in enumerate(smiles)}}
        result = {'backend':'resident','device':key,'proteins':len(sequences),'ligands':len(smiles),
                  'bytes_required':bytes_needed,'seconds':time.perf_counter()-start,
                  'cached_computation':'frozen encoder outputs only; no labels or adapted features'}
        self.residency[key] = result
        return result

    def _pinned_batch(self, frame, device):
        # Reuse pinned allocations. The same-stream event is completed before
        # the buffer can be overwritten on its next use.
        original = super().batch(frame, 'cpu')
        output = {}
        for field in fields(CachedFeatures):
            value = getattr(original, field.name)
            if value is None:
                output[field.name] = None
                continue
            cached = self._pinned.get(field.name)
            if cached is not None:
                cached[1].synchronize()
            if cached is None or cached[0].numel() < value.numel() or cached[0].dtype != value.dtype:
                buffer = torch.empty(value.numel(), dtype=value.dtype, pin_memory=True)
            else:
                buffer = cached[0]
            view = buffer[:value.numel()].view(value.shape)
            view.copy_(value)
            output[field.name] = view.to(device, non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            self._pinned[field.name] = (buffer, event)
        return CachedFeatures(**output)

    def batch(self, frame, device):
        device = torch.device(device)
        key = str(device)
        if self.backend == 'cpu':
            return super().batch(frame, device)
        if self.backend == 'pinned' and device.type == 'cuda':
            return self._pinned_batch(frame, device)
        if key not in self.banks:
            report = self.prepare_resident(frame, device)
            if report['backend'] != 'resident':
                return self._pinned_batch(frame, device) if device.type == 'cuda' else super().batch(frame, device)
        bank = self.banks[key]
        pids = [bank['protein_lookup'][s] for s in frame.sequence]
        lids = [bank['ligand_lookup'][s] for s in frame.smiles]
        pindices = torch.tensor(pids, device=device, dtype=torch.long)
        lindices = torch.tensor(lids, device=device, dtype=torch.long)
        def gather(name, indices, ids):
            lengths = [bank[name+'_lengths'][i] for i in ids]
            positions = torch.arange(max(lengths), device=device)
            mask = positions[None,:] < torch.tensor(lengths,device=device)[:,None]
            offsets = bank[name+'_offsets'][indices,None]+positions[None,:]
            # Invalid positions may cross a ragged boundary; mask them to exact
            # zero after gather. Clamp only the final bank boundary.
            safe = offsets.clamp(max=len(bank[name])-1)
            values = bank[name][safe].float().masked_fill(~mask[:,:,None],0)
            return values, mask, safe
        p, pm, _ = gather('protein', pindices, pids)
        l, lm, safe = gather('ligand', lindices, lids)
        physical = bank['physical'][safe] & lm
        graph = bank['graph'][lindices].float()
        return CachedFeatures(p, pm, l, lm, physical, graph)
