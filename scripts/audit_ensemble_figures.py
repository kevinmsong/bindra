"""Rebuild structural figures with current geometry checks from frozen matrices."""
from pathlib import Path
import json
import numpy as np
from bindra.manuscript.artifacts import write_json,timestamp


def main():
    from bindra.manuscript.ensemble_cases import _structure_figure
    root=Path('runs/manuscript/20261017/ensemble-case-studies')
    folders=sorted((root/'structures').glob('*/complete.json'))
    for number,path in enumerate(folders,1):
        folder=path.parent;metadata=json.loads((folder/'mapping.json').read_text())
        exported=json.loads((folder/'ibam_metadata.json').read_text())
        matrices=np.load(folder/'ibam_matrices.npz')
        physical=np.array([kind in ('atom','bond') for kind in exported['token_types']])
        l2p=matrices['token_residue'][physical];residue=l2p.mean(0)
        pair=np.zeros_like(matrices['residue_atom'])
        atom_lists=[atoms for atoms,keep in zip(exported['token_to_atom'],physical) if keep]
        for values,atoms in zip(l2p,atom_lists):
            for atom in atoms:pair[:,atom]+=values/len(atoms)
        distance=np.load(folder/'contacts.npz')['distance']
        _structure_figure(folder,metadata,None,residue,pair,distance,np.isfinite(distance).all(1))
        write_json(root/'structures/figure_audit_progress.json',{'completed':number,'total':len(folders),'at':timestamp()})
        print(f'structural figure QA {number}/{len(folders)}: {folder.name}',flush=True)


if __name__=='__main__':main()
