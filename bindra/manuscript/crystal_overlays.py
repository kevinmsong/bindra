"""Experimental-coordinate overlays of ensemble attention, not predicted poses."""
from pathlib import Path
import json
import numpy as np


def render(root, case='6YOJ_P4N'):
    from rdkit import Chem
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from bindra.manuscript.figures import style,save,plt
    root=Path(root);folder=root/'structures'/case
    metadata=json.loads((folder/'mapping.json').read_text())
    matrices=np.load(folder/'ibam_matrices.npz')
    export_metadata=json.loads((folder/'ibam_metadata.json').read_text())
    physical=np.array([kind in ('atom','bond') for kind in export_metadata['token_types']])
    values=matrices['token_residue'][physical].mean(0)
    xyz=np.load(folder/'contacts.npz')['ligand_coordinates']
    ca=np.asarray([[np.nan if v is None else v for v in row] for row in metadata['ca_coordinates']])
    resolved=np.isfinite(ca).all(1)
    molecule=Chem.MolFromSmiles(metadata['smiles'])
    # Geometric orientation fixed by PCA, independent of attention or agreement.
    center=ca[resolved].mean(0)
    _,_,rotation=np.linalg.svd(ca[resolved]-center,full_matrices=False)
    if np.linalg.det(rotation)<0:rotation[-1]*=-1
    ca=(ca-center)@rotation.T;xyz=(xyz-center)@rotation.T
    pocket=resolved & (np.linalg.norm(ca[:,None,:]-xyz[None,:,:],axis=-1).min(1)<=10)
    style();fig=plt.figure(figsize=(7.1,3.5),layout='constrained')
    axes=[fig.add_subplot(1,2,i+1,projection='3d',proj_type='ortho') for i in range(2)]
    norm=Normalize(0,float(values.max()))
    for ax,mask,title in zip(axes,(resolved,pocket),('A  Crystal backbone','B  Ligand pocket (Cα within 10 Å)')):
        segments=[];weights=[]
        for index in range(len(ca)-1):
            if mask[index] and mask[index+1] and np.linalg.norm(ca[index]-ca[index+1])<5:
                segments.append([ca[index],ca[index+1]]);weights.append((values[index]+values[index+1])/2)
        lines=Line3DCollection(segments,cmap='viridis',norm=norm,linewidth=2.)
        lines.set_array(np.asarray(weights));ax.add_collection3d(lines)
        ax.scatter(*ca[mask].T,c=values[mask],cmap='viridis',norm=norm,s=6,depthshade=False)
        for bond in molecule.GetBonds():
            coordinates=xyz[[bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()]]
            ax.plot(*coordinates.T,color='#D55E00',lw=1.8)
        ax.scatter(*xyz.T,s=10,color='#E69F00',depthshade=False)
        bounds=np.vstack([ca[mask],xyz]);middle=(bounds.min(0)+bounds.max(0))/2
        radius=max(np.ptp(bounds,axis=0))/2*1.06
        ax.set(xlim=(middle[0]-radius,middle[0]+radius),ylim=(middle[1]-radius,middle[1]+radius),zlim=(middle[2]-radius,middle[2]+radius))
        ax.set_box_aspect((1,1,1));ax.view_init(20,65);ax.set_axis_off();ax.set_title(title,fontsize=9)
    colorbar=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=axes,shrink=.65,pad=.015)
    colorbar.set_label('Residue attention (mean weight)')
    fig.suptitle(f"FAK1–P4N | {metadata['pdb_id']}, {metadata['resolution']:.2f} Å | {int(resolved.sum())} resolved residues",fontsize=10)
    save(fig,folder/'crystal_attention_overlay',[folder/'mapping.json',folder/'contacts.npz',folder/'ibam_matrices.npz',folder/'ibam_metadata.json'],
        'Experimental Cα backbone colored by last-layer, mean-head ligand-to-protein attention averaged over physical ligand tokens and three frozen models. Nonphysical tokens are excluded here and retained in numeric exports. Orange sticks show deposited ligand coordinates. Both panels share the raw attention scale. Pocket inclusion and PCA orientation use geometry alone; missing backbone segments are omitted. Attention does not identify a causal binding mechanism.')
    return folder/'crystal_attention_overlay.preview.png'


if __name__=='__main__':print(render('runs/manuscript/20261017/ensemble-case-studies'))
