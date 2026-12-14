"""Vector chemical depictions from frozen ensemble maps; no model inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from bindra.manuscript.artifacts import sha256,write_json


def mapped_bond_weights(molecule, token_types, token_to_atom, weights):
    """Resolve physical tokens by atom pairs, never assume RDKit bond ordering."""
    physical=[atoms for kind,atoms in zip(token_types,token_to_atom) if kind in ('bond','atom')]
    if len(physical)!=len(weights):raise ValueError('physical token/weight count mismatch')
    result=np.full(molecule.GetNumBonds(),np.nan)
    for atoms,value in zip(physical,weights):
        if len(atoms)==1:continue
        if len(atoms)!=2:raise ValueError('invalid physical token atom mapping')
        bond=molecule.GetBondBetweenAtoms(int(atoms[0]),int(atoms[1]))
        if bond is None:raise ValueError('mapped token is not a molecular bond')
        index=bond.GetIdx()
        if np.isfinite(result[index]):raise ValueError('duplicate mapped molecular bond')
        result[index]=float(value)
    if not np.isfinite(result).all():raise ValueError('incomplete molecular bond mapping')
    return result


def _drawing(molecule, weights):
    import matplotlib
    scale=max(float(np.max(weights)),np.finfo(float).eps)
    colors={index:tuple(matplotlib.colormaps['viridis'](float(value)/scale))[:3] for index,value in enumerate(weights)}
    drawer=rdMolDraw2D.MolDraw2DSVG(1100,800)
    options=drawer.drawOptions();options.useBWAtomPalette()
    options.fixedFontSize=42;options.bondLineWidth=2.5
    options.highlightBondWidthMultiplier=10;options.padding=.10
    rdMolDraw2D.PrepareAndDrawMolecule(drawer,molecule,highlightAtoms=[],
        highlightBonds=list(colors),highlightBondColors=colors)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render(root='runs/manuscript/20261017/ensemble-case-studies'):
    import pymupdf
    from PIL import Image
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from bindra.manuscript.figures import style,save,plt,inspect_exports
    root=Path(root);folder=root/'structures/6YOJ_P4N'
    mapping=json.loads((folder/'mapping.json').read_text())
    metadata=json.loads((folder/'ibam_metadata.json').read_text())
    molecule=Chem.MolFromSmiles(mapping['smiles']);rdDepictor.Compute2DCoords(molecule)
    physical=np.array([kind in ('bond','atom') for kind in metadata['token_types']])
    ibam=np.load(folder/'ibam_matrices.npz')['residue_token'][:,physical].mean(0)
    native=np.load(folder/'ensemble_bond_map.npz')['matrix'].mean(0)
    weights=[mapped_bond_weights(molecule,metadata['token_types'],metadata['token_to_atom'],values)
             for values in (ibam,native)]
    rows=[]
    names=mapping['atom_names_in_smiles_order']
    for bond in molecule.GetBonds():
        left,right=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();index=bond.GetIdx()
        rows.append({'bond_index':index,'atom_index_1':left,'atom_index_2':right,
            'PDB_atom_name_1':names[left],'PDB_atom_name_2':names[right],
            'protein_to_ligand_mean_attention':weights[0][index],
            'ligand_encoder_mean_incoming_attention':weights[1][index]})
    table=folder/'molecular_bond_weights.csv';pd.DataFrame(rows).to_csv(table,index=False)
    sources=[folder/'mapping.json',folder/'ibam_metadata.json',folder/'ibam_matrices.npz',folder/'ensemble_bond_map.npz',table]
    style();fig,axes=plt.subplots(1,2,figsize=(7.1,3.7),layout='constrained')
    titles=['A  Protein-to-ligand iBAM','B  Ligand encoder bond map']
    for ax,values,title in zip(axes,weights,titles):
        ax.axis('off');ax.set_title(title,fontsize=10)
        fig.colorbar(ScalarMappable(norm=Normalize(0,float(values.max())),cmap='viridis'),
            ax=ax,orientation='horizontal',shrink=.82,pad=.01,label='Mean incoming attention weight')
    fig.suptitle('FAK1–P4N | fixed three-model ensemble',fontsize=10)
    caption=('P4N chemical bonds are colored using raw last-layer mean-head ensemble attention. '
        'A: protein-to-ligand attention averaged over all 282 deposited construct residues. '
        'B: ligand-only attention averaged over physical query tokens before target conditioning. '
        'The two color scales are independent; physical weights are not renormalized after excluding knowledge tokens. '
        'Bond-to-atom and PDB-name mappings and raw values accompany the figure. Attention does not measure bond strength or establish physical contacts.')
    fig.canvas.draw();fig.set_layout_engine('none')
    bounds=fig.get_tightbbox(fig.canvas.get_renderer()).padded(.06)
    base=Path('tmp/ensemble-molecule-maps/layout');save(fig,base,sources,caption)
    stem=folder/'ensemble_molecular_maps'
    with pymupdf.open(base.with_suffix('.pdf')) as document:
        page=document[0]
        for index,(ax,values) in enumerate(zip(axes,weights)):
            svg=_drawing(molecule,values)
            (folder/f'molecular_map_panel_{index+1}.svg').write_text(svg,encoding='utf-8')
            box=ax.get_position();width,height=fig.get_size_inches()
            rectangle=pymupdf.Rect((box.x0*width-bounds.x0)*72,(bounds.y1-box.y1*height)*72,
                (box.x1*width-bounds.x0)*72,(bounds.y1-box.y0*height)*72)
            with pymupdf.open(stream=svg.encode(),filetype='svg') as chemical:
                with pymupdf.open(stream=chemical.convert_to_pdf(),filetype='pdf') as vector:
                    page.show_pdf_page(rectangle,vector,0)
        document.save(stem.with_suffix('.pdf'),no_new_id=True)
        stem.with_suffix('.svg').write_text(page.get_svg_image(text_as_path=False),encoding='utf-8')
        pixels=page.get_pixmap(dpi=600,alpha=False);pixels.save(stem.with_suffix('.png'))
        Image.frombytes('RGB',(pixels.width,pixels.height),pixels.samples).save(stem.with_suffix('.tiff'),dpi=(600,600),compression='tiff_lzw')
        page.get_pixmap(dpi=150,alpha=False).save(stem.with_suffix('.preview.png'))
    report=inspect_exports(stem)
    write_json(stem.with_suffix('.sources.json'),{'caption':caption,'dpi':600,'visual_review_status':'pending',
        'pdf_sha256':sha256(stem.with_suffix('.pdf')),
        'artifacts':{ext:sha256(stem.with_suffix('.'+ext)) for ext in ('pdf','svg','png','tiff')},
        'sources':[{'path':str(p),'sha256':sha256(p)} for p in sources],
        'export_qa':report,'chemical_atoms':molecule.GetNumAtoms(),'chemical_bonds':molecule.GetNumBonds(),
        'mapping':'bond indices resolved from exact token atom pairs; displayed structure follows deposited chemical mapping'})
    return stem


if __name__=='__main__':print(render())
