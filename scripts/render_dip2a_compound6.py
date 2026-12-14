"""Render saved DIP2A/compound-6 inference arrays, without loading any models.

Run after inference:
    .venv\\Scripts\\python.exe scripts/render_dip2a_compound6.py

The figures retain native attention weights. Ligand-only encoder maps are
explicitly distinguished from target-conditioned cross-attention.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


COLORMAP = "viridis"


def _save(fig, stem: Path, dpi: int):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def _molecule(smiles, token_atoms, weights, stem, *, size=(2400, 640), numbers=True):
    """Draw weights on original-SMILES bond indices using verified atom pairs."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("RDKit rejected the saved input SMILES")
    rdDepictor.Compute2DCoords(molecule)
    weights = np.asarray(weights)
    if len(token_atoms) != len(weights):
        raise ValueError("One depiction weight is required per physical bond token")
    index_weights = {}
    for atoms, value in zip(token_atoms, weights):
        if len(atoms) != 2:
            raise ValueError("This rendering expects physical bond tokens only")
        bond = molecule.GetBondBetweenAtoms(int(atoms[0]), int(atoms[1]))
        if bond is None:
            raise ValueError("Saved token mapping does not identify an input-molecule bond")
        index_weights[bond.GetIdx()] = float(value)
    if len(index_weights) != molecule.GetNumBonds():
        raise ValueError("Saved physical-token mapping does not cover all ligand bonds")
    norm = Normalize(vmin=0, vmax=max(index_weights.values(), default=1) or 1)
    colors = {i: tuple(plt.colormaps[COLORMAP](norm(value))[:3]) for i, value in index_weights.items()}

    def draw(svg):
        drawer = (rdMolDraw2D.MolDraw2DSVG if svg else rdMolDraw2D.MolDraw2DCairo)(*size)
        options = drawer.drawOptions()
        options.useBWAtomPalette()
        options.padding = 0.06
        options.bondLineWidth = 2.2
        options.highlightBondWidthMultiplier = 12
        options.fixedFontSize = 30 if molecule.GetNumAtoms() > 40 else 36
        options.annotationFontScale = 0.72
        options.setAnnotationColour((0.13, 0.13, 0.13))
        options.setBondNoteColour((0.13, 0.13, 0.13))
        if numbers:
            for bond in molecule.GetBonds():
                bond.SetProp("bondNote", str(bond.GetIdx() + 1))
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, molecule, highlightAtoms=[], highlightBonds=list(colors), highlightBondColors=colors
        )
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    svg = draw(True)
    raster_bytes = draw(False)
    raster = Image.open(io.BytesIO(raster_bytes)).convert("RGB")
    ink = np.any(np.asarray(raster) < 245, axis=2)
    ys, xs = np.where(ink)
    # RDKit leaves large white vertical margins around extended PEG linkers.
    # Crop both representations to the same bounds; chemical geometry is unchanged.
    left, top = max(0, int(xs.min()) - 18), max(0, int(ys.min()) - 18)
    right, bottom = min(size[0], int(xs.max()) + 19), min(size[1], int(ys.max()) + 19)
    width, height = right - left, bottom - top
    svg = svg.replace(f"width='{size[0]}px' height='{size[1]}px' viewBox='0 0 {size[0]} {size[1]}'",
                      f"width='{width}px' height='{height}px' viewBox='{left} {top} {width} {height}'", 1)
    stem.with_suffix(".svg").write_text(svg, encoding="utf-8")
    raster = raster.crop((left, top, right, bottom))
    raster.save(stem.with_suffix(".png"))
    return np.asarray(raster), index_weights


def _prediction_text(predictions, compound_id):
    rows = predictions[predictions.compound_id == compound_id]
    labels = []
    for role, name in (("primary", "Pooled primary"), ("attention", "iBAM companion")):
        selected = rows[rows.model_role == role]
        if len(selected):
            row = selected.iloc[0]
            labels.append(f"{name}: pKd {row.predicted_pKd:.3f} (member SD {row.member_sd:.3f})")
    return "     |     ".join(labels)


def render_compound(root: Path, inputs, compound, predictions, *, top_n=32, dpi=220):
    folder = root / "maps" / compound["id"]
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    metadata = json.loads((folder / "ibam_metadata.json").read_text(encoding="utf-8"))
    with np.load(folder / "ibam_matrices.npz") as source:
        arrays = {key: source[key].copy() for key in source.files}
    sequence = inputs["sequence"]
    positions = arrays["residue_positions"].astype(int)
    if len(positions) != len(sequence) or not np.array_equal(positions, np.arange(len(sequence))):
        raise ValueError("Figures require the complete original sequence in residue order")
    if "residue_salience" not in arrays:
        raise ValueError("Reverse cross-attention is required to rank DIP2A residues")
    salience = arrays["residue_salience"]
    physical = np.asarray([kind in ("bond", "TokenType.BOND") for kind in metadata["token_types"]])
    token_atoms = [atoms for atoms, selected in zip(metadata["token_to_atom"], physical) if selected]
    mol = Chem.MolFromSmiles(compound["smiles"])
    bond_ids = np.asarray([mol.GetBondBetweenAtoms(*map(int, atoms)).GetIdx() + 1 for atoms in token_atoms])
    sort_bonds = np.argsort(bond_ids)
    bond_ids = bond_ids[sort_bonds]
    p2l = arrays["residue_token"][:, physical]
    if p2l.shape != (len(sequence), mol.GetNumBonds()):
        raise ValueError("The target-conditioned bond map has incompatible dimensions")
    ranks = np.argsort(-salience, kind="stable")[:min(top_n, len(salience))]
    share = salience / salience.sum() * 100
    mean_bond_attention = p2l.mean(axis=0)
    depiction, _ = _molecule(compound["smiles"], token_atoms, mean_bond_attention,
        figures / f"{compound['id']}_target_conditioned_bonds", numbers=True)

    fig = plt.figure(figsize=(17, 12.6), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1.7, 5.6, 2.7))
    profile = fig.add_subplot(grid[0])
    profile.plot(positions + 1, share, color="#0072B2", lw=1)
    profile.fill_between(positions + 1, share, color="#0072B2", alpha=.14, linewidth=0)
    profile.scatter(positions[ranks] + 1, share[ranks], s=12, color="#D55E00", zorder=3,
                    label=f"{len(ranks)} residues shown in panel B")
    profile.axhline(100 / len(sequence), color=".55", lw=.8, ls="--", label="Uniform reference")
    profile.set(xlim=(1, len(sequence)), xlabel="DIP2A sequence position (1-based)",
                ylabel="Ligand → protein\nattention share (%)")
    profile.set_title(f"A  |  Full DIP2A profile ({len(sequence):,} residues)", loc="left", fontweight="bold")
    profile.legend(loc="upper right", frameon=False, ncols=2, fontsize=8)
    profile.spines[["top", "right"]].set_visible(False)

    heat = fig.add_subplot(grid[1])
    image = heat.imshow(p2l[ranks][:, sort_bonds], cmap=COLORMAP, vmin=0, aspect="auto", interpolation="nearest")
    heat.set_yticks(np.arange(len(ranks)))
    heat.set_yticklabels([f"{sequence[index]}{index + 1}" for index in ranks], fontsize=8)
    heat.set_xticks(np.arange(len(bond_ids)))
    heat.set_xticklabels([str(value) for value in bond_ids], fontsize=7, rotation=90)
    heat.set(xlabel="Ligand bond number (1-based; numbered structure below)",
             ylabel="DIP2A residues, highest salience first")
    heat.set_title(f"B  |  Native protein → ligand iBAM · {len(ranks)} highest-ranked residues", loc="left", fontweight="bold")
    fig.colorbar(image, ax=heat, fraction=.016, pad=.012, panchor=False, label="Native attention weight")

    structure = fig.add_subplot(grid[2])
    structure.imshow(depiction, interpolation="lanczos")
    structure.set_anchor("C")
    structure.set_axis_off()
    structure.set_title("C  |  Target-conditioned bond attention · mean protein → ligand weight over all DIP2A residues",
                        loc="left", fontweight="bold", fontsize=10)
    scalar = plt.cm.ScalarMappable(norm=Normalize(0, float(mean_bond_attention.max()) or 1), cmap=COLORMAP)
    fig.colorbar(scalar, ax=structure, fraction=.016, pad=.012, panchor=False, label="Mean native attention weight")
    fig.suptitle(f"{compound['name']} × DIP2A\n{_prediction_text(predictions, compound['id'])}", fontsize=14)
    fig.supxlabel(
        "Three-model BINDRA-iBAM mean; last cross-attention layer, mean over heads. Row selection uses ligand → protein salience.\n"
        "Knowledge-token mass remains in raw arrays; physical weights are not renormalized. Attention does not establish contacts or binding.",
        fontsize=8,
    )
    _save(fig, figures / f"{compound['id']}_ibam", dpi)

    with np.load(folder / "ensemble_bond_map.npz") as source:
        bond_matrix = source["matrix"].copy()
    if bond_matrix.shape != (len(bond_ids), len(bond_ids)):
        raise ValueError("Ligand-only attention dimensions differ from verified bond mapping")
    hub = bond_matrix.sum(axis=0)
    bond_depiction, _ = _molecule(compound["smiles"], token_atoms, hub,
        figures / f"{compound['id']}_ligand_encoder_bonds", numbers=True)
    fig = plt.figure(figsize=(14, 10.4), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(6.2, 2.5))
    ax = fig.add_subplot(grid[0])
    ax.set_anchor("C")
    image = ax.imshow(bond_matrix[np.ix_(sort_bonds, sort_bonds)], cmap=COLORMAP, vmin=0,
                      aspect="equal", interpolation="nearest")
    ticks = np.arange(len(bond_ids)) if len(bond_ids) <= 28 else np.arange(0, len(bond_ids), 2)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(bond_ids[ticks], fontsize=7, rotation=90)
    ax.set_yticklabels(bond_ids[ticks], fontsize=7)
    ax.set(xlabel="Source ligand bond (1-based)", ylabel="Receiving ligand bond (1-based)")
    fig.colorbar(image, ax=ax, fraction=.025, pad=.016, panchor=False, label="Ligand-encoder attention weight")
    structure = fig.add_subplot(grid[1])
    structure.imshow(bond_depiction, interpolation="lanczos")
    structure.set_anchor("C")
    structure.set_axis_off()
    structure.set_title("Bond colors: summed source attention across physical receiving bonds", loc="left", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, float(hub.max()) or 1), cmap=COLORMAP),
                 ax=structure, fraction=.025, pad=.016, panchor=False, label="Source attention sum")
    fig.suptitle(f"{compound['name']} | ligand-only bond-to-bond map\nDIP2A-independent frozen ligand encoder", fontsize=14)
    fig.supxlabel(
        "Last ligand-encoder layer, mean over heads. The same frozen encoder is shared by all three downstream models.\n"
        "Receiving rows can sum below 1 because knowledge-node attention is retained separately. This is not bond strength or contact probability.",
        fontsize=8,
    )
    _save(fig, figures / f"{compound['id']}_bond_map", dpi)
    return {"compound_id": compound["id"], "n_residues": len(sequence), "n_bonds": len(bond_ids),
            "top_residues_displayed": (ranks + 1).tolist(),
            "ibam_figure": str(figures / f"{compound['id']}_ibam.png"),
            "bond_map_figure": str(figures / f"{compound['id']}_bond_map.png"),
            "interpretation": "Exploratory model attention; no experimentally established contacts or binding."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/dip2a_compound6_20261101"))
    parser.add_argument("--top", type=int, default=32)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    if args.top < 1 or args.dpi < 72:
        parser.error("--top must be positive and --dpi at least 72")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    inputs = json.loads((args.root / "inputs.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(args.root / "predictions.csv")
    reports = [render_compound(args.root, inputs, compound, predictions, top_n=args.top, dpi=args.dpi)
               for compound in inputs["compounds"]]
    (args.root / "figures" / "render_manifest.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
