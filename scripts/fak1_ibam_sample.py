"""Reproduce a preliminary FAK1/P4N attention example from a Davis checkpoint.

This sample is outside benchmark model selection and the reserved-panel results.
CPU inference uses the existing frozen ESM-C cache; ongoing training is untouched.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from bindra.features.cache import ProteinFeatureCache
from bindra.ibam.bond_map import build_bond_map
from bindra.ibam.export import AggregationPolicy, export_ibam
from bindra.manuscript.artifacts import sha256, timestamp, write_json
from bindra.manuscript.benchmark_training import BenchmarkBindra
from bindra.manuscript.figures import save, style
from bindra.manuscript.structures import contact_scores, load_complex


def select_checkpoint(root):
    candidates = []
    for history in Path(root).glob("tuning-*/fold-*/history.json"):
        data = json.loads(history.read_text())
        checkpoint = history.parent / "best.pt"
        if not checkpoint.exists() or not data["history"]:
            continue
        best = min(data["history"], key=lambda row: row["validation_mse"])
        candidates.append({"checkpoint": str(checkpoint), "epoch_index": best["epoch"],
                           "validation_mse": best["validation_mse"], "config": data["config"]})
    if not candidates:
        raise ValueError("No current Davis BINDRA validation checkpoints exist")
    return min(candidates, key=lambda row: row["validation_mse"]), candidates


def protein_features(sequence):
    for root in ("data/cache/proteins_manuscript", "data/cache/proteins_external", "data/cache/proteins"):
        if not (Path(root) / "index.json").exists():
            continue
        cache = ProteinFeatureCache(root)
        key = cache.metadata.cache_key(sequence)
        if key in cache:
            return cache.get(key), root
    raise ValueError("FAK1 crystal-construct protein features must first be cached")


def molecule_drawing(mol, scores, *, size=(2600, 2100), svg=False):
    import matplotlib
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=0., vmax=max(float(np.max(scores)), 1e-12))
    colors = {int(i): tuple(matplotlib.colormaps["viridis"](norm(float(s)))[:3])
              for i, s in enumerate(scores)}
    drawer = (rdMolDraw2D.MolDraw2DSVG if svg else rdMolDraw2D.MolDraw2DCairo)(*size)
    options = drawer.drawOptions()
    options.useBWAtomPalette()
    options.fixedFontSize = 86 if size[0] > 2000 else 32
    options.bondLineWidth = 4 if size[0] > 2000 else 2
    options.highlightBondWidthMultiplier = 8
    options.padding = .08
    options.annotationFontScale = .65
    options.setAnnotationColour((.2, .2, .2))
    for bond in mol.GetBonds():
        bond.SetProp("bondNote", str(bond.GetIdx() + 1))
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=[],
        highlightBonds=list(colors), highlightBondColors=colors)
    drawer.FinishDrawing()
    drawing = drawer.GetDrawingText()
    return drawing if svg else np.asarray(Image.open(io.BytesIO(drawing)).convert("RGB"))


def standalone_depiction(mol, scores, stem):
    """Keep the chemical drawing genuinely vector in SVG/PDF."""
    import pymupdf
    svg = molecule_drawing(mol, scores, size=(1200, 900), svg=True)
    Path(str(stem) + ".svg").write_text(svg, encoding="utf-8")
    with pymupdf.open(stream=svg.encode(), filetype="svg") as drawing:
        pdf = drawing.convert_to_pdf()
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        # RDKit's 1200x900 drawing is a 4x3-inch publication panel.
        page = document[0]
        scaled = pymupdf.open()
        target = scaled.new_page(width=288, height=216)
        target.show_pdf_page(target.rect, document, 0)
        scaled.save(str(stem) + ".pdf")
        pix = target.get_pixmap(dpi=600)
        pix.save(str(stem) + ".png")
        Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(
            str(stem) + ".tiff", dpi=(600, 600), compression="tiff_lzw")
        target.get_pixmap(dpi=180).save(str(stem) + ".preview.png")
        scaled.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", default="runs/manuscript/samples/20261012-fak1-p4n")
    parser.add_argument("--replot", action="store_true", help="Redraw saved matrices without model inference")
    parser.add_argument("--profile-scale", choices=("raw", "minmax"), default="minmax")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        metadata = json.loads((out / "mapping.json").read_text())
        manifest = json.loads((out / "sample.json").read_text())
        with np.load(out / "sample_matrices.npz") as a:
            mol = Chem.MolFromSmiles(metadata["smiles"])
            rdDepictor.Compute2DCoords(mol)
            make_figures(out, mol, metadata, manifest, a["protein_to_bond"], a["residue_salience"],
                a["target_conditioned_bond_salience"], a["encoder_bond_map"], a["encoder_bond_hub"],
                np.isfinite(a["minimum_heavy_atom_distances_A"][:, 0]), a["crystal_contacts_4A"],
                profile_scale=args.profile_scale, ibam_only=True)
        return
    selected, candidates = select_checkpoint("runs/manuscript/20261012/davis/matched/bindra")
    source = Path(args.checkpoint or selected["checkpoint"])
    frozen = out / "checkpoint.pt"
    before = sha256(source)
    shutil.copy2(source, frozen)
    if sha256(frozen) != before or sha256(source) != before:
        raise ValueError("Checkpoint changed during snapshot; rerun the sample")
    payload = torch.load(frozen, map_location="cpu", weights_only=False)
    if payload.get("kind") != "bindra-benchmark-regressor-v1" or payload["model_name"] != "bindra":
        raise ValueError("A current BINDRA benchmark regressor is required")
    if payload["dataset_manifest"]["scale"] != "pKd":
        raise ValueError("This sample requires the Davis pKd regressor")
    model = BenchmarkBindra(dropout=payload["config"]["dropout"])
    model.load_state_dict(payload["model"], strict=True)
    model.eval().requires_grad_(False)
    metadata, distance, ligand_coords = load_complex("6YOJ", "P4N")
    features, cache_root = protein_features(metadata["sequence"])
    # Check the same encoder/cache contract used for benchmark training.
    expected = json.loads(Path("data/cache/manuscript/davis/bindra/cache_manifest.json").read_text())
    encoder = features.encoder_metadata.to_dict()
    for field in ("weights_checksum", "revision", "feature_schema_version", "output_dim", "preprocessing_policy"):
        if encoder[field] != expected["protein_encoder_metadata"][field]:
            raise ValueError(f"Sample protein features differ from benchmark encoder contract: {field}")
    write_json(out / "benchmark_input_contract.json", expected)
    protein = features.residue_features.float()[None]
    mask = torch.ones(protein.shape[:2], dtype=torch.bool)
    batch = model.backbone.ligand_encoder.collate_smiles([metadata["smiles"]])
    with torch.inference_mode():
        output = model.backbone(protein, mask, batch, need_attention=True)
        prediction = float(model.score(output.pair_representation)[0, 0])
        # The random, unused endpoint heads inside the benchmark backbone are
        # deliberately never interpreted as predictions.
        _, attention, bias = model.backbone.ligand_encoder.module.triplet_states(
            batch.graphs, batch.fingerprints, batch.descriptors, return_attention=True)
    from bindra.encoders.ligand_kpgt import KPGTLigandEncoder
    ligand = KPGTLigandEncoder(model.backbone.config.ligand,
        module=model.backbone.ligand_encoder.module, device="cpu", checkpoint=before).encode(metadata["smiles"])
    export = export_ibam(output.fusion, ligand, residue_positions=features.residue_indices,
        policy=AggregationPolicy(), model_checkpoint=before, protein_encoder=features.encoder_metadata.name)
    export.write(out)
    assert np.allclose(export.residue_token.sum(1), 1., atol=1e-5)
    assert np.allclose(export.token_residue.sum(1), 1., atol=1e-5)
    assert np.allclose(export.residue_atom.sum(1)+export.nonphysical_mass, 1., atol=1e-5)
    physical = np.array([kind == "bond" for kind in export.token_types])
    tokens = np.flatnonzero(physical)
    mol = Chem.MolFromSmiles(metadata["smiles"])
    assert len(tokens) == mol.GetNumBonds()
    assert tuple(export.token_to_bond[i] for i in tokens) == tuple(range(mol.GetNumBonds()))
    assert mol.GetNumAtoms() == len(metadata["atom_names_in_smiles_order"])
    bond_map = build_bond_map(attention, bias, batch.graphs,
        bond_to_atoms=tuple(export.token_to_atom[i] for i in tokens))
    # Last layer, mean heads, consistent with the fixed cross-attention policy.
    bond_matrix = bond_map.by_layer_head[-1].mean(0)
    bond_hub = bond_matrix.sum(0)
    resolved = np.isfinite(distance[:, 0])
    contacts = resolved & (np.nan_to_num(distance, nan=np.inf).min(1) <= 4.)
    p2l = export.residue_token[:, physical]
    l2p = export.token_residue[physical]
    residue_salience = l2p.mean(0)
    bond_salience = p2l[resolved].mean(0)
    all_l2p = torch.stack(output.fusion.l2p_attention).squeeze(1).numpy()
    np.savez_compressed(out / "sample_matrices.npz", protein_to_bond=p2l,
        bond_to_protein=l2p, l2p_by_layer_head=all_l2p,
        residue_salience=residue_salience, target_conditioned_bond_salience=bond_salience,
        encoder_bond_map=bond_matrix, encoder_bond_map_by_layer_head=bond_map.by_layer_head,
        encoder_knowledge_mass=1.-bond_matrix.sum(1), encoder_bond_hub=bond_hub,
        minimum_heavy_atom_distances_A=distance, crystal_contacts_4A=contacts,
        ligand_coordinates_A=ligand_coords)
    write_json(out / "mapping.json", metadata)
    report, _, _, _ = contact_scores(export, distance)
    write_json(out / "contact_agreement.json", report)
    rows = []
    for i, mapping in enumerate(metadata["residue_mapping"]):
        rows.append({**mapping, "amino_acid": metadata["sequence"][i],
            "ligand_to_protein_mean_attention": float(residue_salience[i]),
            "crystal_contact_4A": bool(contacts[i]),
            "minimum_distance_A": float(np.nanmin(distance[i])) if resolved[i] else None})
    pd.DataFrame(rows).to_csv(out / "residues.csv", index=False)
    bonds = []
    for bond in mol.GetBonds():
        i = bond.GetIdx()
        bonds.append({"display_bond_id": i+1, "rdkit_bond_index": i,
            "atom_0_index": bond.GetBeginAtomIdx(), "atom_1_index": bond.GetEndAtomIdx(),
            "ccd_atom_0": metadata["atom_names_in_smiles_order"][bond.GetBeginAtomIdx()],
            "ccd_atom_1": metadata["atom_names_in_smiles_order"][bond.GetEndAtomIdx()],
            "bond_type": str(bond.GetBondType()), "target_conditioned_attention": float(bond_salience[i]),
            "encoder_hub_score": float(bond_hub[i])})
    pd.DataFrame(bonds).to_csv(out / "bonds.csv", index=False)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(ligand_coords):
        conformer.SetAtomPosition(i, xyz.tolist())
    crystal_mol = Chem.Mol(mol)
    crystal_mol.AddConformer(conformer)
    with Chem.SDWriter(str(out / "P4N_crystal.sdf")) as writer:
        writer.write(crystal_mol)
    rdDepictor.Compute2DCoords(mol)
    epoch = int(payload["epoch"])+1
    manifest = {"created_at": timestamp(), "kind": "preliminary-attention-sample-v1",
        "checkpoint_source": str(source.resolve()), "checkpoint_snapshot": str(frozen.resolve()),
        "checkpoint_sha256": before, "epoch": epoch, "validation_mse": float(payload["best"]),
        "selection": "lowest currently recorded Davis BINDRA single-fold validation MSE; illustrative only",
        "selection_candidates": candidates, "final_benchmark_model_selected": False,
        "endpoint": "Kd", "prediction_scale": "pKd", "predicted_pKd": prediction,
        "protein_cache": cache_root, "protein_encoder": features.encoder_metadata.to_dict(),
        "input": "deposited FAK1 construct from 6YOJ; P4N CCD stereochemical SMILES",
        "sequence_length": len(metadata["sequence"]), "resolved_residues": int(resolved.sum()),
        "ligand_heavy_atoms": mol.GetNumAtoms(), "ligand_bonds": mol.GetNumBonds(),
        "aggregation": "last layer, mean heads; physical mass not renormalized",
        "residue_salience": "mean ligand-to-protein attention over physical bond tokens",
        "target_bond_salience": "mean protein-to-ligand attention over resolved construct residues",
        "encoder_bond_map": "ligand-only internal attention; independent of FAK1 input",
        "encoder_last_layer_distance_bias_r2": bond_map.distance_r2_by_layer[-1],
        "script_sha256": sha256(Path(__file__)),
        "crystal_contact_definition": "minimum residue/ligand heavy-atom distance <=4 A",
        "use": "exploratory sample; excluded from benchmark and reserved-panel result aggregates",
        "interpretation": "attention outputs and structural agreement do not establish a physical mechanism"}
    write_json(out / "sample.json", manifest)
    print(json.dumps({"out": str(out), "epoch": epoch, "predicted_pKd": prediction,
                      "validation_mse": payload["best"], "p2l_max": float(p2l.max()),
                      "contact_residue_ap_4A": report["4.0"]["residue_ap"]}, indent=2), flush=True)
    make_figures(out, mol, metadata, manifest, p2l, residue_salience, bond_salience,
                 bond_matrix, bond_hub, resolved, contacts, profile_scale=args.profile_scale)


def make_figures(out, mol, metadata, manifest, p2l, salience, bond_salience, bond_matrix,
                 bond_hub, resolved, contacts, *, profile_scale="minmax", ibam_only=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    style()
    sources = [out / name for name in ("sample.json", "mapping.json", "sample_matrices.npz", "bonds.csv")]
    n = len(salience)
    low, high = float(salience.min()), float(salience.max())
    span = high-low
    plotted = (salience-low)/span if profile_scale == "minmax" and span > 0 else salience.copy()
    uniform = ((1/n)-low)/span if profile_scale == "minmax" and span > 0 else 1/n
    scaled = profile_scale == "minmax" and span > 0
    display_path = out / ("display_"+profile_scale+".json")
    write_json(display_path, {"scope": "all deposited construct residues, including unresolved positions",
        "transform": "(attention - minimum)/(maximum - minimum)" if scaled else "identity",
        "raw_minimum": low, "raw_maximum": high,
        "raw_weights_file": str(out / "sample_matrices.npz"),
        "contact_markers": "binary crystal contacts; points use the corresponding attention height",
        "detail_upper_limit": "95th percentile of the same globally scaled profile; larger values explicitly marked",
        "plot_script_sha256": sha256(Path(__file__))})
    sources.append(display_path)
    x = np.arange(n)
    mappings = metadata["residue_mapping"]
    def label(i):
        m = mappings[int(i)]
        number = m["auth_seq_id"] if m["resolved"] else m["pdb_seq_num"]
        insertion = m["insertion_code"] if m["insertion_code"] not in (".", "?") else ""
        return number + insertion
    ticks = np.arange(12, n, 20)
    descriptor = f"Davis tuning checkpoint | epoch {manifest['epoch']} | validation MSE {manifest['validation_mse']:.4f}"
    fig = plt.figure(figsize=(12, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 2.6), width_ratios=(2.2, 1.25),
                          left=.075, right=.965, bottom=.16, top=.83, hspace=.30, wspace=.30)
    profile = fig.add_subplot(grid[0, :])
    profile.fill_between(x, plotted, color="#0072B2", alpha=.8, linewidth=.5)
    profile.axhline(uniform, color="#777777", linestyle="--", linewidth=.7, label="Uniform reference")
    rug = -.045 if scaled else -.0005
    profile.scatter(x[contacts], np.full(contacts.sum(), rug), marker="|", s=100,
                    color="#D55E00", linewidths=1.8, label="Crystal contact <=4 Å")
    profile.scatter(x[contacts], plotted[contacts], color="#D55E00", s=17, zorder=5,
                    edgecolors="white", linewidths=.35)
    for i in np.flatnonzero(~resolved):
        profile.axvspan(i-.5, i+.5, color="#eeeeee", linewidth=0, zorder=-1)
    top = np.argsort(salience[resolved])[-4:]
    indices = np.flatnonzero(resolved)[top]
    for i in indices:
        profile.annotate(metadata["sequence"][i]+label(i), (i, plotted[i]),
            xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    profile.set(xlim=(-.5, n-.5), ylim=(-.08, 1.2) if scaled else (-.001, salience.max()*1.36),
                ylabel="Min–max attention\n(0–1)" if scaled else "Mean bond-to-residue\nattention weight",
                title="A   Ligand-to-protein residue salience"+(" | global min–max scale" if scaled else ""))
    if scaled:
        profile.set_yticks([0, .25, .5, .75, 1.])
    profile.set_xticks(ticks, [label(i) for i in ticks])
    profile.legend(loc="upper right", frameon=False, fontsize=8)
    heat = fig.add_subplot(grid[1, 0])
    image = heat.imshow(p2l.T, origin="upper", aspect="auto", interpolation="nearest", cmap="viridis", vmin=0.)
    heat.set_xticks(ticks, [label(i) for i in ticks])
    heat.set_yticks(np.arange(0, p2l.shape[1], 3), np.arange(1, p2l.shape[1]+1, 3))
    heat.set(xlabel="FAK1 PDB residue number (chain A; missing residues retained)",
             ylabel="P4N bond ID", title="B   Native residue-to-bond iBAM")
    fig.colorbar(image, ax=heat, fraction=.025, pad=.025, label="Attention weight")
    drawing = fig.add_subplot(grid[1, 1])
    drawing.imshow(molecule_drawing(mol, bond_salience), interpolation="lanczos")
    drawing.axis("off")
    drawing.set_title("C   FAK1-conditioned P4N bond attention", fontsize=9)
    sm = plt.cm.ScalarMappable(norm=Normalize(0., float(bond_salience.max())), cmap="viridis")
    fig.colorbar(sm, ax=drawing, orientation="horizontal", fraction=.065, pad=.025,
                 label="Mean residue-to-bond attention")
    fig.suptitle("BINDRA | FAK1 (PTK2) + P4N", x=.075, y=.955, ha="left", fontsize=17, fontweight="bold")
    fig.text(.075, .91, f"PDB 6YOJ, {metadata['resolution']:.2f} Å | {n} construct residues ({resolved.sum()} resolved) | "
             f"34 ligand heavy atoms, 37 bonds", fontsize=10)
    fig.text(.075, .875, descriptor+f" | predicted pKd {manifest['predicted_pKd']:.2f}", fontsize=9, color="#555555")
    fig.text(.075, .085, ("Profile min–max scaled over all 282 residues; heatmap keeps raw weights. " if scaled else "Last layer, mean over heads. ")+
             "Bond IDs match bonds.csv. Gray regions lack crystal coordinates.", fontsize=8)
    fig.text(.075, .055, "Knowledge-token attention is retained in numeric exports and excluded from physical bond displays; "
             "physical weights are not renormalized.", fontsize=8)
    fig.text(.075, .025, "Preliminary attention example. Crystal contacts describe geometry; attention does not establish a binding mechanism.",
             fontsize=8, color="#555555")
    stem = "FAK1_P4N_iBAM_minmax" if scaled else "FAK1_P4N_iBAM"
    save(fig, out / stem, sources, "Exploratory FAK1/P4N iBAM; profile display scaling documented in the display sidecar.")
    if scaled:
        detail_limit = max(float(np.percentile(plotted, 95)), np.finfo(float).eps)
        fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
        fig.subplots_adjust(left=.085, right=.965, top=.82, bottom=.20, hspace=.38)
        for ax, limit in zip(axes, (1., detail_limit)):
            ax.fill_between(x, np.minimum(plotted, limit), color="#0072B2", alpha=.75, linewidth=.5)
            ax.axhline(uniform, color="#777777", linestyle="--", linewidth=.7)
            ax.scatter(x[contacts], plotted[contacts], s=22, color="#D55E00", zorder=5,
                       edgecolors="white", linewidths=.4)
            ax.scatter(x[contacts], np.full(contacts.sum(), -.06*limit), marker="|",
                       s=100, color="#D55E00", linewidths=1.8)
            for i in np.flatnonzero(~resolved):
                ax.axvspan(i-.5, i+.5, color="#eeeeee", linewidth=0, zorder=-1)
            clipped = plotted > limit
            ax.scatter(x[clipped], np.full(clipped.sum(), limit), marker="^", s=26,
                       color="#0072B2", zorder=6)
            clipped_contacts = clipped & contacts
            ax.scatter(x[clipped_contacts], np.full(clipped_contacts.sum(), limit), marker="^",
                       s=26, color="#D55E00", zorder=7)
            ax.set(xlim=(-.5, n-.5), ylim=(-.10*limit, 1.12*limit), ylabel="Min–max attention (0–1)")
        axes[0].set_title("A   Full attention range; orange points and ticks identify crystal-contact residues", loc="left")
        axes[0].set_yticks([0, .25, .5, .75, 1.])
        axes[1].set_title(f"B   Detail: 0–{detail_limit:.4f} (95th percentile); triangles mark {int((plotted>detail_limit).sum())} values above this scale", loc="left")
        axes[1].set_xticks(ticks, [label(i) for i in ticks])
        axes[1].set_xlabel("FAK1 PDB residue number (chain A)")
        fig.suptitle("FAK1 + P4N | attention at crystal-contact residues", x=.085, y=.955,
                     ha="left", fontsize=16, fontweight="bold")
        fig.text(.085, .885, descriptor+" | PDB 6YOJ | crystal contacts <=4 Å", fontsize=9, color="#555555")
        fig.text(.085, .09, "Both panels use the same global min–max transform. Panel B zooms the vertical axis; it does not rescale contact residues separately.", fontsize=8)
        fig.text(.085, .05, "Dashed line: transformed uniform reference. Gray: unresolved residues. Original weights and structural distances remain in numeric exports.", fontsize=8)
        save(fig, out / "FAK1_P4N_contact_attention_detail", sources,
             "Same globally min–max-scaled residue attention in full-range and explicitly clipped 95th-percentile detail views; crystal contacts highlighted.")
    if ibam_only:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.08, right=.96, top=.77, bottom=.24, wspace=.28)
    image = axes[0].imshow(bond_matrix, cmap="viridis", vmin=0., interpolation="nearest")
    bt = np.arange(0, len(bond_hub), 4)
    axes[0].set_xticks(bt, bt+1)
    axes[0].set_yticks(bt, bt+1)
    axes[0].set(xlabel="Source bond ID", ylabel="Receiving bond ID", title="A   Internal bond-to-bond attention")
    fig.colorbar(image, ax=axes[0], fraction=.045, pad=.03, label="Attention weight")
    axes[1].imshow(molecule_drawing(mol, bond_hub), interpolation="lanczos")
    axes[1].axis("off")
    axes[1].set_title("B   P4N source-bond contribution")
    sm = plt.cm.ScalarMappable(norm=Normalize(0., float(bond_hub.max())), cmap="viridis")
    fig.colorbar(sm, ax=axes[1], orientation="horizontal", fraction=.07, pad=.03,
                label="Summed incoming source-bond attention")
    fig.suptitle("BINDRA | P4N bond map", x=.08, y=.95, ha="left", fontsize=17, fontweight="bold")
    fig.text(.08, .89, descriptor, fontsize=9, color="#555555")
    fig.text(.08, .83, "Ligand-encoder attention; this internal map is independent of the FAK1 input.", fontsize=9)
    fig.text(.08, .085, f"Last layer, mean over heads. Knowledge-node mass retained in exports. "
             f"Distance-bias control R² = {manifest['encoder_last_layer_distance_bias_r2']:.3f}.", fontsize=8)
    fig.text(.08, .035, "Bond colors show representation flow. They do not measure bond strength, reactivity, or protein contacts.",
             fontsize=8, color="#555555")
    save(fig, out / "P4N_encoder_bond_map", sources, "Ligand-only learned bond attention, distinct from target-conditioned cross-attention.")
    standalone_depiction(mol, bond_salience, out / "P4N_FAK1_conditioned_bonds")
    standalone_depiction(mol, bond_hub, out / "P4N_encoder_hub_bonds")
    write_json(out / "depiction_sources.json", {"dpi": 600, "sources": [
        {"path": str(p), "sha256": sha256(p)} for p in sources], "bond_id_indexing": "one-based display IDs"})


if __name__ == "__main__":
    main()
