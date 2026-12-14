"""Executable, resumable explanation extension of the frozen crystal panel.

This study does not train or replace an affinity model. It copies each fixed
Davis member's downstream modules into the research E forward implementation,
checks the complete dedicated-score path against the original FP32 forward,
and attributes all adapted predictor branches. Original attention exports and
historical BF16 predictions remain authoritative and are never rewritten.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from bindra.manuscript.artifacts import sha256, timestamp, write_json
from bindra.manuscript.followup_explanations import (
    MapCoordinates, adapted_attribution_inputs, compare_swap_maps, gradient_x_input,
    integrated_gradients, matched_perturbations, project_physical_tokens_to_atoms,
)
from bindra.manuscript.followup_models import CachedFeatures, FollowupModel, FollowupModelConfig

DEFAULT_PREDECESSOR = Path("runs/manuscript/20261017/ensemble-case-studies")
SCHEMA = "bindra-frozen-panel-followup-explanations-v1"


@dataclass(frozen=True)
class ExplanationPolicy:
    step_counts: tuple[int, ...] = (32, 64, 128)
    quadrature_chunk: int = 8
    completeness_absolute_pKd: float = 0.01
    completeness_relative: float = 0.05
    fractions: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
    random_controls: int = 10
    seed: int = 20261001
    fp32_forward_atol: float = 1e-6
    historical_bf16_max_difference_pKd: float = 0.1

    def __post_init__(self):
        object.__setattr__(self, "step_counts", tuple(self.step_counts))
        object.__setattr__(self, "fractions", tuple(self.fractions))
        if (not self.step_counts or list(self.step_counts) != sorted(set(self.step_counts))
                or any(not isinstance(x, int) or x < 1 for x in self.step_counts)):
            raise ValueError("IG step counts must be increasing unique positive integers")
        if self.quadrature_chunk < 1 or self.random_controls < 1:
            raise ValueError("positive chunk size and random-control count required")
        if not self.fractions or any(not 0 < fraction <= 1 for fraction in self.fractions):
            raise ValueError("perturbation fractions must lie in (0,1]")
        if any(value < 0 for value in (self.completeness_absolute_pKd, self.completeness_relative,
                                       self.fp32_forward_atol, self.historical_bf16_max_difference_pKd)):
            raise ValueError("numerical audit tolerances must be nonnegative")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _immutable(path, value):
    value = json.loads(json.dumps(value))
    if Path(path).exists() and _read(path) != value:
        raise ValueError(f"frozen explanation identity changed: {path}; use a new study version")
    if not Path(path).exists():
        write_json(path, value)
    return value


def _array(value):
    return value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def downstream_from_member(member_model) -> tuple[FollowupModel, dict]:
    """Strictly copy only the trained, dedicated Davis prediction path.

    The upstream member-specific protein final block and LiGhT encoder remain
    in the original session. Unused Kd/Ki/IC50 heads are never loaded or scored.
    Every key of the E downstream model must come from the trained member.
    """
    old = member_model.backbone.config
    if (not old.film_conditioning or not old.attention_pooling or not old.split_graph_readout
            or old.assay_conditioning or old.adapter_bottleneck is not None or old.protein_layers != 1):
        raise ValueError("unsupported historical downstream configuration")
    cfg = FollowupModelConfig(arm="E", label_scale="pKd", protein_dim=old.protein_dim,
        ligand_dim=old.ligand.token_dim, graph_components=old.ligand.graph_components,
        model_dim=old.model_dim, cross_attention_layers=old.cross_attention_layers,
        cross_attention_heads=old.cross_attention_heads, feedforward_multiplier=old.feedforward_multiplier,
        pool_heads=old.pool_heads, film_bottleneck=old.film_bottleneck,
        score_hidden=member_model.score[0].out_features, dropout=old.dropout)
    with torch.random.fork_rng(devices=[]):
        downstream = FollowupModel(cfg)
    source = member_model.state_dict()
    translated, mapping = {}, {}
    for name in downstream.state_dict():
        source_name = name if name.startswith("score.") else f"backbone.{name}"
        if source_name not in source:
            raise ValueError(f"trained downstream parameter absent: {source_name}")
        translated[name] = source[source_name].detach().cpu()
        mapping[name] = source_name
    downstream.load_state_dict(translated, strict=True)
    downstream.eval().requires_grad_(False)
    for name, value in downstream.state_dict().items():
        if not torch.equal(value.cpu(), translated[name]):
            raise ValueError(f"downstream copy changed trained parameter: {name}")
    return downstream, {"config": cfg.to_dict(), "parameter_mapping": mapping,
                        "all_destination_keys_copied": True, "unused_legacy_heads_loaded": False,
                        "member_specific_upstream_retained_in_original_session": True}


def _mapping(session, smiles):
    from bindra.encoders.ligand_kpgt import _token_types
    from rdkit import Chem
    graph = session._parts[smiles].graph
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or graph.num_atoms != molecule.GetNumAtoms():
        raise ValueError("ligand graph and original SMILES atom counts disagree")
    kinds = [str(kind) for kind in _token_types(graph)]
    mappings, bonds = [], []
    for kind, atoms in zip(kinds, graph.triplet_to_atoms):
        atom_ids = tuple(int(atom) for atom in atoms)
        if kind == "bond":
            if len(atom_ids) != 2:
                raise ValueError("bond token is not an atom pair")
            bond = molecule.GetBondBetweenAtoms(*atom_ids)
            if bond is None:
                raise ValueError("bond token mapping is not a bond in original SMILES coordinates")
            bonds.append(bond.GetIdx())
            mappings.append(atom_ids)
        elif kind == "atom":
            if len(atom_ids) != 1 or molecule.GetAtomWithIdx(atom_ids[0]).GetDegree() != 0:
                raise ValueError("isolated atom token mapping is invalid")
            mappings.append(atom_ids)
            bonds.append(None)
        else:
            if atom_ids:
                raise ValueError("nonphysical token carries physical atom indices")
            mappings.append(None)
            bonds.append(None)
    if sum(kind == "bond" for kind in kinds) != molecule.GetNumBonds():
        raise ValueError("physical token/bond count mismatch")
    return {"token_kinds": kinds, "token_atoms": mappings, "original_smiles_bond_indices": bonds,
            "num_atoms": graph.num_atoms,
            "chemical_identity": Chem.MolToSmiles(molecule, isomericSmiles=True, canonical=True),
            "atom_symbols": [atom.GetSymbol() for atom in molecule.GetAtoms()]}


def _member_features(session, index, metadata):
    model = session._model(index)
    protein, protein_mask = session._protein(index, metadata["sequence"])
    graph = session._graphs([metadata["smiles"]])
    device_type = protein.device.type
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
        # This is the actual old model, including its trained ligand encoder.
        old = model.backbone(protein.float(), protein_mask, graph, need_attention=True)
        old_score = model.score(old.pair_representation).flatten()
    encoded = old.ligand_tokens
    if encoded is None:
        raise ValueError("original model did not return ligand token features")
    cached = CachedFeatures(protein.float(), protein_mask, encoded.tokens.float(), encoded.token_mask,
                            encoded.physical, encoded.graph_states.float())
    mapping = _mapping(session, metadata["smiles"])
    if len(mapping["token_kinds"]) != int(encoded.token_mask[0].sum()):
        raise ValueError("token coordinate mapping differs from actual encoder tokens")
    return cached, old_score.detach(), old, mapping


def _attention_maps(output, cached, mapping):
    fusion = output.fusion
    if fusion is None or not fusion.p2l_attention or not fusion.l2p_attention:
        raise ValueError("both cross-attention directions are required")
    p, l = cached.protein_mask[0], cached.ligand_mask[0]
    p2l_heads = torch.stack([layer[0][:, p][:, :, l] for layer in fusion.p2l_attention])
    l2p_heads = torch.stack([layer[0][:, l][:, :, p] for layer in fusion.l2p_attention])
    p2l, l2p = p2l_heads[-1].mean(0), l2p_heads[-1].mean(0)
    physical = torch.tensor([kind in {"atom", "bond"} for kind in mapping["token_kinds"]], device=p2l.device)
    if not physical.any():
        raise ValueError("ligand has no physical tokens")
    atom_mean = project_physical_tokens_to_atoms(p2l.mean(0), mapping["token_atoms"],
                                                mapping["token_kinds"], n_atoms=mapping["num_atoms"])
    return {"residue_l2p_physical_mean": _array(l2p[physical].mean(0)),
            "atom_p2l_residue_mean": _array(atom_mean.atom_scores),
            "p2l_by_layer_head": _array(p2l_heads), "l2p_by_layer_head": _array(l2p_heads),
            "nonphysical_p2l_mass": _array(p2l[:, ~physical].sum(-1)),
            "nonphysical_p2l_mean": _array(atom_mean.unassigned_token_scores),
            "ligand_knowledge_l2p_rows": _array(l2p[~physical])}


def _qc(result, policy):
    absolute = float(result.completeness_error.abs().max())
    relative = float(result.relative_completeness_error.max())
    # Absolute tolerance handles nearly zero score differences; relative
    # tolerance handles large changes. Both values are always exported.
    passed = absolute <= policy.completeness_absolute_pKd or relative <= policy.completeness_relative
    return {"steps": result.steps, "absolute_completeness_error_pKd": absolute,
            "relative_completeness_error": relative, "passed": passed,
            "baseline_prediction_pKd": result.baseline_scores.tolist(),
            "input_prediction_pKd": result.input_scores.tolist(),
            "prediction_difference_pKd": result.score_difference.tolist(),
            "signed_attribution_sum_pKd": result.attribution_sum.tolist()}


def _write_attributions(directory, result, gx, metadata, mapping, distance, attention):
    rows, token_rows, atom_rows, global_rows = [], [], [], []
    protein_signed = result.signed["protein"].sum(-1)[0].numpy()
    protein_absolute = result.absolute["protein"].sum(-1)[0].numpy()
    gx_signed = gx["protein"].sum(-1)[0].numpy()
    gx_absolute = gx["protein"].abs().sum(-1)[0].numpy()
    residue_meta = {int(r["sequence_index"]): r for r in metadata["residue_mapping"]}
    if len(protein_signed) != len(metadata["sequence"]) or distance.shape != (len(protein_signed), mapping["num_atoms"]):
        raise ValueError("attribution/construct/crystal distance coordinates disagree")
    for i, amino_acid in enumerate(metadata["sequence"]):
        residue = residue_meta[i]
        observed = bool(np.isfinite(distance[i]).all())
        rows.append({"sequence_index": i, "amino_acid": amino_acid,
            "author_chain": metadata["protein_author_chain"], "author_residue": residue["auth_seq_id"],
            "pdb_seq_num": residue["pdb_seq_num"], "insertion_code": residue["insertion_code"],
            "resolved": observed, "deposited_residue": residue["deposited_residue"],
            "observed_residue_names": "|".join(residue["observed_residue_names"]),
            "IG_signed_pKd": float(protein_signed[i]), "IG_absolute_pKd": float(protein_absolute[i]),
            "gradient_x_input_signed_pKd": float(gx_signed[i]),
            "gradient_x_input_absolute_pKd": float(gx_absolute[i]),
            "ligand_to_protein_attention": float(attention["residue_l2p_physical_mean"][i]),
            "crystal_contact_4A": bool((distance[i] <= 4).any()) if observed else None})
    token_ig = result.signed["ligand"].sum(-1)[0]
    token_ig_absolute = result.absolute["ligand"].sum(-1)[0]
    token_gx = gx["ligand"].sum(-1)[0]
    token_gx_absolute = gx["ligand"].abs().sum(-1)[0]
    projections = {}
    for key, scores in [("IG_signed_pKd", token_ig), ("IG_absolute_pKd", token_ig_absolute),
                        ("gradient_x_input_signed_pKd", token_gx), ("gradient_x_input_absolute_pKd", token_gx_absolute)]:
        projections[key] = project_physical_tokens_to_atoms(scores, mapping["token_atoms"],
                           mapping["token_kinds"], n_atoms=mapping["num_atoms"])
    for i, kind in enumerate(mapping["token_kinds"]):
        token_rows.append({"token_index": i, "token_kind": kind,
            "mapped_original_smiles_atoms": json.dumps(mapping["token_atoms"][i]),
            "original_smiles_bond_index": mapping["original_smiles_bond_indices"][i],
            "IG_signed_pKd": float(token_ig[i]), "IG_absolute_pKd": float(token_ig_absolute[i]),
            "gradient_x_input_signed_pKd": float(token_gx[i]),
            "gradient_x_input_absolute_pKd": float(token_gx_absolute[i]),
            "assigned_to_atoms": kind in {"bond", "atom"}})
    atom_names = metadata["atom_names_in_smiles_order"]
    if len(atom_names) != mapping["num_atoms"] or len(set(atom_names)) != len(atom_names):
        raise ValueError("PDB atom-name and original SMILES mapping mismatch")
    for i, atom_name in enumerate(atom_names):
        atom_rows.append({"original_smiles_atom_index": i, "PDB_atom_name": atom_name,
            "element": mapping["atom_symbols"][i],
            **{key: float(projection.atom_scores[i]) for key, projection in projections.items()},
            "protein_to_ligand_attention_residue_mean": float(attention["atom_p2l_residue_mean"][i])})
    for branch in result.signed:
        if branch in {"protein", "ligand"}:
            continue
        for i, (signed, absolute, gradient) in enumerate(zip(result.signed[branch][0], result.absolute[branch][0], gx[branch][0])):
            global_rows.append({"branch": branch, "feature_index": i, "kind": result.branch_kinds[branch],
                "IG_signed_pKd": float(signed), "IG_absolute_pKd": float(absolute),
                "gradient_x_input_signed_pKd": float(gradient), "gradient_x_input_absolute_pKd": float(abs(gradient)),
                "assigned_to_atoms": False})
    for name, frame in [("residue_attributions", rows), ("token_attributions", token_rows),
                        ("atom_attributions", atom_rows), ("global_attributions", global_rows)]:
        pd.DataFrame(frame).to_csv(directory/f"{name}.csv", index=False)
    _npz(directory/"physical_atom_projections.npz", **{
        f"{key}_{part}": _array(getattr(projection, part))
        for key, projection in projections.items() for part in ("atom_scores", "unassigned_token_scores")})
    return {"n_residues": len(rows), "n_ligand_tokens": len(token_rows), "n_atoms": len(atom_rows),
            "nonphysical_token_IG_signed_sum_pKd": float(projections["IG_signed_pKd"].unassigned_token_scores.sum()),
            "global_branch_IG_signed_sum_pKd": {name: float(value[0]) for name, value in result.branch_signed_totals.items()
                                               if name not in {"protein", "ligand"}},
            "projection": "equal bond-to-atom split; global/knowledge scores never assigned to atoms"}


def _completed(directory, contract_sha256):
    marker = Path(directory)/"complete.json"
    if not marker.exists():
        return None
    complete = _read(marker)
    if complete["contract_sha256"] != contract_sha256:
        raise ValueError("completed explanation case has a different immutable contract")
    for relative, digest in complete["artifacts"].items():
        path = Path(directory)/relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"completed explanation artifact changed or missing: {path}")
    return _read(Path(directory)/complete["report"])


def execute_case(session, index, downstream, metadata, donor_metadata, distance, destination,
                 *, identity, frozen_prediction, policy=ExplanationPolicy(), progress=None):
    """Compute one member/case; complete markers verify every saved artifact.

    Interrupted attempts remain in separate subdirectories. Numerical IG
    failures are exported as QC findings, not silently omitted or repaired.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    contract = {"identity": identity, "mapping": _digest(metadata), "donor": _digest(donor_metadata),
                "policy": asdict(policy), "historical_prediction_pKd": float(frozen_prediction)}
    contract_sha = _digest(contract)
    prior = _completed(destination, contract_sha)
    if prior is not None:
        return prior
    attempt = destination/f"attempt-{time.time_ns()}"
    attempt.mkdir()
    write_json(attempt/"contract.json", contract)
    def notify(phase, **details):
        update = {"phase": phase, **details, "updated_at": timestamp()}
        write_json(attempt/"progress.json", update)
        if progress is not None:
            progress(update)
    notify("FP32_forward_audit")
    started = time.perf_counter()
    cached, old_score, old_out, mapping = _member_features(session, index, metadata)
    downstream = downstream.to(cached.protein_features.device)
    with torch.no_grad(), torch.autocast(device_type=cached.protein_features.device.type, enabled=False):
        new_out = downstream(cached, need_attention=True)
    old_prediction, prediction = float(old_score[0]), float(new_out.values[0])
    difference = abs(old_prediction - prediction)
    historical_difference = abs(old_prediction - frozen_prediction)
    parity = {"actual_original_FP32_prediction_pKd": old_prediction,
              "bridged_FP32_prediction_pKd": prediction, "FP32_forward_difference_pKd": difference,
              "historical_BF16_prediction_pKd": float(frozen_prediction),
              "FP32_to_historical_BF16_difference_pKd": historical_difference,
              "FP32_forward_passed": difference <= policy.fp32_forward_atol,
              "historical_BF16_engineering_bound_passed": historical_difference <= policy.historical_bf16_max_difference_pKd,
              "historical_bitwise_reproduction_claimed": False,
              "precision": "FP32 downstream; original member-specific upstream cache precision retained"}
    write_json(attempt/"forward_audit.json", parity)
    if not parity["FP32_forward_passed"] or not parity["historical_BF16_engineering_bound_passed"]:
        raise ValueError(f"historical/bridged prediction audit failed: {parity}")
    torch.testing.assert_close(new_out.pair_representation, old_out.pair_representation,
                               atol=policy.fp32_forward_atol, rtol=0)
    bundle = adapted_attribution_inputs(downstream, cached)
    qc, result = [], None
    for steps in policy.step_counts:
        notify("integrated_gradients", integration_steps=steps, completed_resolutions=qc)
        result = integrated_gradients(bundle.predictor, bundle.inputs, masks=bundle.masks,
            branch_kinds=bundle.branch_kinds, steps=steps, chunk_size=policy.quadrature_chunk)
        qc.append(_qc(result, policy))
        _npz(attempt/f"integrated_gradients_steps_{steps}.npz",
             **{f"{name}_{kind}": _array(value) for kind, collection in
                [("signed", result.signed), ("absolute", result.absolute)] for name, value in collection.items()},
             input_scores=_array(result.input_scores), baseline_scores=_array(result.baseline_scores),
             attribution_sum=_array(result.attribution_sum), completeness_error=_array(result.completeness_error))
        if qc[-1]["passed"]:
            break
    if result is None:
        raise ValueError("at least one IG quadrature resolution required")
    gx = gradient_x_input(bundle.predictor, bundle.inputs, masks=bundle.masks)
    _npz(attempt/"gradient_x_input.npz", **{name: _array(value) for name, value in gx.items()})
    attention = _attention_maps(new_out, cached, mapping)
    _npz(attempt/"native_attention.npz", **attention)
    mapping_report = _write_attributions(attempt, result, gx, metadata, mapping, distance, attention)
    write_json(attempt/"token_coordinate_mapping.json", mapping)
    write_json(attempt/"PDB_coordinate_mapping.json", metadata)
    write_json(attempt/"completeness.json", {"attempts": qc, "selected_steps": result.steps,
        "numerically_converged": qc[-1]["passed"], "policy": asdict(policy),
        "baseline": "zero adapted features; padding fixed; not a physical unbound state",
        "boundary": bundle.boundary,
        "interpretation": "IG is conditional on a feature baseline and the adapted-input boundary"})
    perturbations = []
    for name, attribution in [("integrated_gradients", result), ("gradient_x_input", gx)]:
        notify("feature_perturbations", attribution_method=name, random_controls=policy.random_controls)
        records = matched_perturbations(bundle.predictor, bundle.inputs, attribution, masks=bundle.masks,
            fractions=policy.fractions, random_repeats=policy.random_controls, seed=policy.seed,
            label_scale=bundle.label_scale)
        for record in records:
            record["attribution_method"] = name
        perturbations.extend(records)
    pd.DataFrame(perturbations).to_parquet(attempt/"feature_perturbations.parquet", index=False)
    pd.DataFrame(perturbations).assign(selected_indices=lambda f: f.selected_indices.map(json.dumps)).to_csv(
        attempt/"feature_perturbations.csv", index=False)
    swaps = {}
    reference_residues = MapCoordinates("protein_residue", hashlib.sha256(metadata["sequence"].encode()).hexdigest(),
                                       tuple(str(i) for i in range(len(metadata["sequence"]))))
    reference_atoms = MapCoordinates("ligand_atom", hashlib.sha256(mapping["chemical_identity"].encode()).hexdigest(),
                                    tuple(metadata["atom_names_in_smiles_order"]))
    for kind in ("ligand", "target"):
        notify("swap_map_control", swap_kind=kind)
        alternate = dict(metadata)
        alternate["smiles" if kind == "ligand" else "sequence"] = donor_metadata["smiles" if kind == "ligand" else "sequence"]
        swapped_cached, _, _, swapped_mapping = _member_features(session, index, alternate)
        with torch.no_grad():
            swapped_out = downstream(swapped_cached, need_attention=True)
        swapped_attention = _attention_maps(swapped_out, swapped_cached, swapped_mapping)
        _npz(attempt/f"{kind}_swap_attention.npz", **swapped_attention)
        if kind == "ligand":
            comparison = compare_swap_maps(attention["residue_l2p_physical_mean"],
                swapped_attention["residue_l2p_physical_mean"], reference_residues, reference_residues, swap_kind="ligand")
        else:
            if mapping != swapped_mapping:
                raise ValueError("same-ligand target swap changed chemical/atom coordinates")
            comparison = compare_swap_maps(attention["atom_p2l_residue_mean"],
                swapped_attention["atom_p2l_residue_mean"], reference_atoms, reference_atoms, swap_kind="target")
            comparison["target_independent_ligand_tokens_identical"] = bool(torch.equal(
                cached.ligand_tokens, swapped_cached.ligand_tokens))
            comparison["target_independent_global_graph_states_identical"] = bool(torch.equal(
                cached.graph_states, swapped_cached.graph_states))
        swaps[kind] = {"comparison": comparison, "prediction_pKd": float(swapped_out.values[0]),
                       "prediction_change_pKd": float(swapped_out.values[0]) - prediction,
                       "donor_source": {"pdb_id": donor_metadata["pdb_id"], "component": donor_metadata["component"]},
                       "seed_information": "unmeasured computational control; no negative affinity label"}
    write_json(attempt/"swap_map_controls.json", swaps)
    report = {"identity": identity, "pdb_id": metadata["pdb_id"], "component": metadata["component"],
        "prediction_pKd": prediction, "forward_audit": parity, "IG_attempts": qc,
        "tensor_shapes": {"adapted_branches": {name: list(value.shape) for name, value in bundle.inputs.items()},
            "raw_protein": list(cached.protein_features.shape), "raw_ligand_tokens": list(cached.ligand_tokens.shape),
            "raw_global_graph": list(cached.graph_states.shape),
            "p2l_by_layer_head": list(attention["p2l_by_layer_head"].shape),
            "l2p_by_layer_head": list(attention["l2p_by_layer_head"].shape)},
        "IG_numerically_converged": qc[-1]["passed"], "mapping": mapping_report,
        "n_perturbation_rows": len(perturbations), "swap_controls": swaps,
        "elapsed_seconds": time.perf_counter() - started,
        "original_predictions_and_exports_modified": False,
        "interpretation": "structural agreement, learned-model sensitivity and physical mechanism are distinct; feature interventions may be OOD"}
    write_json(attempt/"report.json", report)
    notify("complete", IG_numerically_converged=qc[-1]["passed"])
    files = {str(path.relative_to(destination)): sha256(path) for path in attempt.iterdir() if path.is_file()}
    write_json(destination/"complete.json", {"contract_sha256": contract_sha, "completed_at": timestamp(),
        "artifacts": files, "report": str((attempt/"report.json").relative_to(destination))})
    return report


def _panel(predecessor):
    prepared = _read(predecessor/"structures/prepared.json")
    previous = _read(predecessor/"structures/summary.json")
    cases = sorted(prepared["complexes"], key=lambda row: row["folder"])
    expected = {(row["pdb_id"], row["component"]) for row in cases}
    actual = {(row["pdb_id"], row["component"]) for row in previous["results"]}
    if (len(cases) != 30 or len(expected) != 30 or len({row["folder"] for row in cases}) != 30
            or len({row["target"] for row in cases}) != 10 or expected != actual):
        raise ValueError("follow-up must extend the unchanged completed 30-complex/10-group panel")
    return cases, previous


def _donors(cases, metadata):
    from rdkit import Chem
    identities = {key: Chem.MolToSmiles(Chem.MolFromSmiles(value["smiles"]), isomericSmiles=True)
                  for key, value in metadata.items()}
    result = {}
    for index, case in enumerate(cases):
        key = case["folder"]
        candidates = cases[index + 1:] + cases[:index]
        chosen = next((other for other in candidates if other["target"] != case["target"]
                       and metadata[other["folder"]]["sequence"] != metadata[key]["sequence"]
                       and identities[other["folder"]] != identities[key]), None)
        if chosen is None:
            raise ValueError("panel cannot supply a deterministic different-target/different-ligand swap donor")
        result[key] = chosen["folder"]
    return result


def run(root, device="cuda:0", *, predecessor_root=None, session=None):
    """Run all 90 member/complex explanations after predecessor computation.

    This entrypoint deliberately refuses to start a real session while the
    generator, docking, or reporting predecessor is incomplete. It never
    chooses cases or swap donors using prediction or attention agreement.
    """
    root = Path(root)
    study_path = root/"study.json"
    study = _read(study_path) if study_path.exists() else {}
    predecessor = Path(predecessor_root or study.get("predecessor", DEFAULT_PREDECESSOR))
    status = _read(predecessor/"status.json")
    if any(status.get("steps", {}).get(stage, {}).get("state") != "complete"
           for stage in ("generator", "docking", "report")):
        raise RuntimeError("explanation GPU work is queued until predecessor generator/sampling/docking/report finish")
    cases, previous = _panel(predecessor)
    metadata = {row["folder"]: _read(predecessor/"structures"/row["folder"]/"mapping.json") for row in cases}
    donors = _donors(cases, metadata)
    ensemble = _read(predecessor/"ensemble.json")
    output = root/"explanations"
    output.mkdir(parents=True, exist_ok=True)
    from bindra.manuscript import followup_explanations, followup_models
    policy = ExplanationPolicy()
    manifest = {"schema": SCHEMA, "ensemble_sha256": ensemble["sha256"], "label_scale": "pKd",
        "members": [{key: member[key] for key in ("seed", "sha256")} for member in ensemble["members"]],
        "panel_prepared_sha256": sha256(predecessor/"structures/prepared.json"),
        "original_summary_sha256": sha256(predecessor/"structures/summary.json"),
        "case_mappings": {key: sha256(predecessor/"structures"/key/"mapping.json") for key in metadata},
        "contacts": {row["folder"]: sha256(predecessor/"structures"/row["folder"]/"contacts.npz") for row in cases},
        "swap_donors": donors, "swap_selection": "cyclic frozen panel order; different target/sequence/chemical identity; no outcome selection",
        "policy": asdict(policy), "boundary": "adapted predictor branches, including all global bypasses",
        "source_sha256": {Path(path).name: sha256(path) for path in
                            (__file__, followup_explanations.__file__, followup_models.__file__)},
        "historical_test_exposure_disclosed": True, "additional_affinity_training": False}
    _immutable(output/"manifest.json", manifest)
    if session is None:
        from bindra.ensemble import BenchmarkEnsembleSession
        session = BenchmarkEnsembleSession(predecessor/"ensemble.json", device=device, cache_root=predecessor/"cache")
    if session.checksum != ensemble["sha256"]:
        raise ValueError("explanation session ensemble identity mismatch")
    session.prepare_sequences([entry["sequence"] for entry in metadata.values()])
    reference = {(r["pdb_id"], r["component"]): r for r in previous["results"]}
    rows, failures = [], []
    for member_index, member in enumerate(ensemble["members"]):
        write_json(output/"progress.json", {"state": "running", "phase": "load_member",
            "completed_member_cases": len(rows), "expected_member_cases": 90,
            "active_member": member["seed"], "failures": failures, "updated_at": timestamp()})
        model = session._model(member_index)
        downstream, mapping_audit = downstream_from_member(model)
        write_json(output/f"member-{member['seed']}-state-mapping.json", {"checkpoint_sha256": member["sha256"], **mapping_audit})
        for case in cases:
            key = case["folder"]
            identity = {"study_manifest_sha256": sha256(output/"manifest.json"),
                        "ensemble_sha256": ensemble["sha256"], "member_sha256": member["sha256"],
                        "seed": member["seed"], "case": key}
            try:
                def progress(update):
                    write_json(output/"progress.json", {"state": "running", "completed_member_cases": len(rows),
                        "expected_member_cases": 90, "failures": failures, "active_member": member["seed"],
                        "active_case": key, **update})
                with np.load(predecessor/"structures"/key/"contacts.npz") as contacts:
                    distance = contacts["distance"]
                result = execute_case(session, member_index, downstream, metadata[key], metadata[donors[key]],
                    distance, output/key/f"member-{member['seed']}", identity=identity, policy=policy,
                    frozen_prediction=reference[(case["pdb_id"], case["component"])]["member_predictions_pKd"][member_index],
                    progress=progress)
                rows.append(result)
            except (ValueError, RuntimeError, KeyError, AssertionError) as exc:
                failure = {"case": key, "seed": member["seed"], "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                write_json(output/key/f"member-{member['seed']}"/"failure.json", failure)
            write_json(output/"progress.json", {"state": "running", "completed_member_cases": len(rows),
                "expected_member_cases": 90, "failures": failures, "active_member": member["seed"],
                "active_case": key, "updated_at": timestamp()})
        downstream.cpu()
        del downstream
    summary = {"schema": SCHEMA, "ensemble_sha256": ensemble["sha256"], "complete": len(rows) == 90 and not failures,
        "completed_member_cases": len(rows), "expected_member_cases": 90, "failures": failures,
        "IG_numerical_QC_failures": sum(not row["IG_numerically_converged"] for row in rows),
        "results": rows, "completed_at": timestamp()}
    write_json(output/"summary.json", summary)
    pd.DataFrame([{"pdb_id": row["pdb_id"], "component": row["component"], "seed": row["identity"]["seed"],
        "prediction_pKd": row["prediction_pKd"], "IG_numerically_converged": row["IG_numerically_converged"],
        "IG_selected_steps": row["IG_attempts"][-1]["steps"],
        "IG_completeness_error_pKd": row["IG_attempts"][-1]["absolute_completeness_error_pKd"],
        "FP32_forward_difference_pKd": row["forward_audit"]["FP32_forward_difference_pKd"]} for row in rows]).to_csv(output/"panel_metrics.csv", index=False)
    write_json(output/"progress.json", {"state": "complete" if summary["complete"] else "incomplete",
        "completed_member_cases": len(rows), "expected_member_cases": 90, "failures": failures,
        "updated_at": timestamp()})
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.root, args.device)
    if not result["complete"]:
        raise SystemExit("explanation panel has incomplete member/cases; inspect summary.json")
