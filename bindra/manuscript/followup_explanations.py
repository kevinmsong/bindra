"""Predictor-wide attribution for the controlled BINDRA follow-up.

The callable takes a dictionary of floating-point, batch-first tensors and
returns one score per example. It must be deterministic, in evaluation mode,
FP32, and independent across examples. Masks and other fixed metadata belong
in its closure. Include *every* adapted predictor input, including global
bypasses; this module does not silently reinterpret global features as atoms.

These interventions explain a model, not a physical binding mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

Predictor = Callable[[dict[str, Tensor]], Tensor]


@dataclass(frozen=True)
class IntegratedGradientsResult:
    signed: dict[str, Tensor]
    absolute: dict[str, Tensor]
    branch_signed_totals: dict[str, Tensor]
    branch_absolute_totals: dict[str, Tensor]
    branch_kinds: dict[str, str]
    input_scores: Tensor
    baseline_scores: Tensor
    score_difference: Tensor
    attribution_sum: Tensor
    completeness_error: Tensor
    relative_completeness_error: Tensor
    steps: int
    baseline_policy: str
    method: str = "integrated_gradients_trapezoidal_fp32"


def _inputs(inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
    if not inputs:
        raise ValueError("at least one named predictor input is required")
    result = {}
    for name, value in inputs.items():
        if not isinstance(value, Tensor) or value.ndim < 2 or not value.is_floating_point():
            raise ValueError(f"{name}: expected floating-point batch-first tensor with ndim >= 2")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name}: nonfinite input")
        result[name] = value.detach().to(dtype=torch.float32).clone()
    first = next(iter(result.values()))
    if not first.shape[0]:
        raise ValueError("empty attribution batch")
    if any(v.shape[0] != first.shape[0] or v.device != first.device for v in result.values()):
        raise ValueError("predictor inputs must share batch size and device")
    return result


def _mask(value: Tensor, supplied: Tensor | None, name: str) -> Tensor:
    if supplied is None:
        return torch.ones_like(value, dtype=torch.bool)
    supplied = torch.as_tensor(supplied, device=value.device)
    if supplied.dtype != torch.bool:
        raise ValueError(f"{name}: masks must be boolean")
    # A [B,T] token mask excludes entire [B,T,D] embedding vectors.
    if supplied.ndim <= value.ndim and tuple(supplied.shape) == tuple(value.shape[:supplied.ndim]):
        supplied = supplied.reshape(*supplied.shape, *((1,) * (value.ndim - supplied.ndim)))
    try:
        return torch.broadcast_to(supplied, value.shape)
    except RuntimeError as exc:
        raise ValueError(f"{name}: mask does not broadcast to input") from exc


def _path(inputs, baselines, masks):
    extras = (set(baselines or {}) | set(masks or {})) - set(inputs)
    if extras:
        raise ValueError(f"unknown input names in baseline/mask: {sorted(extras)}")
    baseline, eligible = {}, {}
    for name, value in inputs.items():
        supplied = (baselines or {}).get(name)
        base = torch.zeros_like(value) if supplied is None else torch.as_tensor(
            supplied, device=value.device, dtype=torch.float32)
        if base.shape != value.shape or not torch.isfinite(base).all():
            raise ValueError(f"{name}: baseline must have identical shape and finite values")
        eligible[name] = _mask(value, (masks or {}).get(name), name)
        # Invalid/padded entries remain fixed on the entire path. Their
        # attribution is zero; they do not get promoted to physical features.
        baseline[name] = torch.where(eligible[name], base, value)
    return baseline, eligible


def _score(model: Predictor, inputs: dict[str, Tensor]) -> Tensor:
    n = next(iter(inputs.values())).shape[0]
    scores = model(inputs)
    if (not isinstance(scores, Tensor) or scores.numel() != n or scores.ndim > 2
            or scores.ndim and scores.shape[0] != n):
        raise ValueError("predictor must return one scalar score per example")
    scores = scores.reshape(n)
    if scores.dtype != torch.float32:
        raise ValueError("attribution predictor must return FP32 scores; use an FP32 evaluation copy")
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite predictor score")
    return scores


def integrated_gradients(
    model: Predictor,
    inputs: Mapping[str, Tensor],
    *,
    baselines: Mapping[str, Tensor] | None = None,
    masks: Mapping[str, Tensor] | None = None,
    branch_kinds: Mapping[str, str] | None = None,
    steps: int = 64,
    chunk_size: int = 8,
) -> IntegratedGradientsResult:
    """Integrate all named branches jointly, returning detached CPU tensors.

    Uses ``steps`` trapezoidal intervals, including both endpoints. Quadrature
    is streamed in chunks with one live gradient graph, without expanding the
    example batch: closure-held masks therefore remain valid. No parameter
    ``.grad`` buffers are populated. The default baseline is zero for eligible
    entries and the original input for padding. Completeness is measured
    against this *effective* baseline and is reported, never asserted away.
    """
    if isinstance(model, torch.nn.Module) and model.training:
        raise ValueError("attribution requires evaluation mode")
    if not isinstance(steps, int) or steps < 1 or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("steps and chunk_size must be positive integers")
    if branch_kinds and set(branch_kinds) != set(inputs):
        raise ValueError("branch_kinds must explicitly identify every predictor input")
    with torch.inference_mode(False), torch.enable_grad():
        values = _inputs(inputs)
        baseline, _ = _path(values, baselines, masks)
        device_type = next(iter(values.values())).device.type
        with torch.autocast(device_type=device_type, enabled=False):
            with torch.no_grad():
                input_scores = _score(model, values)
                baseline_scores = _score(model, baseline)
            deltas = {name: value - baseline[name] for name, value in values.items()}
            accumulator = {name: torch.zeros_like(value) for name, value in values.items()}
            for chunk_start in range(0, steps + 1, chunk_size):
                for point in range(chunk_start, min(steps + 1, chunk_start + chunk_size)):
                    alpha = point / steps
                    current = {name: (baseline[name] + alpha * delta).detach().requires_grad_(True)
                               for name, delta in deltas.items()}
                    scores = _score(model, current)
                    gradients = (torch.autograd.grad(scores.sum(), tuple(current.values()), allow_unused=True)
                                 if scores.requires_grad else (None,) * len(current))
                    weight = 0.5 if point in (0, steps) else 1.0
                    for (name, _), grad in zip(current.items(), gradients):
                        if grad is not None:
                            if not torch.isfinite(grad).all():
                                raise ValueError(f"{name}: nonfinite gradient at quadrature point {point}/{steps}")
                            accumulator[name].add_(grad.detach(), alpha=weight / steps)
            signed = {name: (deltas[name] * gradient).detach().cpu()
                      for name, gradient in accumulator.items()}
    absolute = {name: value.abs() for name, value in signed.items()}
    branch_signed = {name: value.flatten(1).sum(1) for name, value in signed.items()}
    branch_absolute = {name: value.flatten(1).sum(1) for name, value in absolute.items()}
    total = torch.stack(list(branch_signed.values())).sum(0)
    input_scores, baseline_scores = input_scores.detach().cpu(), baseline_scores.detach().cpu()
    difference = input_scores - baseline_scores
    error = total - difference
    return IntegratedGradientsResult(
        signed, absolute, branch_signed, branch_absolute,
        dict(branch_kinds or {name: "unassigned" for name in signed}),
        input_scores, baseline_scores, difference, total, error,
        error.abs() / difference.abs().clamp_min(1e-8), steps,
        "explicit_or_zero_on_eligible_entries; padding_fixed_to_input",
    )


def integrated_gradients_step_sensitivity(model, inputs, *, step_counts=(32, 64, 128), **kwargs):
    """Retain each resolution, including its own completeness diagnostics."""
    if not step_counts or len(set(step_counts)) != len(step_counts):
        raise ValueError("step_counts must be nonempty and unique")
    if "steps" in kwargs:
        raise ValueError("use step_counts rather than steps")
    return {steps: integrated_gradients(model, inputs, steps=steps, **kwargs) for steps in step_counts}


@dataclass(frozen=True)
class AdaptedAttributionInputs:
    predictor: Predictor
    inputs: dict[str, Tensor]
    masks: dict[str, Tensor]
    branch_kinds: dict[str, str]
    physical_ligand_mask: Tensor | None
    label_scale: str
    boundary: str = "adapted_inputs_including_all_global_bypasses"


def adapted_attribution_inputs(model, cached) -> AdaptedAttributionInputs:
    """Build the complete attribution seam for ``FollowupModel``.

    Split its three global graph blocks to retain separate fingerprint,
    descriptor, and physical-mean contributions. Ligand knowledge tokens stay
    in the token branch (they influence predictions), with their physical mask
    retained for separate exports. This explains *adapted* features; it does
    not attribute through the frozen encoders or reinterpret projected global
    features as individual bonds/atoms.
    """
    from dataclasses import replace
    if model.training:
        raise ValueError("attribution requires evaluation mode")
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("use an FP32 evaluation model for attribution")
    with torch.no_grad():
        adapted = model.adapt(cached)
    inputs, masks, kinds = {}, {}, {}
    if adapted.protein is not None:
        inputs["protein"] = adapted.protein
        masks["protein"] = adapted.protein_mask
        kinds["protein"] = "protein_residue"
    if adapted.ligand is not None:
        inputs["ligand"] = adapted.ligand
        masks["ligand"] = adapted.ligand_mask
        kinds["ligand"] = "ligand_tokens_including_knowledge"
        blocks = adapted.ligand_graph.split(model.config.model_dim, dim=-1)
        if len(blocks) != 3:
            raise ValueError("expected fingerprint/descriptor/physical-mean graph blocks")
        for name, block, kind in zip(("fingerprint", "descriptors", "physical_mean"), blocks,
                                     ("global_knowledge", "global_knowledge", "pooled_physical_global")):
            inputs[name] = block
            masks[name] = torch.ones(block.shape[0], dtype=torch.bool, device=block.device)
            kinds[name] = kind

    def predictor(branches):
        if model.training:
            raise ValueError("attribution model changed to training mode")
        if set(branches) != set(inputs):
            raise ValueError("all adapted predictor branches must be supplied")
        graph = (torch.cat([branches[name] for name in ("fingerprint", "descriptors", "physical_mean")], -1)
                 if "ligand" in branches else None)
        return model.forward_adapted(replace(adapted, protein=branches.get("protein"),
                                            ligand=branches.get("ligand"), ligand_graph=graph)).values
    return AdaptedAttributionInputs(predictor, inputs, masks, kinds,
                                   adapted.physical_mask, model.config.label_scale)


def gradient_x_input(model: Predictor, inputs: Mapping[str, Tensor], *,
                     masks: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
    """FP32 signed gradient×input at all adapted branches, with padding zeroed."""
    if isinstance(model, torch.nn.Module) and model.training:
        raise ValueError("attribution requires evaluation mode")
    with torch.inference_mode(False), torch.enable_grad():
        values = _inputs(inputs)
        _, eligible = _path(values, None, masks)
        values = {name: value.requires_grad_(True) for name, value in values.items()}
        device_type = next(iter(values.values())).device.type
        with torch.autocast(device_type=device_type, enabled=False):
            scores = _score(model, values)
            gradients = (torch.autograd.grad(scores.sum(), tuple(values.values()), allow_unused=True)
                         if scores.requires_grad else (None,) * len(values))
            if any(gradient is not None and not torch.isfinite(gradient).all() for gradient in gradients):
                raise ValueError("nonfinite gradient at input features")
            return {name: (torch.where(eligible[name], value * gradient, 0)
                           if gradient is not None else torch.zeros_like(value)).detach().cpu()
                    for (name, value), gradient in zip(values.items(), gradients)}


@dataclass(frozen=True)
class AtomProjection:
    atom_scores: Tensor
    unassigned_token_scores: Tensor
    mapped_token_mask: Tensor


def project_physical_tokens_to_atoms(
    token_scores: Tensor,
    token_atoms: Sequence[Sequence[int] | None],
    token_kinds: Sequence[str],
    *,
    n_atoms: int,
) -> AtomProjection:
    """Divide each bond's score equally over its two mapped atoms.

    Isolated-atom tokens map to their single atom. Knowledge, global, padding,
    and unmapped special tokens remain in ``unassigned_token_scores``. Call
    separately on signed and absolute scores; taking abs after projection
    would incorrectly erase cancellations between signed bonds.
    """
    scores = torch.as_tensor(token_scores)
    if scores.ndim < 1 or not scores.is_floating_point() or not torch.isfinite(scores).all():
        raise ValueError("token scores must be a finite floating-point tensor")
    if (not isinstance(n_atoms, (int, np.integer)) or n_atoms < 1
            or len(token_atoms) != scores.shape[-1] or len(token_kinds) != scores.shape[-1]):
        raise ValueError("token mapping/atom count mismatch")
    atoms = scores.new_zeros((*scores.shape[:-1], n_atoms))
    unassigned = scores.clone()
    mapped = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
    for token, (kind, mapping) in enumerate(zip(token_kinds, token_atoms)):
        if kind not in {"bond", "atom"}:
            if mapping is not None and len(mapping):
                raise ValueError("global/knowledge/nonphysical tokens cannot be assigned to atoms")
            continue
        indices = tuple(mapping or ())
        expected = 2 if kind == "bond" else 1
        if len(indices) != expected or len(set(indices)) != expected:
            raise ValueError(f"{kind} token needs {expected} distinct mapped atom indices")
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 or i >= n_atoms for i in indices):
            raise ValueError("mapped atom index outside ligand")
        for atom in indices:
            atoms[..., atom] += scores[..., token] / len(indices)
        unassigned[..., token] = 0
        mapped[token] = True
    return AtomProjection(atoms, unassigned, mapped)


def matched_perturbations(
    model: Predictor,
    inputs: Mapping[str, Tensor],
    attributions: Mapping[str, Tensor] | IntegratedGradientsResult,
    *,
    masks: Mapping[str, Tensor] | None = None,
    baselines: Mapping[str, Tensor] | None = None,
    unit_modes: Mapping[str, str] | None = None,
    fractions: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
    random_repeats: int = 10,
    seed: int = 20261001,
    label_scale: str,
) -> list[dict]:
    """Perturb each input branch separately; rank by absolute attribution.

    ``token`` replaces whole last-dimension vectors; ``scalar`` replaces
    individual entries. Defaults are token units for rank>=3 and scalar units
    for global vectors. Every positive fraction replaces ceil(f*n) eligible
    units (at least one). Each random control uses the identical count. The
    signed change is perturbed minus original prediction, in ``label_scale``.
    This is potentially out-of-distribution *feature* intervention, not a
    chemically valid edit or residue-deletion experiment.
    """
    if not label_scale or random_repeats < 1:
        raise ValueError("explicit label_scale and positive random_repeats required")
    if not fractions or any(not 0 < f <= 1 for f in fractions):
        raise ValueError("fractions must lie in (0,1]")
    if isinstance(model, torch.nn.Module) and model.training:
        raise ValueError("perturbation requires evaluation mode")
    values = _inputs(inputs)
    baseline, eligible = _path(values, baselines, masks)
    signed = attributions.signed if isinstance(attributions, IntegratedGradientsResult) else attributions
    if set(signed) != set(values) or set(unit_modes or {}) - set(values):
        raise ValueError("attributions and unit modes must match named inputs")
    attrs = {name: torch.as_tensor(signed[name], device=v.device, dtype=torch.float32)
             for name, v in values.items()}
    if any(attrs[name].shape != value.shape or not torch.isfinite(attrs[name]).all()
           for name, value in values.items()):
        raise ValueError("attribution shapes/values mismatch")
    device_type = next(iter(values.values())).device.type
    records = []
    with torch.inference_mode(), torch.autocast(device_type=device_type, enabled=False):
        original = _score(model, values).cpu().numpy()
        for name, value in values.items():
            mode = (unit_modes or {}).get(name, "token" if value.ndim >= 3 else "scalar")
            if mode not in {"token", "scalar"}:
                raise ValueError("unit_modes must be token or scalar")
            if mode == "token":
                # A partial embedding mask cannot describe a whole-token edit.
                all_valid, any_valid = eligible[name].all(-1), eligible[name].any(-1)
                if not torch.equal(all_valid, any_valid):
                    raise ValueError("token interventions require whole-token masks")
                valid = all_valid.reshape(value.shape[0], -1).cpu().numpy()
                magnitude = attrs[name].abs().sum(-1).reshape(value.shape[0], -1).cpu().numpy()
            else:
                valid = eligible[name].flatten(1).cpu().numpy()
                magnitude = attrs[name].abs().flatten(1).cpu().numpy()
            indices = [np.flatnonzero(row) for row in valid]
            low = [idx[np.argsort(magnitude[b, idx], kind="stable")] for b, idx in enumerate(indices)]
            top = [idx[np.argsort(-magnitude[b, idx], kind="stable")] for b, idx in enumerate(indices)]
            branch_seed = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")
            rng = np.random.default_rng(branch_seed)
            for fraction in fractions:
                counts = [min(len(idx), math.ceil(float(fraction) * len(idx))) for idx in indices]
                methods = [("top", 0), ("low", 0)] + [("random", r) for r in range(random_repeats)]
                for method, repeat in methods:
                    chosen = [(top[b] if method == "top" else low[b])[:counts[b]]
                              if method != "random" else rng.choice(idx, counts[b], replace=False)
                              for b, idx in enumerate(indices)]
                    selection = torch.zeros(valid.shape, dtype=torch.bool, device=value.device)
                    for b, positions in enumerate(chosen):
                        selection[b, torch.as_tensor(positions, dtype=torch.long, device=value.device)] = True
                    if mode == "token":
                        selection = selection.reshape(value.shape[:-1]).unsqueeze(-1).expand_as(value)
                    else:
                        selection = selection.reshape(value.shape)
                    intervened = dict(values)
                    intervened[name] = torch.where(selection, baseline[name], value)
                    changed = _score(model, intervened).cpu().numpy()
                    for b in range(len(original)):
                        delta = float(changed[b] - original[b])
                        records.append({"example_index": b, "branch": name, "unit_mode": mode,
                                        "fraction": float(fraction), "method": method, "repeat": repeat,
                                        "eligible_units": len(indices[b]), "selected_units": counts[b],
                                        "selected_indices": chosen[b].tolist(),
                                        "original_prediction": float(original[b]),
                                        "perturbed_prediction": float(changed[b]),
                                        "signed_change": delta, "absolute_change": abs(delta),
                                        "label_scale": label_scale,
                                        "intervention": "potentially_OOD_feature_baseline_masking"})
    return records


@dataclass(frozen=True)
class MapCoordinates:
    axis: str
    entity_id: str
    coordinate_ids: tuple[str, ...]

    def __post_init__(self):
        if self.axis not in {"protein_residue", "ligand_atom"} or not self.entity_id:
            raise ValueError("explicit protein_residue/ligand_atom axis and entity identity required")
        if not self.coordinate_ids or len(set(self.coordinate_ids)) != len(self.coordinate_ids):
            raise ValueError("coordinate identities must be nonempty and unique")


def compare_swap_maps(reference, swapped, reference_coordinates: MapCoordinates,
                      swapped_coordinates: MapCoordinates, *, swap_kind: str,
                      allow_partial: bool = False) -> dict:
    """Compare ligand swaps on shared residues or target swaps on shared atoms.

    Entity IDs must be stable sequence/chemical-identity digests. Atom symmetry
    and construct-to-author mappings must already have been resolved upstream.
    No comparison of unrelated coordinates or implicit ordinal alignment is
    permitted. Raw values are compared without min-max normalization.
    """
    required_axis = {"ligand": "protein_residue", "target": "ligand_atom"}.get(swap_kind)
    if required_axis is None:
        raise ValueError("swap_kind must be ligand or target")
    if (reference_coordinates.axis != required_axis or swapped_coordinates.axis != required_axis
            or reference_coordinates.entity_id != swapped_coordinates.entity_id):
        raise ValueError("swap maps must share the correct coordinate axis and entity identity")
    x, y = np.asarray(reference, dtype=float), np.asarray(swapped, dtype=float)
    rid, sid = reference_coordinates.coordinate_ids, swapped_coordinates.coordinate_ids
    if x.shape != (len(rid),) or y.shape != (len(sid),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("expected finite one-dimensional salience maps matching coordinate IDs")
    if not allow_partial and set(rid) != set(sid):
        raise ValueError("coordinate sets differ; partial comparison must be explicit")
    lookup = {key: i for i, key in enumerate(sid)}
    shared = [key for key in rid if key in lookup]
    if len(shared) < 2:
        raise ValueError("at least two aligned coordinates required")
    ref_index = {key: i for i, key in enumerate(rid)}
    a = np.array([x[ref_index[key]] for key in shared])
    b = np.array([y[lookup[key]] for key in shared])
    variable = bool(np.ptp(a) and np.ptp(b))
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {"swap_kind": swap_kind, "axis": required_axis,
            "entity_id": reference_coordinates.entity_id, "coordinate_ids": shared,
            "n_aligned": len(shared), "n_reference": len(rid), "n_swapped": len(sid),
            "partial": set(rid) != set(sid), "raw_values": True,
            "pearson": float(np.corrcoef(a, b)[0, 1]) if variable else None,
            "spearman": float(spearmanr(a, b).statistic) if variable else None,
            "cosine": float(a @ b / denominator) if denominator else None,
            "mean_signed_change": float(np.mean(b - a)),
            "mean_absolute_change": float(np.mean(np.abs(b - a)))}
