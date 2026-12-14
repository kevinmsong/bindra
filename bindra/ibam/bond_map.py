"""The bond map: which bonds built which other bonds' representation.

Cross-attention summarizes protein–ligand model emphasis. Bond maps instead
describe attention among physical ligand tokens while encoding the molecule.
They can suggest representation-level hypotheses to test with controlled edits;
they do not identify which chemical change will improve binding.

## What a cell means

``bond_map[i, j]`` is the attention weight on source triplet ``j`` while
updating receiving triplet ``i``. Two properties shape how it may be read, and both
have precedents in this package:

* Full incoming attention, including knowledge nodes, sums to1. Physical-only
  rows can sum to less than1; their deficit is exported as knowledge-token mass.
  Physical row sums describe that allocation rather than bond importance.
  **Column** sums summarize source-token attention across physical receivers;
  see :attr:`BondMap.hub`.
* **It is not symmetric.** ``i -> j`` and ``j -> i`` are separate numbers, and
  the asymmetry is information: a bond that feeds many and draws from few is
  doing structural work.

Edges are **not adjacency**. KPGT connects triplets up to ``max_length + 1``
atoms apart and featurises the path between them, so aspirin's 13 bonds carry
185 edges -- 12.3 per node. A cell is "these bonds are within reach through
this path", not "these bonds touch".

## What it is not

Not bond order, strength or reactivity. Not a chemical interaction. It is
representation flow inside a learned encoder, and it carries the same
disclaimer as every other attention surface here.

## The control that comes first

The attention logit is ``node_attn + dist_attn + path_attn``, and ``dist_attn``
is an explicit learned function of path length. So the map can be tested
against its own distance prior before anything is read from it:
:func:`distance_control` reports squared linear correlation with the learned
distance-bias logits. This is a descriptive topology-related control, not a
variance decomposition or proof that chemical information is absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class BondMap:
    """One molecule's bond-to-bond attention, dense and physical-only."""

    #: [n_bonds, n_bonds], receiving token i attends to source token j. Physical
    #: rows can sum below1; absent paths have weight0. Aggregation is caller-defined.
    matrix: np.ndarray
    #: [n_bonds] column sums. The rankable direction.
    hub: np.ndarray
    #: [n_bonds] tuples of atom indices, so a row can be drawn on a molecule.
    #: Empty tuples when the caller did not supply the mapping.
    bond_to_atoms: tuple[tuple[int, ...], ...]
    #: [n_bonds] mass each bond drew from the knowledge nodes rather than from
    #: another bond. ``1 - matrix.sum(axis=1)``, kept rather than renormalised.
    knowledge_mass: np.ndarray
    #: Per-layer, per-head, unaveraged, for a reader who wants the detail the
    #: mean throws away.
    by_layer_head: np.ndarray  # [n_layers, n_heads, n_bonds, n_bonds]
    #: Squared linear correlation with learned distance-bias logits, pooled
    #: over layers; not the share of chemically meaningful variance explained.
    distance_r2: float
    #: The same, **per layer**. Pooling hides the question worth asking: an
    #: early layer restating the graph while a later one departs from it is a
    #: very different finding from every layer restating it, and the pooled
    #: number cannot tell them apart.
    distance_r2_by_layer: tuple[float, ...] = ()
    disclaimer: str = (
        "Attention over a learned encoder's line graph. NOT bond order, bond "
        "strength, reactivity, or a chemical interaction."
    )

    @property
    def n_bonds(self) -> int:
        return int(self.matrix.shape[0])


def _dense(
    weights: torch.Tensor,
    edge_index: torch.Tensor,
    keep: torch.Tensor,
    n_nodes: int,
) -> np.ndarray:
    """Scatter [E, heads] edge weights into a dense [heads, N, N] matrix."""
    heads = weights.shape[1]
    out = torch.zeros(heads, n_nodes, n_nodes, dtype=torch.float32)
    source, destination = edge_index[0], edge_index[1]
    live = keep[source] & keep[destination]
    s, d, w = source[live], destination[live], weights[live].float()
    for head in range(heads):
        out[head].index_put_((d, s), w[:, head], accumulate=True)
    return out.detach().numpy()


def build_bond_map(
    attention: tuple[torch.Tensor, ...],
    distance_bias: torch.Tensor,
    batch,
    *,
    index: int = 0,
    bond_to_atoms: tuple[tuple[int, ...], ...] | None = None,
) -> BondMap:
    """Assemble one molecule's bond map from the arm's per-layer attention.

    ``batch`` is the ``KPGTBatch`` the attention came from. Only physical
    triplets are kept: a knowledge node is not a bond and cannot be drawn, the
    same rule the fusion token axis applies through ``physical_mask``.

    Dropping those edges is why **rows sum to less than 1**. The softmax
    normalised over every incoming edge including the knowledge nodes, and the
    missing mass is what each bond drew from the molecule's global descriptors
    rather than from another bond. It is left missing rather than renormalised
    away, for the same reason ``nonphysical_mass`` is reported on the protein
    side: the quantity is real and a reader should see it.

    ``bond_to_atoms`` comes from ``LigandFeatures.token_to_atom`` -- the
    verified mapping -- restricted to physical tokens. ``KPGTBatch`` does not
    carry it, because collation concatenates graphs and drops the per-molecule
    ``triplet_to_atoms``, so a caller that wants drawable rows must pass it.
    Without it the map is still correct, just not plottable on a molecule.
    """
    graph_index = batch.graph_index
    rows = (graph_index == index).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        raise ValueError(f"no triplets for molecule {index} in this batch")
    physical = batch.vavn <= 0
    keep = torch.zeros_like(physical)
    keep[rows] = True
    keep &= physical

    # Reindex the kept nodes to 0..n-1 so the matrix is the molecule's own.
    local = torch.full((graph_index.shape[0],), -1, dtype=torch.long)
    kept = keep.nonzero(as_tuple=True)[0]
    local[kept] = torch.arange(kept.numel())
    n = int(kept.numel())

    source, destination = batch.edge_index[0], batch.edge_index[1]
    live = keep[source] & keep[destination]
    edges = torch.stack((local[source[live]], local[destination[live]]))

    stacked = []
    for layer in attention:
        stacked.append(_dense(layer[live], edges, torch.ones(n, dtype=torch.bool), n))
    by_layer_head = np.stack(stacked)  # [layers, heads, n, n]
    matrix = by_layer_head.mean(axis=(0, 1))

    return BondMap(
        matrix=matrix,
        hub=matrix.sum(axis=0),
        knowledge_mass=np.clip(1.0 - matrix.sum(axis=1), 0.0, None),
        bond_to_atoms=(
            tuple(bond_to_atoms[:n]) if bond_to_atoms is not None
            else tuple(() for _ in range(n))
        ),
        by_layer_head=by_layer_head,
        distance_r2=distance_control(attention, distance_bias, live),
        distance_r2_by_layer=tuple(
            distance_control((layer,), distance_bias, live) for layer in attention
        ),
    )


def distance_control(
    attention: tuple[torch.Tensor, ...],
    distance_bias: torch.Tensor,
    live: torch.Tensor | None = None,
) -> float:
    """Squared Pearson correlation with distance logits on the same edge/head cells."""
    layers=[layer.detach().float() for layer in attention]
    distances=distance_bias.detach().float()
    if live is not None:
        live=live.to(distances.device,dtype=torch.bool)
        if distances.shape[0]!=len(live) or any(layer.shape!=distances.shape for layer in layers):
            raise ValueError('distance-control edge/head coordinates do not align')
        distances=distances[live]
        layers=[layer[live.to(layer.device)] for layer in layers]
    weights=torch.cat([layer.reshape(-1) for layer in layers])
    bias=distances.reshape(-1).repeat(len(layers))
    if weights.numel() < 2:
        return float("nan")
    w = weights - weights.mean()
    b = bias - bias.mean()
    denominator = float((w.norm() * b.norm()).clamp_min(1e-12))
    correlation = float((w * b).sum() / denominator)
    return correlation**2


__all__ = ["BondMap", "build_bond_map", "distance_control"]
