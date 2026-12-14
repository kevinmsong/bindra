"""Frozen Davis-ensemble fishing and structure validation.

Preparation is CPU-only and never instantiates an affinity model. The scoring
entry point accepts the benchmark-aware ensemble session; endpoint heads from
the historical BindingDB model are deliberately not used here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bindra.manuscript.artifacts import sha256, timestamp, write_json


@dataclass(frozen=True)
class CasePolicy:
    version: str = "davis-ensemble-cases-v1"
    endpoint: str = "Kd"
    active_p_min: float = 7.
    weak_p_max: float = 5.
    min_actives: int = 10
    min_weak: int = 10
    max_targets: int | None = None
    decoys_per_active: int = 25
    property_columns: tuple = ("molecular_weight", "clogp", "tpsa", "formal_charge", "rotatable_bonds")
    property_tolerances: tuple = (25., 1., 20., 0., 2.)
    seed: int = 20261001
    bootstrap_samples: int = 1000

    def __post_init__(self):
        if self.endpoint != "Kd":
            raise ValueError("the fixed Davis ensemble predicts pKd only")
        if self.active_p_min <= self.weak_p_max:
            raise ValueError("activity and weak thresholds must not overlap")


def _hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lock_json(path, value):
    """Refuse silent changes to a prepared study, including its model identity."""
    path = Path(path)
    def normalize(item):
        if isinstance(item,dict):return {str(k):normalize(v) for k,v in item.items()}
        if isinstance(item,(list,tuple)):return [normalize(v) for v in item]
        if isinstance(item,(float,np.floating)) and not np.isfinite(item):return None
        if isinstance(item,np.generic):return item.item()
        return item
    value=normalize(value)
    if path.exists():
        previous = _read_json(path)
        # JSON converts policy tuples to lists.
        if previous != value:
            raise ValueError(f"frozen case-study manifest changed: {path}; use a new directory")
        return previous
    write_json(path, value)
    return value


def classification_table(observations, policy=CasePolicy()):
    """Conservative replicate collapse, preserving cross-assay disagreements.

    Every eligible exact observation of a molecule/construct must fall on the
    same side of the threshold. No median is allowed to hide discordance.
    """
    required = {"sequence_sha256", "identity_key", "p_value", "endpoint", "is_exact", "primary_regression_eligible"}
    if not required.issubset(observations.columns):
        raise ValueError(f"missing observation columns: {sorted(required-set(observations.columns))}")
    frame = observations[(observations.endpoint == "Kd") & observations.is_exact.fillna(False)
                         & observations.primary_regression_eligible.fillna(False)].copy()
    frame = frame[np.isfinite(frame.p_value)]
    keys = ["sequence_sha256", "identity_key"]
    aggregation = {"p_value": ["min", "max", "count"]}
    values = frame.groupby(keys, sort=True).agg(aggregation)
    values.columns = ["minimum_pKd", "maximum_pKd", "n_measurements"]
    values = values.reset_index()
    metadata = [c for c in ("standardized_smiles", "leakage_key", "scaffold_key", "protein_group", "uniprot_primary") if c in frame]
    if metadata:
        check = frame.groupby(keys)[[c for c in metadata if c != "uniprot_primary"]].nunique(dropna=False)
        if (check > 1).any().any():
            raise ValueError("inconsistent identity/construct metadata during replicate collapse")
        values = values.merge(frame.drop_duplicates(keys)[keys + metadata], on=keys, validate="one_to_one")
        if "uniprot_primary" in metadata:
            annotations = frame.groupby(keys).uniprot_primary.agg(lambda x: "|".join(sorted(set(x.dropna().astype(str)))))
            values = values.drop(columns="uniprot_primary").merge(annotations.rename("uniprot_primary").reset_index(), on=keys, validate="one_to_one")
    values["tier"] = np.where(values.minimum_pKd >= policy.active_p_min, "measured_active",
                              np.where(values.maximum_pKd <= policy.weak_p_max, "measured_weak", "intermediate_or_discordant"))
    return values


def choose_queries(classified, policy=CasePolicy()):
    """Choose coverage first, hash ties; never inspect predictions or attention."""
    groups = []
    excluded = []
    for target, block in classified.groupby("sequence_sha256", sort=True):
        active = block[block.tier == "measured_active"]
        weak = block[block.tier == "measured_weak"]
        entry = {"sequence_sha256": target, "n_actives_before_seed": len(active), "n_weak": len(weak)}
        if len(active) < policy.min_actives + 1 or len(weak) < policy.min_weak:
            excluded.append({**entry, "reason": "fewer than declared active/weak minimum after reserving one seed"})
            continue
        seed = active.assign(_order=active.identity_key.map(_hash)).sort_values("_order").iloc[0]
        protein_group = str(block.protein_group.iloc[0]) if "protein_group" in block else target
        groups.append({**entry, "protein_group": protein_group, "seed_identity": seed.identity_key,
                       "seed_smiles": seed.standardized_smiles, "coverage": min(len(active)-1, len(weak)), "tie_hash": _hash(target)})
    # One construct per existing alignment group; family dependence is retained.
    groups = sorted(groups, key=lambda x: (-x["coverage"], x["tie_hash"]))
    selected, seen = [], set()
    for row in groups:
        if row["protein_group"] in seen:
            excluded.append({**row, "reason": "another construct in this protein group has higher coverage/hash priority"})
            continue
        if policy.max_targets is not None and len(selected) >= policy.max_targets:
            excluded.append({**row, "reason": "prespecified target budget"})
            continue
        selected.append(row)
        seen.add(row["protein_group"])
    return selected, excluded


def matched_decoys(actives, candidates, excluded_identities, property_values, policy=CasePolicy()):
    """Deterministic property matches with unknown binding status, never labels."""
    columns = list(policy.property_columns)
    tolerance = np.asarray(policy.property_tolerances)
    candidates = candidates[~candidates.identity_key.isin(excluded_identities)].drop_duplicates("identity_key").copy()
    candidates = candidates.assign(_order=candidates.identity_key.map(lambda x: _hash(f"{policy.seed}:{x}"))).sort_values("_order")
    candidate_properties = property_values.reindex(candidates.identity_key)[columns].to_numpy(float)
    valid = np.isfinite(candidate_properties).all(1)
    candidates = candidates.loc[valid].reset_index(drop=True)
    candidate_properties = candidate_properties[valid]
    used, rows, shortfall = set(), [], 0
    for active in actives.sort_values("identity_key").itertuples():
        if active.identity_key not in property_values.index:
            shortfall += policy.decoys_per_active
            continue
        value = property_values.loc[active.identity_key, columns].to_numpy(float)
        matched = np.flatnonzero((np.abs(candidate_properties-value) <= tolerance).all(1))
        take = [int(i) for i in matched if candidates.iloc[i].identity_key not in used][:policy.decoys_per_active]
        shortfall += policy.decoys_per_active-len(take)
        for index in take:
            row = candidates.iloc[index].to_dict()
            row.pop("_order", None)
            row.update(tier="presumed_decoy", binding_status="unknown", matched_active_identity=active.identity_key,
                       minimum_pKd=None, maximum_pKd=None, n_measurements=0)
            rows.append(row)
            used.add(row["identity_key"])
    return pd.DataFrame(rows), shortfall


def _davis_chemistry():
    from bindra.manuscript.protocol import load_benchmark
    from bindra.data.bindingdb.standardize import standardize_smiles
    benchmark = load_benchmark("davis")
    chemistry = [standardize_smiles(s) for s in benchmark.frame.drop_duplicates("drug_index").smiles]
    return benchmark, {c.identity_key for c in chemistry}, {c.leakage_key for c in chemistry}, {c.scaffold_key for c in chemistry if c.scaffold_key}


def prepare_cases(root, ensemble_manifest=None, *, processed="data/processed/202610", splits="data/splits/202610", policy=CasePolicy(),
                  pretraining_smiles="runs/manuscript/20261012/broad-esmc-last/broad_molecules.txt.gz"):
    """Prepare and lock primary fishing data without touching a GPU/model.

    Only cold-drug test series are eligible. Davis identity/parent/scaffold
    overlap and exact pretraining membership are rejected before panel choice.
    Presumed decoys additionally exclude measurements at any endpoint against
    any construct within the target's existing alignment group.
    """
    root, processed, splits = Path(root), Path(processed), Path(splits)
    fishing = root/"fishing"
    fishing.mkdir(parents=True, exist_ok=True)
    policy_dict = json.loads(json.dumps(asdict(policy)))
    lock_json(fishing/"policy.json", policy_dict)
    if ensemble_manifest is not None:
        manifest = _read_json(ensemble_manifest) if isinstance(ensemble_manifest, (str, Path)) else ensemble_manifest
        lock_json(root/"ensemble_identity.json", manifest)
    if (fishing/"prepared.json").exists():
        previous = _read_json(fishing/"prepared.json")
        for name, digest in previous["artifact_checksums"].items():
            if sha256(fishing/name) != digest:
                raise ValueError(f"frozen fishing artifact changed: {name}")
        return previous
    with gzip.open(splits/"cold_drug/ids/test.txt.gz", "rt") as handle:
        test_ids = {line.strip() for line in handle}
    benchmark, davis_identity, davis_parent, davis_series = _davis_chemistry()
    group_table = pd.read_parquet(processed/"protein_groups.parquet")
    group_of = group_table.set_index("sequence_sha256").protein_group.to_dict()
    columns = ["observation_id", "ligand_ref", "sequence_sha256", "endpoint", "identity_key", "leakage_key", "scaffold_key",
               "p_value", "is_exact", "primary_regression_eligible", "uniprot_primary", "comparability_group_id"]
    frames, reserve = [], []
    for path in sorted((processed/"observations").glob("*.parquet")):
        frame = pd.read_parquet(path, columns=columns)
        held = frame[frame.observation_id.isin(test_ids)].copy()
        reserve.append(held[["identity_key", "leakage_key", "scaffold_key", "ligand_ref"]].drop_duplicates())
        frames.append(held[(held.endpoint == "Kd") & held.is_exact & held.primary_regression_eligible])
    observations = pd.concat(frames, ignore_index=True)
    reserved = pd.concat(reserve, ignore_index=True).drop_duplicates("identity_key")
    ligands = pd.concat([pd.read_parquet(p, columns=["ligand_ref", "standardized_smiles", "status"])
                        for p in sorted((processed/"ligands").glob("*.parquet"))], ignore_index=True)
    ligands = ligands[ligands.status == "OK"].drop_duplicates("ligand_ref").set_index("ligand_ref")
    observations = observations.join(ligands.standardized_smiles, on="ligand_ref")
    reserved = reserved.join(ligands.standardized_smiles, on="ligand_ref")
    pretraining_path = Path(pretraining_smiles)
    if not pretraining_path.exists():
        raise FileNotFoundError("actual ligand-pretraining corpus is required for case exposure auditing")
    with gzip.open(pretraining_path, "rt") as handle:
        pretrained = {s.strip() for s in handle}
    def clean(frame):
        x = frame.copy()
        x["davis_identity_exposed"] = x.identity_key.isin(davis_identity)
        x["davis_parent_exposed"] = x.leakage_key.isin(davis_parent)
        x["davis_series_exposed"] = x.scaffold_key.isin(davis_series)
        x["ligand_pretraining_exact_exposed"] = x.standardized_smiles.isin(pretrained)
        from bindra.manuscript.ensemble_exposure import reference
        reference_table = reference(root).set_index('identity_key')
        for column in ('pretraining_component_exposed', 'davis_component_exposed'):
            x[column] = x.identity_key.map(reference_table[column])
            if x[column].isna().any():
                raise ValueError('incomplete chemical-component exposure reference')
        return x
    observations, reserved = clean(observations), clean(reserved)
    exposure_columns = ["davis_identity_exposed", "davis_parent_exposed", "davis_series_exposed", "ligand_pretraining_exact_exposed", "pretraining_component_exposed", "davis_component_exposed"]
    observations.to_parquet(fishing/"eligible_measurement_exposure.parquet", index=False)
    observation_exclusions = observations[observations[exposure_columns].any(axis=1)].copy()
    observation_exclusions.to_parquet(fishing/"exposure_exclusions.parquet", index=False)
    observations = observations[~observations[exposure_columns].any(axis=1) & observations.standardized_smiles.notna()].copy()
    reserved = reserved[~reserved[exposure_columns].any(axis=1) & reserved.standardized_smiles.notna()].copy()
    observations["protein_group"] = observations.sequence_sha256.map(group_of)
    observations = observations[observations.protein_group.notna()]
    classified = classification_table(observations, policy)
    queries, exclusions = choose_queries(classified, policy)
    # This pass includes censored, nonprimary and non-Kd observations: a decoy
    # cannot be declared unmeasured by filtering away a measurement first.
    selected_groups = {str(q["protein_group"]) for q in queries}
    measured_in_group = {g: set() for g in selected_groups}
    for path in sorted((processed/"observations").glob("*.parquet")):
        frame = pd.read_parquet(path, columns=["sequence_sha256", "identity_key"])
        frame["protein_group"] = frame.sequence_sha256.map(group_of).map(str)
        for group, block in frame[frame.protein_group.isin(selected_groups)].groupby("protein_group"):
            measured_in_group[group].update(block.identity_key)
    from bindra.data.properties import build_property_store
    properties = build_property_store(processed).to_frame().set_index("identity_key")
    pools, pool_metadata = [], []
    for query in queries:
        target = query["sequence_sha256"]
        block = classified[(classified.sequence_sha256 == target) & (classified.identity_key != query["seed_identity"])].copy()
        measured = []
        for tier in ("measured_active", "measured_weak"):
            chosen = block[block.tier == tier].assign(_order=block.identity_key.map(_hash)).sort_values("_order").drop(columns="_order")
            measured.append(chosen)
        measured = pd.concat(measured, ignore_index=True)
        measured["binding_status"] = np.where(measured.tier == "measured_active", "measured_active", "measured_weak")
        excluded = measured_in_group[str(query["protein_group"])] | {query["seed_identity"]}
        decoys, shortfall = matched_decoys(measured[measured.tier == "measured_active"], reserved, excluded, properties, policy)
        pool = pd.concat([measured, decoys], ignore_index=True)
        pool["sequence_sha256"] = target
        pool["protein_group"] = str(query["protein_group"])
        if pool.identity_key.duplicated().any() or query["seed_identity"] in set(pool.identity_key):
            raise ValueError("duplicate/seed contamination in fishing pool")
        pool["candidate_id"] = pool.identity_key.map(lambda x: _hash(f"{target}:{x}"))
        pool = pool.sort_values("candidate_id").reset_index(drop=True)
        pools.append(pool)
        pool_metadata.append({**query, "n_candidates": len(pool), "n_actives": int((pool.tier == "measured_active").sum()),
                              "n_weak": int((pool.tier == "measured_weak").sum()), "n_presumed_decoys": len(decoys), "decoy_shortfall": shortfall})
    columns_out = ["candidate_id", "identity_key", "standardized_smiles", "sequence_sha256", "protein_group", "tier", "scaffold_key"]
    all_pools = pd.concat(pools, ignore_index=True) if pools else pd.DataFrame(columns=columns_out)
    all_pools.to_parquet(fishing/"pools.parquet", index=False)
    classified.to_parquet(fishing/"classified.parquet", index=False)
    observations.to_parquet(fishing/"measurements.parquet", index=False)
    write_json(fishing/"queries.json", {"queries": pool_metadata, "exclusions": exclusions,
                                       "selection": "coverage then fixed hash; one construct per alignment group; no model output used"})
    paths = ["pools.parquet", "classified.parquet", "measurements.parquet", "queries.json", "eligible_measurement_exposure.parquet", "exposure_exclusions.parquet"]
    manifest = {"prepared_at": timestamp(), "policy": policy_dict, "n_queries": len(queries), "target_shortfall": max(0, policy.max_targets-len(queries)) if policy.max_targets is not None else None,
                "n_candidates": len(all_pools), "n_input_exact_Kd_rows": len(observations)+len(observation_exclusions),
                "n_exposure_excluded_measurements": len(observation_exclusions), "artifact_checksums": {p: sha256(fishing/p) for p in paths},
                "cold_split_sha256": sha256(splits/"cold_drug/manifest.json"), "ligand_pretraining_corpus_sha256": sha256(pretraining_path),
                "supervised_exposure": "all Davis ligand identities, parents and Murcko series excluded; constructs/families audited separately",
                "pretraining_exposure": "full transitive identity/parent/scaffold components excluded against ligand pretraining and all Davis chemistry, including multi-fragment ligands; fixed ESM sequence exposure unknown",
                "prospective_status": "retrospective public-data case study; previously prepared panels and Davis test exposure disclosed",
                "decoys": "presumed unmeasured controls, not experimentally demonstrated nonbinders"}
    write_json(fishing/"prepared.json", manifest)
    prepare_structures(root)
    return manifest


def screening_metrics(labels, scores, ids=None):
    from sklearn.metrics import average_precision_score
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("invalid screening labels/predictions")
    if not labels.any() or labels.all():
        return {"status": "undefined", "n": len(labels), "reason": "both classes required"}
    ids = np.asarray(ids if ids is not None else np.arange(len(labels))).astype(str)
    order = np.lexsort((ids, -scores))
    top = max(1, int(np.ceil(.01*len(labels))))
    return {"status": "scored", "n": len(labels), "n_actives": int(labels.sum()), "prevalence": float(labels.mean()),
            "average_precision": float(average_precision_score(labels, scores)), "EF1pct": float(labels[order[:top]].mean()/labels.mean()),
            **{f"Recall@{k}": float(labels[order[:k]].sum()/labels.sum()) for k in (10, 50, 100)}}


def grouped_bootstrap(frame, score_column, *, iterations=1000, seed=20261001):
    """Resample whole chemical-series units, preserving molecule replicates."""
    rng = np.random.default_rng(seed)
    units = (frame.series_component if 'series_component' in frame else frame.scaffold_key.fillna(frame.identity_key)).astype(str)
    unique = sorted(set(units))
    groups = [np.flatnonzero(units.to_numpy() == group) for group in unique]
    labels=(frame.tier=='measured_active').to_numpy();scores=frame[score_column].to_numpy(float);ids=frame.candidate_id.to_numpy()
    values = []
    for _ in range(iterations):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        result = screening_metrics(labels[indices], scores[indices], ids[indices])
        if result["status"] == "scored":
            values.append([result[k] for k in ("average_precision", "EF1pct", "Recall@10", "Recall@50", "Recall@100")])
    return {"unit": "transitive chemical identity/parent/scaffold component" if 'series_component' in frame else "chemical Murcko series; identity fallback for absent scaffold", "n_units": len(unique), "finite_resamples": len(values),
            "intervals": {k: np.quantile(np.asarray(values)[:, i], [.025, .975]).tolist() for i, k in enumerate(("average_precision", "EF1pct", "Recall@10", "Recall@50", "Recall@100"))} if values else {}}


def _similarity_and_properties(smiles, seed_smiles):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from bindra.data.properties import compute_properties
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    seed = generator.GetFingerprint(Chem.MolFromSmiles(seed_smiles))
    fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    similarity = np.asarray([DataStructs.TanimotoSimilarity(seed, f) for f in fingerprints])
    properties, valid = compute_properties([seed_smiles]+list(smiles))
    if not valid.all():
        raise ValueError("invalid molecule entered frozen fishing pool")
    # Fixed physical-property closeness to the known seed. No fitted label model.
    indexes, scales = [0, 1, 2, 3, 4], np.asarray([25., 1., 20., 1., 2.])
    property_score = -np.sqrt(np.mean(((properties[1:, indexes]-properties[0, indexes])/scales)**2, axis=1))
    return similarity, property_score


def run_fishing(session, root):
    root = Path(root)
    directory = root/"fishing"
    prepared = _read_json(directory/"prepared.json")
    lock_json(directory/"scoring_identity.json", {"ensemble_sha256": session.checksum, "endpoint": "Kd", "aggregation": "equal arithmetic mean of exactly three model predictions"})
    policy = CasePolicy(**_read_json(directory/"policy.json"))
    sequences = pd.read_parquet("data/processed/202610/sequences_raw.parquet").set_index("sequence_sha256").sequence.to_dict()
    audited=Path(root)/'exposure/fishing_exposure.parquet'
    if not (Path(root)/'exposure/complete.json').exists():raise ValueError('full fishing exposure audit must pass before scoring')
    pools = pd.read_parquet(audited)
    results = []
    for query in _read_json(directory/"queries.json")["queries"]:
        target = query["sequence_sha256"]
        folder = directory/target
        folder.mkdir(exist_ok=True)
        if (folder/"complete.json").exists():
            cached = _read_json(folder/"complete.json")
            if cached["ensemble_sha256"] != session.checksum:
                raise ValueError("fishing checkpoint identity changed")
            results.extend(_read_json(folder/"metrics.json")["results"])
            continue
        pool = pools[pools.sequence_sha256 == target].copy()
        details = session.predict_many_details(sequences[target], pool.standardized_smiles.tolist(), endpoint="Kd")
        if isinstance(details, dict):
            mean = details.get("mean", details.get("prediction_pKd", details.get("predictions")))
            members = details.get("members", details.get("member_predictions"))
        else:
            mean, members = details.mean, details.member_predictions
        mean, members = np.asarray(mean, float), np.asarray(members, float)
        if members.shape == (3, len(pool)):
            members = members.T
        if members.shape != (len(pool), 3) or mean.shape != (len(pool),) or not np.allclose(mean, members.mean(1), rtol=1e-5, atol=1e-6):
            raise ValueError("ensemble prediction ordering/mean contract mismatch")
        pool["ensemble_pKd"] = mean
        pool["ensemble_member_sd"] = members.std(1, ddof=1)
        for i in range(3):
            pool[f"member_{i+1}_pKd"] = members[:, i]
        pool["fingerprint_similarity"], pool["property_similarity"] = _similarity_and_properties(pool.standardized_smiles, query["seed_smiles"])
        pool["seed_assisted_rank_mean"] = (pool.ensemble_pKd.rank(pct=True)+pool.fingerprint_similarity.rank(pct=True))/2
        pool["random_control"] = [int(_hash(f"{policy.seed}:{x}")[:12], 16)/16**12 for x in pool.candidate_id]
        pool.to_parquet(folder/"predictions.parquet", index=False)
        pool.to_csv(folder/"predictions.csv", index=False)
        query_results = []
        for setting, tiers in (("measured", ("measured_active", "measured_weak")), ("presumed_decoy", ("measured_active", "presumed_decoy"))):
            block = pool[pool.tier.isin(tiers)].copy()
            for name in ("ensemble_pKd", "seed_assisted_rank_mean", "fingerprint_similarity", "property_similarity", "random_control"):
                metric = screening_metrics(block.tier == "measured_active", block[name], block.candidate_id)
                row = {"target": target, "setting": setting, "method": name, **metric,
                       "negative_status": "experimentally measured weak Kd" if setting == "measured" else "presumed unmeasured controls; not confirmed inactive"}
                if metric["status"] == "scored":
                    row["bootstrap"] = grouped_bootstrap(block, name, iterations=policy.bootstrap_samples, seed=policy.seed)
                query_results.append(row)
        write_json(folder/"metrics.json", {"query": query, "results": query_results})
        write_json(folder/"complete.json", {"ensemble_sha256": session.checksum, "completed_at": timestamp(), "prediction_sha256": sha256(folder/"predictions.parquet")})
        results.extend(query_results)
        _fishing_figure(folder, pool, query)
    write_json(directory/"summary.json", {"ensemble_sha256": session.checksum, "n_queries": prepared["n_queries"], "results": results,
                                         "interpretation": "target-only and seed-assisted ranking kept separate; presumed decoys are not measured negatives"})
    pd.json_normalize(results).to_csv(directory/"summary.csv", index=False)
    return results


def _fishing_figure(directory, pool, query):
    from bindra.manuscript.figures import style, save, plt, COLORS
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    methods = [("Ensemble pKd", "ensemble_pKd"), ("Seed-assisted", "seed_assisted_rank_mean"), ("Fingerprint", "fingerprint_similarity"), ("Properties", "property_similarity")]
    for ax, (setting, tiers) in zip(axes, (("Measured weak background", ("measured_active", "measured_weak")), ("Presumed decoy background", ("measured_active", "presumed_decoy")))):
        block = pool[pool.tier.isin(tiers)]
        labels = (block.tier == "measured_active").to_numpy()
        if not len(block) or not labels.any() or labels.all():
            ax.text(.5, .5, "Insufficient data", ha="center")
            continue
        for (label, column), color in zip(methods, COLORS):
            order = np.lexsort((block.candidate_id.to_numpy(), -block[column].to_numpy()))
            ax.plot(np.arange(1, len(block)+1)/len(block), np.cumsum(labels[order])/labels.sum(), color=color, label=label, lw=1.3)
        ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=.8)
        ax.set(xlabel="Fraction of full pool screened", ylabel="Recall of measured actives", title=f"{setting}\nn = {len(block)}; active = {labels.sum()}", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(frameon=False, fontsize=8)
    if query.get('case_label'):fig.suptitle(query['case_label'],fontsize=9)
    save(fig, directory/"enrichment", [directory/"predictions.parquet", directory/"metrics.json"], "Fixed Davis three-model pKd ensemble. Candidate pools are identical across ranking methods. Presumed decoys have unknown experimental binding status.")


def prepare_structures(root, panel_path="runs/manuscript/20261012/structures/panel.json"):
    from bindra.manuscript.structures import load_complex
    directory = Path(root)/"structures"
    directory.mkdir(parents=True, exist_ok=True)
    panel = _read_json(panel_path)
    lock_json(directory/"panel.json", panel)
    summaries, exclusions, sequences = [], [], []
    for item in panel["complexes"]:
        try:
            metadata, distance, coordinates = load_complex(item["pdb_id"], item["component"])
            folder = directory/f"{item['pdb_id']}_{item['component']}"
            folder.mkdir(exist_ok=True)
            lock_json(folder/"mapping.json", metadata)
            np.savez_compressed(folder/"contacts.npz", distance=distance, ligand_coordinates=coordinates)
            summaries.append({**item, "sequence_length": len(metadata["sequence"]), "resolved_residues": int(np.isfinite(distance).all(1).sum()),
                              "ligand_heavy_atoms": len(coordinates), "resolution": metadata["resolution"], "source_url": metadata["source_url"], "folder": folder.name})
            sequences.append(metadata["sequence"])
        except (ValueError, KeyError, RuntimeError) as exc:
            exclusions.append({**item, "reason": str(exc)})
    write_json(directory/"prepared.json", {"complexes": summaries, "exclusions": exclusions, "n_complexes": len(summaries),
                                          "n_target_groups": len({x["target"] for x in summaries}), "panel_source_sha256": sha256(panel_path),
                                          "selection": "existing prespecified quality panel; never attention agreement"})
    (directory/"sequences.txt").write_text("\n".join(sorted(set(sequences)))+"\n", encoding="utf-8")
    return summaries


def _correlation(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a), np.asarray(b)
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    value = float(spearmanr(a.ravel(), b.ravel()).statistic)
    return value if np.isfinite(value) else None


def _bond_exports(details, folder):
    records = []
    matrices = []
    for index, member in enumerate(details.members):
        bond = member.bond_map
        if bond is None:
            raise ValueError("final ensemble explanation must include every member's ligand bond map")
        matrix = np.asarray(bond.by_layer_head)[-1].mean(0)
        matrices.append(matrix)
        knowledge_mass=np.clip(1-matrix.sum(1),0,None)
        np.savez_compressed(folder/f"member_{index+1}_bond_map.npz", matrix=matrix, by_layer_head=bond.by_layer_head,
                            knowledge_mass=knowledge_mass,
                            knowledge_mass_by_layer_head=np.clip(1-np.asarray(bond.by_layer_head).sum(-1),0,None),hub=matrix.sum(0))
        records.append({"member": index+1, "n_physical_tokens": len(matrix), "distance_bias_squared_linear_correlation": bond.distance_r2,
                        "distance_bias_squared_linear_correlation_by_layer": list(bond.distance_r2_by_layer),
                        "mean_knowledge_attention_mass": float(np.mean(knowledge_mass)),"knowledge_mass_aggregation":"last layer, mean heads"})
    mean = np.stack(matrices).mean(0)
    np.savez_compressed(folder/"ensemble_bond_map.npz", matrix=mean, hub=mean.sum(0), members=np.stack(matrices))
    return {"members": records, "pairwise_member_spearman": [[_correlation(a, b) for b in matrices] for a in matrices],
            "interpretation": "ligand-only encoder attention; not a target-dependent contact map or bond energy; distance correlation is descriptive, not explained chemical variance"}


def run_structures(session, root):
    from bindra.manuscript.structures import contact_scores
    from sklearn.metrics import average_precision_score
    directory = Path(root)/"structures"
    prepared = _read_json(directory/"prepared.json")
    lock_json(directory/"scoring_identity.json", {"ensemble_sha256": session.checksum, "score": "pKd", "n_members": 3})
    scored, exclusions = [], []
    for item in prepared["complexes"]:
        folder = directory/item["folder"]
        if (folder/"complete.json").exists():
            previous = _read_json(folder/"validation.json")
            if previous["ensemble_sha256"] != session.checksum:
                raise ValueError("structure scoring identity changed")
            scored.append(previous)
            continue
        metadata = _read_json(folder/"mapping.json")
        distance = np.load(folder/"contacts.npz")["distance"]
        exported, details = session.explain(metadata["sequence"], metadata["smiles"], endpoint="Kd")
        exported.write(folder)
        mean_contacts, residue, pair, observed = contact_scores(exported, distance)
        member_records = []
        for number, member in enumerate(details.members, 1):
            member_folder = folder/f"member_{number}"
            member_folder.mkdir(exist_ok=True)
            member.export.write(member_folder)
            metrics, salience, _, _ = contact_scores(member.export, distance)
            np.savez_compressed(member_folder/"attention_directions.npz", protein_to_ligand=member.export.attention_by_layer_head,
                                ligand_to_protein=member.l2p_by_layer_head)
            physical = np.asarray([x in ("atom", "bond") for x in member.export.token_types])
            p2l = member.export.attention_by_layer_head[-1][:, observed][:, :, physical]
            l2p = np.asarray(member.l2p_by_layer_head)[-1][:, physical][:, :, observed]
            member_records.append({"member": number, "seed": int(member.seed), "checkpoint_sha256": member.checkpoint_sha256,
                                   "prediction_pKd": float(member.prediction_pKd), "contacts": metrics,
                                   "residue_correlation_with_mean": _correlation(salience[observed], residue[observed]),
                                   "head_agreement_p2l": [[_correlation(a, b) for b in p2l] for a in p2l],
                                   "head_agreement_l2p": [[_correlation(a, b) for b in l2p] for a in l2p]})
        gradient = np.asarray(session.gradient_attribution(metadata["sequence"], metadata["smiles"], endpoint="Kd"))
        truth = (distance[observed] <= 4).any(1)
        gradient_ap = float(average_precision_score(truth, gradient[observed])) if truth.any() and not truth.all() else None
        next_case = next((x for x in prepared["complexes"] if x["target"] != item["target"]), None)
        swap = _read_json(directory/next_case["folder"]/"mapping.json")["sequence"] if next_case else None
        controls = session.sensitivity_controls(metadata["sequence"], metadata["smiles"], swap_sequence=swap)
        bond = _bond_exports(details, folder)
        report = {"ensemble_sha256": session.checksum, "pdb_id": item["pdb_id"], "component": item["component"], "target": item["target"],
                  "prediction_pKd": float(details.prediction_pKd), "member_predictions_pKd": np.asarray(details.member_predictions).tolist(),
                  "contacts": mean_contacts, "members": member_records, "gradient_residue_AP_4A": gradient_ap,
                  "gradient_attention_spearman": _correlation(gradient[observed], residue[observed]), "controls": controls, "bond_maps": bond,
                  "interpretation": "structural agreement and model sensitivity are separate computational evidence; neither establishes a causal physical binding mechanism"}
        np.savez_compressed(folder/"gradient_attribution.npz", gradient_x_input=gradient)
        write_json(folder/"validation.json", report)
        _structure_figure(folder, metadata, exported, residue, pair, distance, observed)
        write_json(folder/"complete.json", {"ensemble_sha256": session.checksum, "completed_at": timestamp(), "validation_sha256": sha256(folder/"validation.json")})
        scored.append(report)
    summary = {"ensemble_sha256": session.checksum, "n_complexes": len(scored), "n_target_groups": len({x["target"] for x in scored}),
               "results": scored, "exclusions": exclusions, "prepared_exclusions": prepared["exclusions"]}
    write_json(directory/"summary.json", summary)
    rows = [{"pdb_id": r["pdb_id"], "component": r["component"], "target": r["target"], "prediction_pKd": r["prediction_pKd"],
             "residue_AP_4A": r["contacts"]["4.0"]["residue_ap"], "uniform_AP_4A": r["contacts"]["4.0"]["residue_uniform_ap"],
             "pair_l2p_AP_4A": r["contacts"]["4.0"]["pair_l2p_ap"], "gradient_AP_4A": r["gradient_residue_AP_4A"]} for r in scored]
    pd.DataFrame(rows).to_csv(directory/"panel_metrics.csv", index=False)
    return summary


def _structure_figure(folder, metadata, exported, residue, pair, distance, observed):
    from bindra.manuscript.figures import style, save, plt
    from matplotlib.ticker import MaxNLocator
    style()
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.7), layout="constrained", height_ratios=[1, 1.4])
    contact = (distance[observed] <= 4).any(1)
    positions = np.arange(len(residue))
    # Min-max affects this display only; statistics always use raw weights.
    scaled = (residue-residue.min())/max(float(np.ptp(residue)), np.finfo(float).eps)
    axes[0].plot(positions+1, scaled, color="#0072B2", lw=1)
    selected = positions[observed][contact]
    axes[0].scatter(selected+1, scaled[selected], color="#E69F00", s=10, zorder=3, label="Crystal contact ≤4 Å")
    axes[0].set(xlabel="Deposited construct residue", ylabel="Residue attention\n(min–max display)", title=f"{metadata['pdb_id']}–{metadata['component']} | {metadata['resolution']:.2f} Å | {int(observed.sum())} resolved residues")
    axes[0].legend(frameon=False, fontsize=8)
    im = axes[1].imshow(pair[observed].T, cmap="viridis", aspect="auto", vmin=0)
    y, x = np.where((distance[observed] <= 4).T)
    axes[1].scatter(x, y, s=3, edgecolors="white", facecolors="none", linewidths=.3)
    axes[1].set(xlabel="Resolved residue index (author-number mapping supplied)", ylabel="Ligand atom index")
    axes[1].xaxis.set_major_locator(MaxNLocator(6,integer=True))
    axes[1].yaxis.set_major_locator(MaxNLocator(6,integer=True))
    fig.colorbar(im, ax=axes[1], label="Derived attention contribution")
    save(fig, folder/"ensemble_iBAM_contacts", [folder/"mapping.json", folder/"validation.json", folder/"ibam_matrices.npz"],
         "Interpretable Binding Attention Map: equal mean of three frozen Davis models, last layer/mean heads. Residue salience uses ligand-to-protein attention. Min–max scaling is display-only. White outlines mark experimental crystal contacts; agreement is not a mechanism.")
    bond = np.load(folder/"ensemble_bond_map.npz")["matrix"]
    fig, ax = plt.subplots(figsize=(3.5, 3.), layout="constrained")
    image = ax.imshow(bond, cmap="viridis", vmin=0)
    ax.set(xlabel="Source physical token", ylabel="Receiving physical token", title=f"{metadata['component']} | ligand encoder bond map")
    ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))
    fig.colorbar(image, ax=ax, label="Attention weight")
    save(fig, folder/"ensemble_bond_map", [folder/"ensemble_bond_map.npz", folder/"validation.json"],
         "Last-layer ligand-only encoder attention averaged across heads and the three frozen models. Knowledge-node attention mass remains in numeric exports. This map is not a physical bond interaction or target-specific contact map.")


def run_cases(session, root):
    """Score already frozen case-study inputs; no training or test selection."""
    return {"fishing": run_fishing(session, root), "structures": run_structures(session, root)}


__all__ = ["CasePolicy", "classification_table", "choose_queries", "matched_decoys", "prepare_cases", "prepare_structures", "run_cases", "run_fishing", "run_structures", "screening_metrics", "grouped_bootstrap"]
