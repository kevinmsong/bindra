"""Validation-only ensembles and independently calibrated follow-up models.

Member spread is descriptive, not a calibrated interval. Partition records
include both source pair IDs and normalized chemical/sequence pair identities
so aliases cannot bypass isolation checks. Warm-start protocols may share
individual entities; their *pairs* must remain disjoint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr


def ordered_ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class PartitionRecords:
    """Ordered pair IDs and canonical chemical-parent/exact-sequence pair keys.

    Identity keys must be produced from normalized identities upstream, not
    copied from source pair IDs. This audit does not establish a cold-drug or
    scaffold split; those stronger entity exclusions are separate split tests.
    """
    pair_ids: tuple[str, ...]
    identity_keys: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "pair_ids", tuple(self.pair_ids))
        object.__setattr__(self, "identity_keys", tuple(self.identity_keys))
        if len(self.pair_ids) != len(self.identity_keys):
            raise ValueError("pair IDs and normalized pair identities must have matching lengths")
        if any(not isinstance(x, str) or not x for x in (*self.pair_ids, *self.identity_keys)):
            raise ValueError("partition identities must be nonempty strings")
        if len(set(self.pair_ids)) != len(self.pair_ids):
            raise ValueError("duplicate source pair IDs inside partition")
        if len(set(self.identity_keys)) != len(self.identity_keys):
            raise ValueError("replicated normalized pairs require aggregation before uncertainty analysis")

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(
            {"pair_ids": self.pair_ids, "identity_keys": self.identity_keys},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit_partition_isolation(partitions: Mapping[str, PartitionRecords]) -> dict:
    """Reject shared IDs or aliased normalized pairs across any supplied sets."""
    if not partitions:
        raise ValueError("partition audit requires explicit records")
    names = list(partitions)
    for name, records in partitions.items():
        if not isinstance(records, PartitionRecords):
            raise ValueError(f"{name}: PartitionRecords required")
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            left, right = partitions[name], partitions[other]
            shared_ids = set(left.pair_ids) & set(right.pair_ids)
            shared_keys = set(left.identity_keys) & set(right.identity_keys)
            if shared_ids or shared_keys:
                raise ValueError(f"partition overlap {name}/{other}: {len(shared_ids)} pair IDs; "
                                 f"{len(shared_keys)} normalized pair identities")
    return {"isolated": True, "rule": "source_pair_ID_and_normalized_chemical_sequence_pair",
            "partitions": {name: {"n": len(records.pair_ids), "sha256": records.digest,
                                  "ordered_pair_ids_sha256": ordered_ids_sha256(records.pair_ids)}
                           for name, records in partitions.items()}}


@dataclass(frozen=True)
class ModelProvenance:
    model_id: str
    label_scale: str
    training_partition_sha256: str
    historical_full_pool: bool = False
    calibration_eligible: bool = True

    @classmethod
    def from_training(cls, model_id: str, label_scale: str, training: PartitionRecords,
                      *, historical_full_pool: bool = False, calibration_eligible: bool = True):
        return cls(model_id, label_scale, training.digest, historical_full_pool, calibration_eligible)


def _provenance(provenance: ModelProvenance, training: PartitionRecords):
    if not isinstance(provenance, ModelProvenance) or not provenance.model_id or not provenance.label_scale:
        raise ValueError("explicit model identity, label scale, and training provenance required")
    if provenance.training_partition_sha256 != training.digest:
        raise ValueError("model training partition digest mismatch")
    if not training.pair_ids:
        raise ValueError("training partition cannot be empty")


def _vector(values, name: str):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected nonempty finite one-dimensional array")
    return result


def _members(predictions, member_ids: Sequence[str], prediction_pair_ids: Sequence[str]):
    values = np.asarray(predictions, dtype=float)
    ids = tuple(member_ids)
    pairs = tuple(prediction_pair_ids)
    if len(ids) != 3 or len(set(ids)) != 3 or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("three distinct trained-member identities required")
    if values.shape != (len(pairs), 3) or not len(pairs) or not np.isfinite(values).all():
        raise ValueError("member predictions must be finite [n_pairs,3] in declared order")
    if len(set(pairs)) != len(pairs) or any(not isinstance(i, str) or not i for i in pairs):
        raise ValueError("prediction pair IDs must be unique and nonempty")
    return values, ids, pairs


def _prediction_order(pair_ids, partition: PartitionRecords):
    if tuple(pair_ids) != partition.pair_ids:
        raise ValueError("prediction pair ordering does not match frozen partition")


def ensemble_summary(member_predictions, *, member_ids, prediction_pair_ids, label_scale: str) -> dict:
    """Fixed arithmetic mean and sample SD (ddof=1), not calibrated uncertainty."""
    values, ids, pairs = _members(member_predictions, member_ids, prediction_pair_ids)
    if not label_scale:
        raise ValueError("label scale is required")
    return {"prediction": values.mean(1), "member_sample_sd": values.std(1, ddof=1),
            "member_predictions": values.copy(), "member_ids": ids, "pair_ids": pairs,
            "label_scale": label_scale, "aggregation": "equal_weight_arithmetic_mean",
            "spread_interpretation": "descriptive_uncalibrated_member_disagreement"}


@dataclass(frozen=True)
class EnsembleWeights:
    member_ids: tuple[str, ...]
    weights: tuple[float, ...]
    label_scale: str
    validation_partition_sha256: str
    validation_mse: float
    equal_weight_validation_mse: float
    model_id: str
    partition_audit: dict
    selection_partition: str = "validation"

    def apply(self, predictions, *, member_ids, prediction_pair_ids, label_scale: str) -> np.ndarray:
        values, ids, _ = _members(predictions, member_ids, prediction_pair_ids)
        if ids != self.member_ids:
            raise ValueError("member ordering mismatch; reorder predictions explicitly")
        if label_scale != self.label_scale:
            raise ValueError("prediction label scale mismatch")
        return values @ np.asarray(self.weights)

    def to_dict(self):
        return asdict(self)


def fit_simplex_weights(
    member_predictions, labels, *, member_ids, prediction_pair_ids,
    validation: PartitionRecords, training: PartitionRecords, test: PartitionRecords,
    provenance: ModelProvenance, calibration: PartitionRecords | None = None,
) -> EnsembleWeights:
    """Fit nonnegative sum-to-one weights using only validation labels.

    All participating seed models must have the declared training partition.
    No test/calibration labels are accepted by this interface. Explicitly
    provide every held-out partition to audit aliases and source IDs.
    """
    _provenance(provenance, training)
    partitions = {"training": training, "validation": validation, "test": test}
    if calibration is not None:
        partitions["calibration"] = calibration
    audit = audit_partition_isolation(partitions)
    values, ids, pairs = _members(member_predictions, member_ids, prediction_pair_ids)
    _prediction_order(pairs, validation)
    target = _vector(labels, "validation labels")
    if len(target) != len(values) or not test.pair_ids:
        raise ValueError("validation label count mismatch or missing held-out test provenance")
    objective = lambda weights: float(np.mean((values @ weights - target) ** 2))
    gradient = lambda weights: 2 * values.T @ (values @ weights - target) / len(target)
    initial = np.full(3, 1 / 3)
    fitted = minimize(objective, initial, jac=gradient, method="SLSQP", bounds=[(0, 1)] * 3,
                      constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1),
                                   "jac": lambda w: np.ones(3)},
                      options={"ftol": 1e-12, "maxiter": 2000})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"simplex weight fit failed: {fitted.message}")
    weights = np.maximum(fitted.x, 0)
    weights /= weights.sum()
    if objective(weights) > objective(initial) + 1e-9:
        raise RuntimeError("simplex optimizer worsened the equal-weight validation objective")
    return EnsembleWeights(ids, tuple(float(x) for x in weights), provenance.label_scale,
                           validation.digest, objective(weights), objective(initial),
                           provenance.model_id, audit)


@dataclass(frozen=True)
class ConformalCalibration:
    coverage: float
    radius: float
    n_calibration: int
    order_statistic_rank: int
    label_scale: str
    model_id: str
    calibration_partition_sha256: str
    test_partition_sha256: str
    partition_audit: dict
    status: str
    method: str = "split_conformal_absolute_residual_finite_sample_corrected"

    def intervals(self, predictions, *, label_scale: str):
        if label_scale != self.label_scale:
            raise ValueError("prediction label scale mismatch")
        values = _vector(predictions, "predictions")
        return np.column_stack((values - self.radius, values + self.radius))

    def to_dict(self):
        data = asdict(self)
        # Strict JSON exports cannot represent infinity. Keep the unbounded
        # state explicit rather than substituting a fabricated finite radius.
        if not math.isfinite(data["radius"]):
            data["radius"] = None
            data["unbounded_interval"] = True
        return data


def fit_split_conformal(
    calibration_predictions, labels, *, prediction_pair_ids,
    calibration: PartitionRecords, training: PartitionRecords, test: PartitionRecords,
    provenance: ModelProvenance, validation: PartitionRecords | None = None,
    coverage: float = 0.90,
) -> ConformalCalibration:
    """Fit symmetric marginal intervals on genuinely unseen calibration pairs.

    Radius is sorted absolute residual k=ceil((n+1)*coverage), one-indexed.
    When k>n, the finite-sample-valid interval is unbounded and is explicitly
    marked insufficient. No interpolation or n-th-value clamping is used.
    Exchangeability is required; cold/domain shift can violate coverage.
    """
    _provenance(provenance, training)
    if provenance.historical_full_pool:
        raise ValueError("historical full-pool ensemble calibration is forbidden")
    if not provenance.calibration_eligible:
        raise ValueError("model provenance declares calibration ineligible")
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie in (0,1)")
    partitions = {"training": training, "calibration": calibration, "test": test}
    if validation is not None:
        partitions["validation"] = validation
    audit = audit_partition_isolation(partitions)
    _prediction_order(prediction_pair_ids, calibration)
    prediction = _vector(calibration_predictions, "calibration predictions")
    target = _vector(labels, "calibration labels")
    if len(prediction) != len(target) or len(prediction) != len(calibration.pair_ids) or not test.pair_ids:
        raise ValueError("calibration observation count mismatch or missing test provenance")
    residuals = np.abs(target - prediction)
    rank = math.ceil((len(residuals) + 1) * coverage)
    radius = float(np.partition(residuals, rank - 1)[rank - 1]) if rank <= len(residuals) else math.inf
    return ConformalCalibration(float(coverage), radius, len(residuals), rank,
                                provenance.label_scale, provenance.model_id, calibration.digest,
                                test.digest, audit,
                                "fitted" if math.isfinite(radius) else "insufficient_calibration_unbounded")


def evaluate_conformal(calibration: ConformalCalibration, predictions, labels, *,
                       prediction_pair_ids, test: PartitionRecords, label_scale: str) -> dict:
    """Evaluate only the previously declared, frozen test partition."""
    if test.digest != calibration.test_partition_sha256:
        raise ValueError("test partition differs from frozen calibration audit")
    _prediction_order(prediction_pair_ids, test)
    target = _vector(labels, "test labels")
    bounds = calibration.intervals(predictions, label_scale=label_scale)
    if len(target) != len(bounds) or len(target) != len(test.pair_ids):
        raise ValueError("test prediction/label count mismatch")
    covered = (target >= bounds[:, 0]) & (target <= bounds[:, 1])
    width = bounds[:, 1] - bounds[:, 0]
    return {"n": len(target), "nominal_coverage": calibration.coverage,
            "empirical_coverage": float(covered.mean()), "mean_interval_width": float(width.mean()),
            "median_interval_width": float(np.median(width)), "label_scale": label_scale,
            "calibration_status": calibration.status, "bounds": bounds, "covered": covered,
            "interpretation": "marginal_split_conformal; coverage_not_guaranteed_under_distribution_shift"}


def disagreement_error_summary(predictions, labels, member_sample_sd) -> dict:
    prediction, target, spread = (_vector(x, name) for x, name in
                                  [(predictions, "predictions"), (labels, "labels"),
                                   (member_sample_sd, "member sample SD")])
    if len({len(prediction), len(target), len(spread)}) != 1 or np.any(spread < 0):
        raise ValueError("length mismatch or negative disagreement")
    error = np.abs(prediction - target)
    variable = bool(len(error) > 1 and
                    not np.allclose(error, error.mean(), rtol=1e-12, atol=1e-14) and
                    not np.allclose(spread, spread.mean(), rtol=1e-12, atol=1e-14))
    return {"n": len(error), "MAE": float(error.mean()), "mean_member_sample_sd": float(spread.mean()),
            "pearson_sd_absolute_error": float(pearsonr(spread, error).statistic) if variable else None,
            "spearman_sd_absolute_error": float(spearmanr(spread, error).statistic) if variable else None,
            "interpretation": "descriptive_association_not_calibration"}


def risk_coverage_curve(predictions, labels, member_sample_sd, *, prediction_pair_ids) -> dict:
    """Retain lowest-disagreement examples; report prefix MSE/RMSE/MAE.

    Tie order is deterministic by pair identity, independent of error. These
    post-hoc curves never choose training hyperparameters or test thresholds.
    """
    prediction, target, spread = (_vector(x, name) for x, name in
                                  [(predictions, "predictions"), (labels, "labels"),
                                   (member_sample_sd, "member sample SD")])
    pairs = tuple(prediction_pair_ids)
    n = len(prediction)
    if len(target) != n or len(spread) != n or len(pairs) != n or len(set(pairs)) != n or np.any(spread < 0):
        raise ValueError("risk-coverage identities/length mismatch or negative disagreement")
    if any(not isinstance(i, str) or not i for i in pairs):
        raise ValueError("risk-coverage requires stable nonempty pair IDs")
    order = np.lexsort((np.asarray(pairs), spread))
    error = prediction[order] - target[order]
    retained = np.arange(1, n + 1)
    mse = np.cumsum(error ** 2) / retained
    return {"coverage": retained / n, "retained_n": retained,
            "MSE": mse, "RMSE": np.sqrt(mse), "MAE": np.cumsum(np.abs(error)) / retained,
            "mean_member_sample_sd": np.cumsum(spread[order]) / retained,
            "retained_pair_order": [pairs[i] for i in order],
            "ranking": "ascending_member_sample_sd_then_pair_ID",
            "interpretation": "descriptive_risk_coverage_not_calibrated_probability"}
