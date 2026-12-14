import math

import numpy as np
import pytest

from bindra.manuscript.followup_uncertainty import (
    ModelProvenance, PartitionRecords, audit_partition_isolation,
    disagreement_error_summary, ensemble_summary, evaluate_conformal,
    fit_simplex_weights, fit_split_conformal, risk_coverage_curve,
)


MEMBERS = ("seed-20261001", "seed-20261002", "seed-20261003")


def records(prefix, n=3):
    return PartitionRecords(tuple(f"{prefix}-{i}" for i in range(n)),
                            tuple(f"normalized-{prefix}-{i}" for i in range(n)))


def setup_partitions(ncal=19):
    train, valid, cal, test = records("train"), records("val"), records("cal", ncal), records("test")
    provenance = ModelProvenance.from_training("controlled-ensemble", "pKd", train)
    return train, valid, cal, test, provenance


def test_three_member_mean_and_sample_sd_preserve_pair_order():
    values = np.array([[1., 2., 3.], [3., 3., 3.]])
    result = ensemble_summary(values, member_ids=MEMBERS, prediction_pair_ids=("pair-z", "pair-a"), label_scale="pKd")
    np.testing.assert_allclose(result["prediction"], [2, 3])
    np.testing.assert_allclose(result["member_sample_sd"], [1, 0])
    assert result["pair_ids"] == ("pair-z", "pair-a")
    assert "uncalibrated" in result["spread_interpretation"]


def test_partition_audit_rejects_normalized_alias_even_different_source_id():
    train, valid, cal, test, _ = setup_partitions()
    alias = PartitionRecords(("new-source-ID",), (train.identity_keys[0],))
    with pytest.raises(ValueError, match="normalized pair identities"):
        audit_partition_isolation({"training": train, "validation": alias})
    assert audit_partition_isolation({"training": train, "validation": valid, "calibration": cal, "test": test})["isolated"]


def test_ridge_style_deterministic_simplex_fit_validation_only_and_strict_order():
    train, valid, cal, test, provenance = setup_partitions()
    target = np.array([1., 2., 3.])
    predictions = np.column_stack((target, target + 2, target - 1))
    result = fit_simplex_weights(predictions, target, member_ids=MEMBERS, prediction_pair_ids=valid.pair_ids,
                                 validation=valid, training=train, test=test, calibration=cal, provenance=provenance)
    assert sum(result.weights) == pytest.approx(1.)
    assert min(result.weights) >= 0
    assert result.validation_mse < 1e-10
    assert result.validation_mse <= result.equal_weight_validation_mse
    assert result.selection_partition == "validation"
    np.testing.assert_allclose(result.apply(predictions, member_ids=MEMBERS,
                                           prediction_pair_ids=test.pair_ids, label_scale="pKd"), target, atol=1e-5)
    with pytest.raises(ValueError, match="member ordering"):
        result.apply(predictions, member_ids=MEMBERS[::-1], prediction_pair_ids=test.pair_ids, label_scale="pKd")
    with pytest.raises(ValueError, match="label scale"):
        result.apply(predictions, member_ids=MEMBERS, prediction_pair_ids=test.pair_ids, label_scale="KIBA_score")


def test_weight_fitting_rejects_train_test_and_calibration_contamination():
    train, valid, cal, test, provenance = setup_partitions()
    kwargs = dict(member_ids=MEMBERS, prediction_pair_ids=valid.pair_ids, validation=valid,
                  training=train, test=test, calibration=cal, provenance=provenance)
    for name in ["training", "test", "calibration"]:
        changed = {**kwargs, name: valid}
        if name == "training":
            changed["provenance"] = ModelProvenance.from_training("bad", "pKd", valid)
        with pytest.raises(ValueError, match="partition overlap"):
            fit_simplex_weights(np.ones((3, 3)), np.ones(3), **changed)
    with pytest.raises(ValueError, match="ordering"):
        fit_simplex_weights(np.ones((3, 3)), np.ones(3), **{**kwargs, "prediction_pair_ids": valid.pair_ids[::-1]})


def test_training_digest_prevents_incorrect_declared_model_training():
    train, valid, cal, test, provenance = setup_partitions()
    with pytest.raises(ValueError, match="training partition digest"):
        fit_simplex_weights(np.ones((3, 3)), np.ones(3), member_ids=MEMBERS,
                            prediction_pair_ids=valid.pair_ids, validation=valid,
                            training=records("other"), test=test, provenance=provenance)


def test_finite_sample_conformal_uses_ceil_order_statistic_not_interpolation():
    train, valid, cal, test, provenance = setup_partitions(ncal=19)
    fit = fit_split_conformal(np.zeros(19), np.arange(1., 20.), prediction_pair_ids=cal.pair_ids,
                              calibration=cal, training=train, test=test, validation=valid, provenance=provenance)
    assert fit.order_statistic_rank == 18  # ceil((19+1)*0.9), one-indexed
    assert fit.radius == 18.
    result = evaluate_conformal(fit, np.zeros(3), [0., 18., 19.], prediction_pair_ids=test.pair_ids,
                                test=test, label_scale="pKd")
    assert result["empirical_coverage"] == pytest.approx(2 / 3)
    assert result["mean_interval_width"] == 36
    np.testing.assert_allclose(result["bounds"], [[-18, 18]] * 3)


def test_insufficient_calibration_is_explicitly_unbounded_not_clamped():
    train, _, cal, test, provenance = setup_partitions(ncal=4)
    fit = fit_split_conformal(np.zeros(4), np.ones(4), prediction_pair_ids=cal.pair_ids,
                              calibration=cal, training=train, test=test, provenance=provenance)
    assert fit.order_statistic_rank == 5
    assert math.isinf(fit.radius)
    assert fit.status == "insufficient_calibration_unbounded"
    assert fit.to_dict()["radius"] is None
    assert fit.to_dict()["unbounded_interval"]


def test_historical_fullpool_calibration_forbidden_even_if_claimed_new_partition():
    train, _, cal, test, _ = setup_partitions()
    provenance = ModelProvenance.from_training("historical", "pKd", train, historical_full_pool=True)
    with pytest.raises(ValueError, match="historical full-pool"):
        fit_split_conformal(np.zeros(19), np.zeros(19), prediction_pair_ids=cal.pair_ids,
                            calibration=cal, training=train, test=test, provenance=provenance)


def test_calibration_rejects_normalized_training_exposure_and_ineligible_provenance():
    train, _, cal, test, provenance = setup_partitions()
    exposed = PartitionRecords(cal.pair_ids, (*cal.identity_keys[:-1], train.identity_keys[0]))
    with pytest.raises(ValueError, match="partition overlap"):
        fit_split_conformal(np.zeros(19), np.zeros(19), prediction_pair_ids=exposed.pair_ids,
                            calibration=exposed, training=train, test=test, provenance=provenance)
    ineligible = ModelProvenance.from_training("not-independent", "pKd", train, calibration_eligible=False)
    with pytest.raises(ValueError, match="ineligible"):
        fit_split_conformal(np.zeros(19), np.zeros(19), prediction_pair_ids=cal.pair_ids,
                            calibration=cal, training=train, test=test, provenance=ineligible)


def test_conformal_cannot_silently_use_different_test_partition_or_order():
    train, _, cal, test, provenance = setup_partitions()
    fit = fit_split_conformal(np.zeros(19), np.ones(19), prediction_pair_ids=cal.pair_ids,
                              calibration=cal, training=train, test=test, provenance=provenance)
    with pytest.raises(ValueError, match="differs from frozen"):
        evaluate_conformal(fit, np.zeros(3), np.ones(3), prediction_pair_ids=records("new").pair_ids,
                           test=records("new"), label_scale="pKd")
    with pytest.raises(ValueError, match="ordering"):
        evaluate_conformal(fit, np.zeros(3), np.ones(3), prediction_pair_ids=test.pair_ids[::-1],
                           test=test, label_scale="pKd")


def test_risk_coverage_ties_use_identity_not_error_and_last_point_is_full_error():
    result = risk_coverage_curve([10, 1, 2], [0, 0, 0], [1, 0, 0], prediction_pair_ids=("z", "b", "a"))
    assert result["retained_pair_order"] == ["a", "b", "z"]
    np.testing.assert_allclose(result["coverage"], [1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(result["MSE"], [4, 2.5, 35])
    assert result["MAE"][-1] == pytest.approx(13 / 3)
    association = disagreement_error_summary([1, 2, 3], [0, 0, 0], [0, 1, 2])
    assert association["spearman_sd_absolute_error"] == pytest.approx(1)
    assert "not_calibration" in association["interpretation"]


def test_constant_disagreement_returns_no_spurious_correlation():
    assert disagreement_error_summary([1, 2], [0, 0], [0, 0])["pearson_sd_absolute_error"] is None
    with pytest.raises(ValueError, match="negative"):
        risk_coverage_curve([1], [0], [-1], prediction_pair_ids=("a",))


def test_three_distinct_members_and_unique_normalized_pairs_required():
    with pytest.raises(ValueError, match="distinct"):
        ensemble_summary([[1, 2, 3]], member_ids=("same", "same", "other"), prediction_pair_ids=("x",), label_scale="pKd")
    with pytest.raises(ValueError, match="replicated normalized"):
        PartitionRecords(("x", "y"), ("same-identity", "same-identity"))
