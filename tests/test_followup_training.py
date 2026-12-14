"""Actual small CPU fits across the immutable frozen-feature training seam."""
from dataclasses import replace
import inspect
import json

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript.followup_features import FrozenFeatureStore, SCHEMA, digest
from bindra.manuscript.followup_models import FollowupModelConfig
from bindra.manuscript import followup_training as training


@pytest.fixture(autouse=True)
def never_initialize_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CPU integration must not initialize CUDA"))


def data():
    frame = pd.DataFrame({"pair_id": [f"pair-{i:02}" for i in range(12)],
                          "smiles": ["C" * (1 + i % 4) for i in range(12)],
                          "sequence": ["ACDE"[:1 + i % 4] for i in range(12)],
                          "label": 5 + np.arange(12) / 4})
    frame.index = 13 + np.arange(12) * 3  # nonconsecutive, meaningful source order.
    return frame


def synthetic_store(frame, out):
    out.mkdir(parents=True)
    manifest = {"schema": SCHEMA, "protein_contract": {"frozen": True, "test_fixture": True},
                "ligand_checkpoint_sha256": "synthetic-untrained-fixture-not-a-study-cache"}
    (out / "manifest.json").write_text(json.dumps(manifest))
    for kind, field in (("protein", "sequence"), ("ligand", "smiles")):
        (out / kind).mkdir()
        for text in sorted(set(frame[field])):
            rng = torch.Generator().manual_seed(int(digest(text)[:8], 16))
            payload = {"schema": SCHEMA, "input_sha256": digest(text),
                       "encoder_identity": manifest["protein_contract"] if kind == "protein"
                           else manifest["ligand_checkpoint_sha256"]}
            if kind == "protein":
                payload["features"] = torch.randn(len(text), 12, generator=rng)
            else:
                n = len(text) + 2
                payload.update(tokens=torch.randn(n, 8, generator=rng),
                               physical_mask=torch.arange(n) < n - 2,
                               graph_states=torch.randn(24, generator=rng))
            torch.save(payload, out / kind / (digest(text) + ".pt"))
    return FrozenFeatureStore(out)


def model_config(scale="pKd"):
    return FollowupModelConfig(arm="G", label_scale=scale, protein_dim=12, ligand_dim=8,
        graph_components=(8, 8, 8), model_dim=24, cross_attention_heads=4,
        film_bottleneck=24, pool_heads=2, score_hidden=16, dropout=.2)


def fit_config():
    return training.FitConfig(seed=77, learning_rate=1e-3, effective_batch=4,
        physical_batch=2, max_epochs=2, patience=3, compile_segments=False)


def assert_tree_equal(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


def test_actual_two_epoch_interruption_resumes_optimizer_rng_and_weights(tmp_path, monkeypatch):
    frame = data(); store = synthetic_store(frame, tmp_path / "features")
    train, val = frame.iloc[:6], frame.iloc[6:9]
    cfg, fit_cfg = model_config(), fit_config()
    training.fit(cfg, store, train, val, tmp_path / "continuous", config=fit_cfg)
    original_save = training.atomic_torch_save
    def interrupt_before_second_epoch_save(payload, path):
        if path.name == "last.pt" and payload["epoch"] == 2:
            raise InterruptedError("simulated interruption after first committed epoch")
        return original_save(payload, path)
    monkeypatch.setattr(training, "atomic_torch_save", interrupt_before_second_epoch_save)
    with pytest.raises(InterruptedError):
        training.fit(cfg, store, train, val, tmp_path / "resumed", config=fit_cfg)
    assert not (tmp_path / "resumed/complete.json").exists()
    monkeypatch.setattr(training, "atomic_torch_save", original_save)
    training.fit(cfg, store, train, val, tmp_path / "resumed", config=fit_cfg)
    a = torch.load(tmp_path / "continuous/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/last.pt", weights_only=False)
    assert a["epoch"] == b["epoch"] == 2
    assert_tree_equal(a["model"], b["model"])
    assert_tree_equal(a["optimizer"], b["optimizer"])
    assert a["best"] == b["best"] and a["best_epoch"] == b["best_epoch"]
    assert [x["training_normalized_loss"] for x in a["history"]] == [
        x["training_normalized_loss"] for x in b["history"]]


def test_completed_fit_resume_and_config_data_scale_mismatch_rejection(tmp_path):
    frame = data(); store = synthetic_store(frame, tmp_path / "features")
    train, val = frame.iloc[:6], frame.iloc[6:9]
    cfg, fit_cfg = model_config(), fit_config()
    output = tmp_path / "fit"
    first = training.fit(cfg, store, train, val, output, config=fit_cfg)
    assert training.fit(cfg, store, train, val, output, config=fit_cfg) == first
    for altered in (replace(fit_cfg, learning_rate=3e-4), replace(fit_cfg, seed=78)):
        with pytest.raises(ValueError, match="mismatch"):
            training.fit(cfg, store, train, val, output, config=altered)
    changed = train.copy(); changed.iloc[0, changed.columns.get_loc("label")] += .001
    with pytest.raises(ValueError, match="mismatch"):
        training.fit(cfg, store, changed, val, output, config=fit_cfg)
    with pytest.raises(ValueError, match="mismatch"):
        training.fit(replace(cfg, label_scale="KIBA_score"), store, train, val, output, config=fit_cfg)
    # Canonical pair-id ordering deliberately makes equivalent permutations the
    # same resumable run; prediction order is separately restored at export.
    assert training.fit(cfg, store, train.iloc[::-1], val.iloc[::-1], output,
                        config=fit_cfg) == first


@pytest.mark.parametrize("scale", ["pKd", "KIBA_score"])
def test_predictions_restore_caller_order_and_explicit_train_only_normalization(tmp_path, scale):
    frame = data(); store = synthetic_store(frame, tmp_path / "features")
    train, val = frame.iloc[:6], frame.iloc[6:9]
    checkpoint = training.fit(model_config(scale), store, train, val, tmp_path / "fit", config=fit_config())
    model, saved = training.load_predictor(checkpoint)
    assert model.config.label_scale == scale
    assert saved["normalization"]["mean"] == train.label.mean()
    assert saved["normalization"]["sd"] == train.label.std(ddof=0)
    assert saved["normalization"]["output_scale"] == "raw"
    ordered = training.predict(model, store, frame, batch_size=2)
    shuffled = frame.iloc[[11, 2, 5, 8, 1, 7, 4, 0, 3, 9, 6, 10]]
    reordered = training.predict(model, store, shuffled, batch_size=3)
    lookup = dict(zip(frame.pair_id, ordered))
    np.testing.assert_allclose(reordered, [lookup[x] for x in shuffled.pair_id], rtol=1e-6, atol=1e-7)
    predicted = training.predict(model, store, val)
    mse = np.mean((predicted - val.label.to_numpy()) ** 2)
    assert np.isclose(mse, saved["best"], rtol=1e-6, atol=1e-7)
    assert "test" not in inspect.signature(training.fit).parameters


def test_fixed_duration_refit_rejects_selection_labels_and_keeps_last_epoch(tmp_path):
    frame = data(); store = synthetic_store(frame, tmp_path / "features")
    cfg = replace(fit_config(), fixed_epochs=2)
    with pytest.raises(ValueError, match="cannot select"):
        training.fit(model_config(), store, frame.iloc[:6], frame.iloc[6:9],
                     tmp_path / "bad", config=cfg)
    checkpoint = training.fit(model_config(), store, frame.iloc[:9], None, tmp_path / "fixed", config=cfg)
    _, saved = training.load_predictor(checkpoint)
    assert saved["epoch"] == saved["best_epoch"] == 2
    assert saved["identity"]["validation_sha256"] is None
    assert all(x["validation_mse"] is None for x in saved["history"])


def test_store_checks_encoder_identity_before_cached_feature_use(tmp_path):
    frame = data(); store = synthetic_store(frame, tmp_path / "features")
    first = frame.smiles.iloc[0]
    path = store.directory / "ligand" / (digest(first) + ".pt")
    cached = torch.load(path, weights_only=False)
    cached["encoder_identity"] = "Davis-adapted-checkpoint-not-the-original-pretraining"
    torch.save(cached, path)
    with pytest.raises(ValueError, match="encoder identity"):
        store.batch(frame.iloc[:1], "cpu")
