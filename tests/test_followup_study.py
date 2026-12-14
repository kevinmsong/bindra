"""Follow-up dependency, exhaustive split joins, and read-only baseline audits."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from bindra.manuscript import followup_study as study


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predecessor(root, *, alive=False, fits=18, docking=True):
    needed = ("verify", "prepare", "structures", "exposure", "fishing", "cache", "generator", "docking", "report")
    write(root / "status.json", {"state": "complete", "pid": 424242,
        "steps": {x: {"state": "complete"} for x in needed}})
    write(root / "docking/summary.json", {"generated_assessment_complete": docking})
    from bindra.manuscript.generator_schedule import required_runs
    for arm, seed in required_runs(root/'generator')[:fits]:
        write(root / f"generator/{arm}/seed-{seed}/complete.json", {"test_fixture": True})
    return root


def test_gate_requires_worker_exit_and_all_fits_docking_and_report(tmp_path, monkeypatch):
    import psutil
    root = predecessor(tmp_path / "old")
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: False)
    assert study.predecessor_gate(root)["passed"]
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    blocked = study.predecessor_gate(root)
    assert not blocked["passed"] and blocked["worker_alive"]
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: False)
    (root / "generator/target_shuffled/seed-20261003/complete.json").unlink()
    assert not study.predecessor_gate(root)["passed"]
    write(root / "generator/target_shuffled/seed-20261003/complete.json", {})
    write(root / "docking/summary.json", {"generated_assessment_complete": False})
    assert not study.predecessor_gate(root)["passed"]
    write(root / "docking/summary.json", {"generated_assessment_complete": True})
    state = json.loads((root / "status.json").read_text())
    state["steps"]["report"]["state"] = "running"
    write(root / "status.json", state)
    assert study.predecessor_gate(root)["incomplete_steps"] == ["report"]


def test_gpu_gate_refuses_active_predecessor_before_gpu_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("dependency checks must not initialize CUDA"))
    gate = {"passed": False, "worker_alive": True, "predecessor_state": "running"}
    monkeypatch.setattr(study, "predecessor_gate", lambda: gate)
    with pytest.raises(RuntimeError, match="deferred"):
        study.require_gpu_gate(tmp_path, wait=False)
    assert json.loads((tmp_path / "dependency.json").read_text()) == gate


def test_worker_lock_recovers_dead_pid_and_rejects_live_or_invalid_owner(tmp_path, monkeypatch):
    import os
    import psutil
    path=tmp_path/'worker.lock'
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:pid==os.getpid())
    path.write_text('424242')
    study.acquire_worker_lock(path)
    assert path.read_text()==str(os.getpid())
    with pytest.raises(RuntimeError,match='already exists'):study.acquire_worker_lock(path)
    path.write_text('invalid')
    with pytest.raises(RuntimeError,match='unreadable'):study.acquire_worker_lock(path)


def test_training_device_auto_uses_large_gpu_not_ordinal_zero(monkeypatch):
    import bindra.runtime.device as devices
    calls=[]
    monkeypatch.setattr(devices,'select_device',lambda requirement:torch.device('cuda:1'))
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(
        total_memory=(16 if device.index==1 else 4)*1024**3,name='RTX5060Ti' if device.index==1 else 'T1200'))
    monkeypatch.setattr(torch.cuda,'set_device',lambda device:calls.append(device))
    monkeypatch.setattr(torch.cuda,'_lazy_init',lambda:pytest.fail('mocked selection must not initialize CUDA'))
    assert study.resolve_device()==torch.device('cuda:1')
    assert calls==[torch.device('cuda:1')]
    with pytest.raises(ValueError,match='less than 12 GiB'):study.resolve_device('cuda:0')
    assert len(calls)==1
    assert study.resolve_device('cpu')==torch.device('cpu')


def split_fixture(root):
    folder = root / "data/davis/cold_both"
    folder.mkdir(parents=True)
    frame = pd.DataFrame({"pair_id": ["a", "b", "c", "d", "e"],
        "label": [5., 6., 7., 8., 9.], "smiles": ["C"] * 5, "sequence": ["A"] * 5})
    frame.to_parquet(folder.parent / "pairs.parquet", index=False)
    assignments = pd.DataFrame({"pair_id": ["d", "c", "a", "b"],
                               "partition": ["test", "cal", "train", "val"],
                               "full_train": [False, False, True, False]})
    assignments.to_parquet(folder / "assignments.parquet", index=False)
    pd.DataFrame({"pair_id": ["e"], "exclusion_reason": ["cold_both_cross_partition_edge"]}).to_parquet(
        folder / "exclusions.parquet", index=False)
    write(folder / "manifest.json", {"scale": "pKd", "calibration_eligible": True})
    return folder


def test_frames_preserve_source_order_and_quarantine_cross_partition_edges(tmp_path):
    split_fixture(tmp_path)
    joined, manifest = study.frames(tmp_path, "davis", "cold_both")
    assert joined.pair_id.tolist() == ["a", "b", "c", "d", "e"]
    assert joined.partition.tolist() == ["train", "val", "cal", "test", "quarantine"]
    assert joined.loc[joined.pair_id.eq("e"), "exclusion_reason"].item() == "cold_both_cross_partition_edge"
    assert joined.loc[joined.pair_id.eq("e"), "full_train"].item() is False
    assert manifest["scale"] == "pKd"


@pytest.mark.parametrize("problem", ["missing", "overlap", "unknown"])
def test_frames_reject_nonexhaustive_or_contradictory_assignments(tmp_path, problem):
    folder = split_fixture(tmp_path)
    path = folder / "exclusions.parquet"
    if problem == "missing":
        pd.DataFrame({"pair_id": [], "exclusion_reason": []}).to_parquet(path, index=False)
    elif problem == "overlap":
        pd.DataFrame({"pair_id": ["a", "e"], "exclusion_reason": ["bad", "edge"]}).to_parquet(path, index=False)
    else:
        pd.DataFrame({"pair_id": ["e", "unknown"], "exclusion_reason": ["edge", "bad"]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="exhaustive|excluded"):
        study.frames(tmp_path, "davis", "cold_both")


def audit_fixture(tmp_path, monkeypatch):
    import bindra.ensemble as ensemble
    import bindra.manuscript.protocol as protocol
    import bindra.manuscript.followup_features as features
    source = tmp_path / "original"
    source.mkdir()
    labels = np.linspace(5., 9., 5010)
    error = np.sqrt(.19841386274130873)
    base = labels + error
    members = []
    arrays = [base - .125, base, base + .125]
    for i, predicted in enumerate(arrays):
        checkpoint = source / f"member-{i}.pt"
        checkpoint.write_bytes(f"fixed original checkpoint{i}".encode())
        prediction_path = source / f"member-{i}.parquet"
        pd.DataFrame({"pair_id": np.arange(5010), "label": labels,
                      "predicted": predicted}).to_parquet(prediction_path, index=False)
        members.append({"path": str(checkpoint), "sha256": sha(checkpoint),
                        "predictions": str(prediction_path), "predictions_sha256": sha(prediction_path)})
    directory = source / "verification"
    directory.mkdir()
    pd.DataFrame({"pair_id": np.arange(5010), "label": labels,
                  "predicted": np.mean(arrays, axis=0)}).to_parquet(
        directory / "ensemble_test_predictions.parquet", index=False)
    write(directory / "complete.json", {"ensemble_sha256": "original-ensemble-id",
        "members": [{"passed": True, "tolerance": "one-BF16-ULP"}] * 3})
    pretrain = source / "pretraining.pt"
    torch.save({"epoch": 5}, pretrain)
    manifest = {"sha256": "original-ensemble-id", "members": members}
    def verified_freeze(*args, **kw):
        for member in members:
            if sha(member["path"]) != member["sha256"]:
                raise ValueError("original checkpoint changed")
        return manifest
    monkeypatch.setattr(ensemble, "freeze_ensemble", verified_freeze)
    benchmark = SimpleNamespace(test=np.random.default_rng(7).permutation(5010),
        frame=pd.DataFrame({"pair_id": np.arange(5010), "label": labels}))
    monkeypatch.setattr(protocol, "load_benchmark", lambda name: benchmark)
    monkeypatch.setattr(features, "PRETRAIN", pretrain)
    monkeypatch.setattr(study, "PREDECESSOR", source)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("audit must stay on CPU"))
    return source, manifest


def test_audit_preserves_original_files_and_unsorted_official_test_identity(tmp_path, monkeypatch):
    source, manifest = audit_fixture(tmp_path, monkeypatch)
    original = {str(x.relative_to(source)): sha(x) for x in source.rglob("*") if x.is_file()}
    result = study.audit(tmp_path / "followup")
    assert result["verified_pairs"] == 5010
    assert result["historical_ensemble_sha256"] == manifest["sha256"]
    assert "not bitwise" in result["reproduction_note"]
    assert {str(x.relative_to(source)): sha(x) for x in source.rglob("*") if x.is_file()} == original
    assert np.isclose(result["metrics"]["mse"], .19841386274130873, atol=1e-12, rtol=0)


def test_audit_rejects_member_prediction_checksum_tampering(tmp_path, monkeypatch):
    _, manifest = audit_fixture(tmp_path, monkeypatch)
    path = Path(manifest["members"][0]["predictions"])
    altered = pd.read_parquet(path)
    altered.loc[0, "predicted"] += .01
    altered.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="checksum|prediction.*changed"):
        study.audit(tmp_path / "followup")


def test_audit_rejects_label_drift_even_if_scalar_mse_is_preserved(tmp_path, monkeypatch):
    source, manifest = audit_fixture(tmp_path, monkeypatch)
    shifted_members = []
    for member in manifest["members"]:
        member_path = Path(member["predictions"])
        shifted = pd.read_parquet(member_path)
        shifted["label"] += .001
        shifted["predicted"] += .001
        shifted_members.append(shifted.predicted.to_numpy())
        shifted.to_parquet(member_path, index=False)
        member["predictions_sha256"] = sha(member_path)
    path = source / "verification/ensemble_test_predictions.parquet"
    altered = pd.read_parquet(path)
    altered["label"] += .001
    # Preserve arithmetic and the reported MSE deliberately: source benchmark
    # labels, rather than a matching scalar, must establish correct label scale.
    altered["predicted"] = np.mean(shifted_members, axis=0)
    altered.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="label|arithmetic"):
        study.audit(tmp_path / "followup")
