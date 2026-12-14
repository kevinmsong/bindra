"""Read-only live metadata and bounded HTTP contract, without a permanent server."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from bindra.manuscript import followup_dashboard as dashboard


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def fixture(tmp_path):
    root, old = tmp_path / "followup", tmp_path / "original"
    write(root / "status.json", {"state": "running", "active_stage": "train/davis/warm",
        "steps": {"audit": {"state": "complete"}, "prepare/davis": {"state": "complete"},
                  "prepare/kiba": {"state": "running"}}})
    write(old / "status.json", {"state": "running", "active_step": "cache", "pid": 123})
    write(old / "generator/condition_cache/progress.json", {"member": 2, "members": 3,
                                                            "completed": 25, "total": 100})
    write(root / "audit/complete.json", {"verified_pairs": 5010,
        "metrics": {"mse": .19841386274130873, "concordance_index": .9071446173044428}})
    write(root / "data/davis/warm/manifest.json", {"scale": "pKd", "calibration_eligible": False,
        "counts": {"train": 20, "val": 5, "cal": 0, "test": 5}, "excluded_count": 0})
    write(root / "experiments/davis/warm/selection.json", {"final_arms": ["E", "F", "C-matched"],
                                                         "alternative": "F"})
    active = root / "experiments/davis/warm/E/seed-20261001"
    write(active / "manifest.json", {"fit_config": {"seed": 20261001, "max_epochs": 200,
        "patience": 15, "learning_rate": .0003}, "model_config": {"dropout": .1}})
    write(active / "progress.json", {"epoch": 2, "epochs": 200, "batch": 12,
                                     "batches": 80, "patience": 1})
    write(active / "history.json", {"history": [{"validation_mse": .3, "pairs_per_second": 122.5}]})
    write(root / "experiments/davis/warm/E/tuning/configuration-00/complete.json",
          {"best_epoch": 12, "best_validation_mse": .245})
    write(root / "experiments/davis/warm/E/seed-20261002/complete.json",
          {"best_epoch": 10, "best_validation_mse": .25})
    write(root / "features/davis/complete.json", {"proteins": 379, "ligands": 68})
    write(root / "acceptance.json", {"manuscript_ready": False, "pending_figure_reviews": ["figure.pdf"]})
    return root, old


def test_snapshot_current_fit_predecessor_and_numeric_metrics(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: True)
    data = dashboard.snapshot(root, predecessor=old)
    assert data["historical_davis"]["mse"] == .19841386274130873
    assert isinstance(data["historical_davis"]["concordance_index"], float)
    assert data["dependency"]["passed"] is False
    assert data["predecessor"]["cache"]["overall_completed"] == 125
    assert data["predecessor"]["cache"]["overall_total"] == 300
    assert data["counts"]["completed_final_fits"] == 1
    assert data["counts"]["completed_tuning_fits"] == 1
    assert data["counts"]["completed_feature_datasets"] == 1
    active = data["active_fit"]
    assert active["arm"] == "E" and active["seed"] == 20261001
    assert active["epoch"] == 2 and active["patience"] == 1
    assert active["best_validation_mse"] == .3
    assert active["throughput_pairs_per_second"] == 122.5
    assert data["artifact_review"]["pending_figures"] == 1
    prepared = next(s for s in data["stages"] if s["name"] == "prepare")
    assert prepared["state"] == "running" and prepared["completed"] == 1


def test_confirmation_is_separate_from_tuning_and_final_fits(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    write(root/'selection_replication_amendment.json', {'synthetic_metadata_fixture': True})
    state=json.loads((root/'status.json').read_text())
    state['active_stage']='confirm/davis/warm'
    state['steps']['confirm/davis/warm']={'state':'running'}
    write(root/'status.json',state)
    base=root/'experiments/davis/warm/validation_confirmation'
    write(base/'progress.json', {'state':'running','completed_seed_scores':1})
    write(base/'F/seed-20261002/manifest.json', {'fit_config':{'seed':20261002,'max_epochs':200,'patience':15},'model_config':{'dropout':.1}})
    write(base/'F/seed-20261002/progress.json', {'epoch':2,'batch':3,'batches':10})
    write(base/'E/seed-20261003/complete.json', {'best_epoch':4,'best_validation_mse':.3})
    monkeypatch.setattr(dashboard,'_pid_alive',lambda pid:False)
    data=dashboard.snapshot(root,predecessor=old)
    assert data['active_fit']['kind']=='confirmation' and data['active_fit']['arm']=='F'
    assert data['counts']['completed_confirmation_fits']==1
    assert data['counts']['planned_confirmation_fits']==16
    assert data['counts']['completed_tuning_fits']==1
    assert data['counts']['completed_final_fits']==1
    assert next(row for row in data['stages'] if row['name']=='confirm')['state']=='running'
    assert len(data["protocols"]) == 15
    json.dumps(data, allow_nan=False)


def test_snapshot_is_live_and_never_opens_binary_draw_or_tensor_files(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: False)
    binary = root / "experiments/davis/warm/E/seed-20261001/best.pt"
    binary.write_bytes(b"not a real tensor file; dashboard must not load it")
    first = dashboard.snapshot(root, predecessor=old)
    write(old / "generator/condition_cache/progress.json", {"member": 3, "members": 3,
                                                            "completed": 50, "total": 100})
    second = dashboard.snapshot(root, predecessor=old)
    assert first["predecessor"]["cache"]["overall_completed"] == 125
    assert second["predecessor"]["cache"]["overall_completed"] == 250
    assert binary.read_bytes().startswith(b"not a real tensor")


def test_predecessor_gate_requires_exit_and_all_completed_evidence(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    steps = {name: {"state": "complete"} for name in (
        "verify", "prepare", "structures", "exposure", "fishing", "cache", "generator", "docking", "report")}
    write(old / "status.json", {"state": "complete", "steps": steps, "pid": 123})
    for arm in dashboard.GENERATOR_ARMS:
        for seed in dashboard.SEEDS:
            write(old / f"generator/{arm}/seed-{seed}/complete.json", {})
    write(old / "docking/summary.json", {"generated_assessment_complete": True})
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: True)
    assert not dashboard.snapshot(root, predecessor=old)["dependency"]["passed"]
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: False)
    assert dashboard.snapshot(root, predecessor=old)["dependency"]["passed"]


def test_failed_state_exposes_error_and_does_not_claim_running_fit(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: False)
    write(root / "status.json", {"state": "failed", "active_stage": "train/davis/warm",
                                  "error": "example checkpoint mismatch"})
    data = dashboard.snapshot(root, predecessor=old)
    assert data["active_fit"]["state"] == "failed"
    assert data["failures"][0]["error"] == "example checkpoint mismatch"


def test_http_json_and_html_contract_refreshes_without_permanent_server(tmp_path, monkeypatch):
    root, old = fixture(tmp_path)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(root, predecessor=old))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url + "/", timeout=5) as response:
            html = response.read().decode()
            assert response.headers["Cache-Control"] == "no-store"
        assert "setInterval(update,5000)" in html
        assert "http://127.0.0.1:8768/" in html
        assert "fetch('/api/status'" in html
        assert ".textContent" in html and "innerHTML" not in html
        with urlopen(url + "/api/status?refresh=1", timeout=5) as response:
            payload = json.load(response)
            assert response.headers["Content-Type"].startswith("application/json")
        assert payload["active_fit"]["epoch"] == 2
        write(root / "experiments/davis/warm/E/seed-20261001/progress.json", {"epoch": 3})
        with urlopen(url + "/api/status", timeout=5) as response:
            assert json.load(response)["active_fit"]["epoch"] == 3
        with pytest.raises(HTTPError) as rejected:
            urlopen(url + "/not-a-file-route", timeout=5)
        assert rejected.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert not worker.is_alive()


def test_post_training_review_progress_reads_current_metadata(tmp_path,monkeypatch):
    root,old=fixture(tmp_path)
    monkeypatch.setattr(dashboard,'_pid_alive',lambda pid:False)
    path=root/'review_progress.json'
    write(path,{'stage':'case-model alignment','state':'running','completed_figures':7})
    before=path.read_bytes()
    result=dashboard.snapshot(root,predecessor=old)
    assert result['review_progress']['stage']=='case-model alignment'
    assert path.read_bytes()==before
    write(path,{'stage':'literature review','state':'running','completed_figures':7})
    assert dashboard.snapshot(root,predecessor=old)['review_progress']['stage']=='literature review'
    assert 'review-status' in dashboard.HTML and 'Manuscript review:' in dashboard.HTML
