"""Read-only live monitor for the queued architecture/generalization study.

No model imports, GPU operations, file mutations, or background study launches.
Requests read bounded metadata paths; tensor, parquet, SDF and draw files are
never opened. The original ensemble dashboard remains separate on port 8768.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_ROOT = Path("runs/manuscript/20261018/architecture-generalization")
DEFAULT_PREDECESSOR = Path("runs/manuscript/20261017/ensemble-case-studies")
DATASETS = ("davis", "kiba", "bindingdb")
PROTOCOLS = ("warm", "cold_drug", "cold_protein", "cold_both", "scaffold")
ARMS = ("A", "B", "C", "D", "E", "F", "G", "C-matched")
SEEDS = (20261001, 20261002, 20261003)
GENERATOR_ARMS = ("structured", "global", "uniform", "shuffled", "seed_only", "target_shuffled")


def _json(path, fallback=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def _csv(path):
    try:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError):
        return []


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid)
    except (ImportError, OSError):
        return None


def _directories(parent, prefix):
    """One bounded directory level, never a recursive draw/checkpoint scan."""
    try:
        return sorted((p for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)),
                      key=lambda p: p.name)
    except OSError:
        return []


def _stages(state, datasets=DATASETS, protocols=PROTOCOLS, explain=True, confirm=False,verify=False):
    rows = []
    for name, planned in (("audit", 1), ("prepare", len(datasets)), ("pilot", len(protocols)*len(datasets)), *((('confirm',1),) if confirm else ()),
                          *((('verify_selection',1),) if verify else ()), ("train", len(protocols)*len(datasets)),
                          ("evaluate", len(protocols)*len(datasets)), *((('verify_predictions',len(protocols)),) if verify else ()), ("explain", int(explain)), ("report", 1)):
        steps = [value for key, value in state.get("steps", {}).items()
                 if (key == name or key.startswith(name + "/")) and
                 (name not in ('prepare','pilot','confirm','train','evaluate') or key == name or key.split('/')[1] in datasets)]
        completed = sum(s.get("state") == "complete" for s in steps)
        statuses = {s.get("state") for s in steps}
        label = ('deferred' if planned == 0 else "failed" if "failed" in statuses else "running" if "running" in statuses
                 else "complete" if completed >= planned else "partial" if completed else "queued")
        rows.append({"name": name, "state": label, "completed": completed, "planned": planned})
    return rows


def _fit(folder, *, root, dataset, protocol, arm, kind):
    complete = _json(folder / "complete.json")
    progress = _json(folder / "progress.json", {})
    manifest = _json(folder / "manifest.json", {})
    cfg = manifest.get("fit_config", {})
    model = manifest.get("model_config", {})
    # Only unfinished fits need their small epoch history for live throughput.
    history = (_json(folder / "history.json", {}).get("history", []) if complete is None else [])
    finite_mse = [_number(row.get("validation_mse")) for row in history]
    finite_mse = [x for x in finite_mse if x is not None]
    try:
        modified = (folder / "progress.json").stat().st_mtime_ns
    except OSError:
        try:
            modified = (folder / "manifest.json").stat().st_mtime_ns
        except OSError:
            modified = 0
    return {"dataset": dataset, "protocol": protocol, "arm": arm, "kind": kind,
            "configuration": folder.name if kind == "tuning" else None,
            "seed": cfg.get("seed", int(folder.name[5:]) if folder.name.startswith("seed-")
                              and folder.name[5:].isdigit() else None),
            "path": str(folder.relative_to(root)),
            "state": "complete" if complete is not None else "paused",
            "epoch": progress.get("epoch", complete.get("best_epoch") if complete else len(history) or None),
            "epochs": progress.get("epochs", cfg.get("fixed_epochs") or cfg.get("max_epochs")),
            "batch": progress.get("batch"), "batches": progress.get("batches"),
            "patience": progress.get("patience"), "patience_limit": cfg.get("patience"),
            "best_validation_mse": _number(complete.get("best_validation_mse")) if complete
                else min(finite_mse) if finite_mse else _number(progress.get("best_validation_mse")),
            "throughput_pairs_per_second": _number(progress.get("pairs_per_second"))
                or (_number(history[-1].get("pairs_per_second")) if history else None),
            "learning_rate": _number(cfg.get("learning_rate")),
            "dropout": _number(model.get("dropout")), "_modified_ns": modified}


def snapshot(root=DEFAULT_ROOT, *, predecessor=None):
    """Read current metadata on every request; all metric fields are numeric."""
    root = Path(root)
    study = _json(root / "study.json", {})
    from .followup_scope import effective_datasets, effective_execution, planned_final_fits
    scoped_datasets = effective_datasets(root)
    execution = effective_execution(root)
    replication_enabled=(root/'selection_replication_amendment.json').exists()
    confirmation_folder=root/'experiments/davis/warm/validation_confirmation'
    confirmation_progress=_json(confirmation_folder/'progress.json',{})
    confirmation_selection=_json(confirmation_folder/'selection.json',{})
    predecessor = Path(predecessor or study.get("predecessor", DEFAULT_PREDECESSOR))
    state = _json(root / "status.json", {})
    original = _json(predecessor / "status.json", {})
    cache = _json(predecessor / "generator/condition_cache/progress.json", {})
    members = int(cache.get("members", 3))
    total = int(cache.get("total", 0))
    completed = min(max(0, (int(cache.get("member", 1)) - 1) * total +
                           int(cache.get("completed", 0))), max(0, total * members))
    cache = {**cache, "overall_completed": completed, "overall_total": total * members,
             "overall_fraction": completed / (total * members) if total and members else None}
    from bindra.manuscript.generator_schedule import completion
    generator_plan=completion(predecessor/'generator')
    generator_fits=generator_plan['completed_fits']
    docking = _json(predecessor / "docking/summary.json", {})
    required = ("verify", "prepare", "structures", "exposure", "fishing", "cache", "generator", "docking", "report")
    incomplete = [step for step in required if original.get("steps", {}).get(step, {}).get("state") != "complete"]
    alive = _pid_alive(original.get("pid"))
    gate = (original.get("state") == "complete" and not incomplete and generator_plan['complete']
            and docking.get("generated_assessment_complete") is True and alive is False)
    blockers = []
    if original.get("state") != "complete":
        blockers.append(f"Original ensemble study: {original.get('state', 'not started')} / "
                        f"{original.get('active_step') or 'awaiting completion'}")
    if incomplete:
        blockers.append("Original stages pending: " + ", ".join(incomplete))
    if not generator_plan['complete']:
        blockers.append(f"Original generator experiments completed: {generator_fits}/{generator_plan['planned_fits']}")
    if docking.get("generated_assessment_complete") is not True:
        blockers.append("Generated-compound docking is pending")
    if alive is not False:
        blockers.append("Original worker is still alive" if alive else "Original worker exit is unverified")
    datasets, protocols, fits, failures, calibration = [], [], [], [], []
    for dataset in scoped_datasets:
        data = _json(root / "data" / dataset / "manifest.json", {})
        feature_complete = _json(root / "features" / dataset / "complete.json")
        feature_progress = _json(root / "features" / dataset / "progress.json")
        feature_state = ("complete" if feature_complete else "caching" if feature_progress and
                         state.get("state") == "running" and state.get("active_stage") == f"features/{dataset}"
                         else "partial" if feature_progress else "pending")
        datasets.append({"dataset": dataset, "observations": data.get("observations"),
                         "ligand_identities": data.get("unique_ligand_identities"),
                         "exact_sequences": data.get("unique_exact_sequences"),
                         "feature_state": feature_state,
                         "feature_complete": feature_complete,
                         "feature_progress": feature_progress,
                         "exposure_audit": data.get("exposure_audit")})
        for protocol in execution['protocols']:
            base = root / "experiments" / dataset / protocol
            split = _json(root / "data" / dataset / protocol / "manifest.json", {})
            selection = _json(base / "selection.json", {})
            results = _csv(base / "results.csv")
            before = len(fits)
            # Fixed architecture inventory bounds traversal even if draw folders exist.
            for arm in ARMS:
                arm_dir = base / arm
                for folder in _directories(arm_dir / "tuning", "configuration-"):
                    fits.append(_fit(folder, root=root, dataset=dataset, protocol=protocol, arm=arm, kind="tuning"))
                for folder in _directories(arm_dir, "seed-"):
                    fits.append(_fit(folder, root=root, dataset=dataset, protocol=protocol, arm=arm, kind="final"))
                if dataset=='davis' and protocol=='warm':
                    for folder in _directories(confirmation_folder/arm,'seed-'):
                        fits.append(_fit(folder,root=root,dataset=dataset,protocol=protocol,arm=arm,kind='confirmation'))
                cal = _json(arm_dir / "calibration.json")
                if cal is None:
                    cal = _json(arm_dir / "summary.json", {}).get("calibration")
                if cal:
                    coverage = cal.get("test_coverage", {})
                    calibration.append({"dataset": dataset, "protocol": protocol, "arm": arm,
                                        "state": cal.get("state"), "reason": cal.get("reason"),
                                        "empirical_coverage": _number(coverage.get("empirical_coverage")),
                                        "interval_width": _number(coverage.get("mean_interval_width"))})
            local = fits[before:]
            shortfall = _json(base / "not_evaluated.json", {})
            protocols.append({"dataset": dataset, "protocol": protocol,
                "state": "not evaluated" if shortfall else "evaluated" if (base / "complete.json").exists()
                         else "selected" if selection else "prepared" if split else "queued",
                "label_scale": split.get("scale", "KIBA_score" if dataset == "kiba" else "pKd"),
                "partition_counts": split.get("counts"), "excluded_count": split.get("excluded_count"),
                "calibration_eligible": split.get("calibration_eligible"),
                "selected_arms": selection.get("final_arms", []),
                "selected_alternative": selection.get("alternative"),
                "tuning_fits_complete": sum(x["kind"] == "tuning" and x["state"] == "complete" for x in local),
                "final_fits_complete": sum(x["kind"] == "final" and x["state"] == "complete" for x in local),
                "classical_complete": (root / "classical" / dataset / protocol / "complete.json").exists(),
                "classical_required":execution['classical'],
                "results": [{key: (_number(value) if key in ("mse", "rmse", "mae", "concordance_index", "n_test") else value)
                             for key, value in row.items()} for row in results],
                "shortfall": shortfall.get("reason")})
    active = state.get("active_stage", "") or ""
    expected_kind=('tuning' if active.startswith('pilot/') else 'confirmation' if active.startswith('confirm/') else 'final' if active.startswith('train/') else None)
    candidates = [fit for fit in fits if fit["state"] != "complete" and
                  active in (f"pilot/{fit['dataset']}/{fit['protocol']}",
                             f"confirm/{fit['dataset']}/{fit['protocol']}",
                             f"train/{fit['dataset']}/{fit['protocol']}") and
                  fit['kind']==expected_kind]
    current = max(candidates, key=lambda fit: fit["_modified_ns"], default=None)
    if current and state.get("state") in ("running", "failed"):
        current["state"] = "running" if state["state"] == "running" else "failed"
    for fit in fits:
        fit.pop("_modified_ns", None)
    if state.get("error"):
        failures.append({"stage": active, "error": state["error"]})
    for stage, step in state.get("steps", {}).items():
        if step.get("state") == "failed":
            failures.append({"stage": stage, "error": step.get("error", "stage failed")})
    if original.get("state") == "failed":
        failures.append({"stage": "predecessor/" + str(original.get("active_step")),
                         "error": original.get("error", "original study failed")})
    acceptance = _json(root / "acceptance.json", {})
    reviews = _json(root / "figure_reviews.json", {})
    audit = _json(root / "audit/complete.json", {})
    return {"schema": "bindra-followup-dashboard-v1", "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": state, "dependency": {"passed": bool(gate), "blockers": blockers,
                "worker_alive": alive, "completed_generator_fits": generator_fits, "planned_generator_fits": generator_plan["planned_fits"],
                "generated_docking_complete": docking.get("generated_assessment_complete", False)},
            "predecessor": {"status": original, "cache": cache, "dashboard_url": "http://127.0.0.1:8768/"},
            "historical_davis": {"mse": _number(audit.get("metrics", {}).get("mse")),
                                 "concordance_index": _number(audit.get("metrics", {}).get("concordance_index")),
                                 "verified_pairs": audit.get("verified_pairs")},
            "stages": _stages(state, scoped_datasets, execution['protocols'], execution['explain'],replication_enabled,(root/'winner_publication_amendment.json').exists()), "scope_datasets":list(scoped_datasets),
            "execution_scope":execution,
            "validation_confirmation":{"enabled":replication_enabled,"progress":confirmation_progress,
                                       "selection":confirmation_selection,"selection_metric":"mean_seed_validation_MSE"},
            "retained_models":_json(root/'retained_models.json',{}),
            "winner_framing":_json(root/'framing_status.json',{}),
            "review_progress":_json(root/'review_progress.json',{}),
            "performance":{"policy":_json(root/'performance_policy.json',{}),
                           "cache":_json(root/'performance_cache.json',{}),
                           "pilot":_json(root/'speed_diagnostics/resident-v1/result.json',{})},
            "datasets": datasets, "protocols": protocols, "fits": fits, "active_fit": current,
            "counts": {"completed_final_fits": sum(f["kind"] == "final" and f["state"] == "complete" for f in fits),
                       "planned_final_fits": planned_final_fits(scoped_datasets, execution['protocols'],root=root),
                       "completed_confirmation_fits":sum(f['kind']=='confirmation' and f['state']=='complete' for f in fits),
                       "planned_confirmation_fits":16 if replication_enabled else 0,
                       "planned_feature_datasets": len(scoped_datasets),
                       "completed_tuning_fits": sum(f["kind"] == "tuning" and f["state"] == "complete" for f in fits),
                       "prepared_protocols": sum(p["partition_counts"] is not None for p in protocols),
                       "evaluated_protocols": sum(p["state"] == "evaluated" for p in protocols),
                       "completed_feature_datasets": sum(d["feature_state"] == "complete" for d in datasets)},
            "calibration": calibration, "acceptance": acceptance,
            "artifact_review": {"review_records": len(reviews),
                                "pending_figures": len(acceptance.get("pending_figure_reviews", [])),
                                "acceptance_available": bool(acceptance)},
            "encoder_verification": _json(root / "verification/encoder-smoke/complete.json"),
            "failures": failures}


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BINDRA | Architecture and generalization</title><link rel="icon" href="data:,">
<style>*{box-sizing:border-box}body{margin:0;background:#f0f3f7;color:#183244;font:14px system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:26px}h1{font-size:28px;margin:0 0 7px}h2{font-size:17px;margin:0 0 12px}p{line-height:1.55}a{color:#0072b2}.muted,footer{color:#5e7180}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card,section{background:white;border:1px solid #d9e2ea;border-radius:10px;padding:18px}.card strong{display:block;color:#0072b2;font-size:27px}.card span{font-size:12px;color:#5e7180}section{margin:14px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}td,th{padding:9px;text-align:left;border-bottom:1px solid #e6edf2}th{color:#516879;font-size:11px;text-transform:uppercase;letter-spacing:.035em}.notice{background:#fff8e7;border-left:4px solid #e69f00;padding:12px 15px;line-height:1.55}.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{background:#edf1f5;border-radius:5px;padding:7px 10px;font-size:12px}.complete,.evaluated{background:#e0f2ec;color:#006b50}.running{background:#e2f0fc;color:#00629a}.failed{background:#feece9;color:#9d3b28}progress{width:100%;height:12px;accent-color:#0072b2}.controls{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px}select{padding:6px;border:1px solid #c9d6df;border-radius:4px}dl{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}dt{font-size:12px;color:#5e7180}dd{margin:3px 0 0;font-weight:600}.empty{padding:12px;color:#5e7180}footer{padding:20px 0;font-size:12px}@media(max-width:750px){main{padding:14px}.grid,dl{grid-template-columns:repeat(2,1fr)}h1{font-size:23px}.card strong{font-size:23px}}</style>
<main><h1>BINDRA / architecture and generalization</h1><div class="muted">Binding INference Design Retrieval and Attention Â· frozen original encoders Â· <span id="scope-label">Reading active dataset scopeâ€¦</span></div><p><a href="http://127.0.0.1:8768/" target="_blank" rel="noopener">Original ensemble and generator dashboard â†—</a> Â· <a href="/api/status">Live JSON</a></p>
<div class="grid"><div class="card"><span>Final neural fits completed</span><strong id="final">â€”</strong><span>Three seeds per comparison</span></div><div class="card"><span>Tuning fits completed</span><strong id="tuning">â€”</strong><span>Validation MSE selects configurations</span></div><div class="card"><span>Historical Davis MSE / CI</span><strong id="historical">â€”</strong><span>Fixed original ensemble; separate reference</span></div><div class="card"><span>Dataset feature caches</span><strong id="features">â€”</strong><span>Original ESM-C + five-epoch LiGhT</span></div></div>
<section><h2>Execution and predecessor</h2><div id="stages" class="chips"></div><p id="execution">Reading current filesâ€¦</p><div class="notice" id="blocker"></div><p id="oldcache" class="muted"></p><progress id="oldbar" max="1" value="0"></progress></section>
<section><h2>Active fit</h2><div id="active" class="empty">No active affinity fit.</div><progress id="batchbar" max="1" value="0"></progress></section>
<section><h2>Dataset and protocol coverage</h2><div class="scroll"><table><thead><tr><th>Dataset / protocol</th><th>State</th><th>Scale</th><th>Train / val / cal / test</th><th>Excluded</th><th>Selected arms</th><th>Tuning / final fits</th><th>Classical</th><th>Calibration</th></tr></thead><tbody id="protocols"></tbody></table></div></section>
<section><h2>Configurations and seeds</h2><div class="controls"><label>Dataset <select id="dataset"><option value="">All</option></select></label><label>Phase <select id="kind"><option value="">All</option><option value="tuning">Tuning</option><option value="confirmation">Validation replication</option><option value="final">Final</option></select></label></div><div class="scroll"><table><thead><tr><th>Dataset</th><th>Protocol</th><th>Arm</th><th>Configuration / seed</th><th>State</th><th>Epoch</th><th>Best val MSE</th><th>LR / dropout</th></tr></thead><tbody id="fits"></tbody></table></div><p id="nofits" class="empty"></p></section>
<section><h2>Features, calibration and artifact review</h2><div class="scroll"><table><tbody id="coverage"></tbody></table></div><p class="muted">Raw pKd and KIBA-score errors remain separate. Calibration uses independent partitions; member disagreement alone is descriptive. Figures receive source-linked geometry checks and visual review.</p></section><section><h2>Failures and exclusions</h2><div id="failures" class="empty">No reported failures.</div></section><footer id="updated"></footer></main>
<script>let latest;const el=id=>document.getElementById(id);const fmt=(v,n=5)=>v==null?'â€”':Number(v).toFixed(n);function text(id,value){el(id).textContent=value}function row(body,values){let tr=document.createElement('tr');for(const value of values){let td=document.createElement('td');td.textContent=value??'â€”';tr.append(td)}body.append(tr)}function fits(){el('fits').replaceChildren();let rows=latest.fits.filter(x=>(!el('dataset').value||x.dataset===el('dataset').value)&&(!el('kind').value||x.kind===el('kind').value));for(const f of rows)row(el('fits'),[f.dataset,f.protocol,f.arm,f.configuration??f.seed,f.state,f.epoch==null?'â€”':f.epoch+' / '+(f.epochs??'â€”'),fmt(f.best_validation_mse),(f.learning_rate??'â€”')+' / '+(f.dropout??'â€”')]);text('nofits',rows.length?'':'No matching fits have started. Queued work is not counted as completed.')}el('dataset').onchange=el('kind').onchange=()=>latest&&fits();async function update(){try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);const d=await response.json();latest=d;text('final',d.counts.completed_final_fits+' / '+d.counts.planned_final_fits);text('tuning',d.counts.completed_tuning_fits);text('historical',fmt(d.historical_davis.mse)+' / '+fmt(d.historical_davis.concordance_index));text('features',d.counts.completed_feature_datasets+' / '+d.counts.planned_feature_datasets);text('scope-label',d.scope_datasets.join(' Â· ')+' Â· '+d.protocols.length+' protocols');const selectedDataset=el('dataset').value;el('dataset').replaceChildren();for(const name of ['',...d.scope_datasets]){const option=document.createElement('option');option.value=name;option.textContent=name||'All';el('dataset').append(option)}el('dataset').value=d.scope_datasets.includes(selectedDataset)?selectedDataset:'';text('execution',(d.status.state??'not started')+' Â· '+(d.status.active_stage??'no active follow-up stage'));el('stages').replaceChildren();for(const s of d.stages){const chip=document.createElement('span');chip.className='chip '+s.state;chip.textContent=s.name+' Â· '+s.state;el('stages').append(chip)}text('blocker',(d.dependency.passed?'Predecessor complete and worker exited. New experiments may proceed.':d.dependency.blockers.join(' Â· '))+(d.execution_scope?.deferred_work?.length?' Deferred to reduce runtime: '+d.execution_scope.deferred_work.join('; ')+'.':''));const c=d.predecessor.cache;text('oldcache',c.total?'Original conditioning cache Â· member '+c.member+'/'+(c.members??3)+' Â· '+c.completed.toLocaleString()+'/'+c.total.toLocaleString()+' contexts Â· overall '+fmt(100*c.overall_fraction,1)+'%':'Original stage: '+(d.predecessor.status.active_step??'not reported'));el('oldbar').max=c.overall_total||1;el('oldbar').value=c.overall_completed||0;el('active').replaceChildren();if(d.active_fit){const f=d.active_fit;const title=document.createElement('p');title.textContent=[f.dataset,f.protocol,'arm '+f.arm,f.configuration??('seed '+f.seed),f.state].join(' / ');el('active').append(title);const detail=document.createElement('p');detail.textContent='Epoch '+(f.epoch??'â€”')+'/'+(f.epochs??'â€”')+' Â· batch '+(f.batch??'â€”')+'/'+(f.batches??'â€”')+' Â· best val MSE '+fmt(f.best_validation_mse)+' Â· patience '+(f.patience??'â€”')+'/'+(f.patience_limit??'â€”')+' Â· '+fmt(f.throughput_pairs_per_second,1)+' pairs/s';el('active').append(detail);el('batchbar').max=f.batches||1;el('batchbar').value=f.batch||0}else{text('active','No active affinity fit. Current work may be preparation, predecessor caching, or a queued stage.');el('batchbar').value=0}el('protocols').replaceChildren();for(const p of d.protocols){let n=p.partition_counts;row(el('protocols'),[p.dataset+' / '+p.protocol,p.state,p.label_scale,n?['train','val','cal','test'].map(k=>n[k]??0).join(' / '):'â€”',p.excluded_count,p.selected_arms.join(', ')||'selection pending',p.tuning_fits_complete+' / '+p.final_fits_complete,p.classical_complete?'complete':p.classical_required?'pending':'deferred',p.calibration_eligible===true?'eligible':p.calibration_eligible===false?'ineligible':'not prepared'])}fits();el('coverage').replaceChildren();for(const x of d.datasets){let p=x.feature_progress;row(el('coverage'),[x.dataset+' features',x.feature_state+(p?' Â· '+p.phase+' '+p.completed+'/'+p.total:''),x.observations==null?'source preparation pending':x.observations+' observations / '+x.ligand_identities+' mapped ligand identities / '+x.exact_sequences+' sequences'])}const perf=d.performance??{},pc=perf.cache??{},pp=perf.policy??{};if(pp.schema){row(el('coverage'),['Acceleration',pc.backend??'initializing','Physical batch '+pp.physical_batch_max+' Â· effective '+pp.effective_batch_target+' Â· CPU threads '+pp.cpu_threads]);row(el('coverage'),['Frozen feature residency',(pc.proteins??'â€”')+' proteins / '+(pc.ligands??'â€”')+' ligands',pc.bytes_required==null?'Preparing cache':fmt(pc.bytes_required/1073741824,2)+' GiB Â· trainable adapter/fusion features never cached']);row(el('coverage'),['Acceleration pilot','Training-only sampled batches','See performance JSON for measured rates; excludes validation, checkpointing, startup and compile warmup'])}if(d.validation_confirmation?.enabled){const v=d.validation_confirmation,vs=v.selection??{};row(el('coverage'),['Three-seed validation selection',d.counts.completed_confirmation_fits+' / '+d.counts.planned_confirmation_fits+' new fits',(vs.winner?'Selected arm '+vs.winner+'; test scores excluded':'Pending; eight existing tuning seeds reused; 24 arm/seed scores required')]);}const roles=d.winner_framing?.retained_model_roles??{};if(d.winner_framing?.schema){row(el('coverage'),['Retained BINDRA models',roles.BINDRA?'BINDRA: '+roles.BINDRA+' / BINDRA-iBAM: '+roles['BINDRA-iBAM']:'Pending complete three-seed validation','Primary prediction winner plus best E/F/G attention model; historical cases remain checkpoint-specific']);const checks=d.acceptance?.post_selection_verification??{};row(el('coverage'),['Post-selection verification',checks.complete?'passed':'pending',(checks.pending??[]).join(', ')||'Checks bind both retained ensembles to frozen evidence']);}row(el('coverage'),['Encoder verification',d.encoder_verification?.state??'pending','CPU verification; no affinity fit']);row(el('coverage'),['Calibration results',d.calibration.filter(x=>x.state==='complete').length+' complete',d.calibration.filter(x=>x.state!=='complete').map(x=>x.dataset+'/'+x.protocol+'/'+x.arm+': '+(x.reason??x.state)).join('; ')||'No omitted calibration results reported']);row(el('coverage'),['Figure reviews',d.artifact_review.acceptance_available?d.artifact_review.pending_figures+' pending':'report pending',d.artifact_review.review_records+' review records']);row(el('coverage'),['Manuscript acceptance',d.acceptance.manuscript_ready===true?'ready':'pending',d.acceptance.experiments_complete===true?'Experiments complete':'Required experiments remain']);let issues=[...d.failures.map(x=>x.stage+': '+x.error),...d.protocols.filter(x=>x.shortfall).map(x=>x.dataset+'/'+x.protocol+': '+x.shortfall)];text('failures',issues.length?issues.join(' Â· '):'No reported failures or protocol shortfalls.');text('updated','Updated '+new Date(d.checked_at).toLocaleString()+' Â· live files Â· read-only Â· refresh every 5 seconds')}catch(error){text('updated','Refresh unavailable: '+error.message)}}update();setInterval(update,5000);</script></html>'''


from bindra.manuscript.generator_dashboard import snapshot as generator_snapshot,panel_html

HTML=HTML.replace('<section><h2>Active fit</h2>',panel_html()+'<section><h2>Active fit Â· follow-up DTA</h2>')
from bindra.manuscript.dashboard_theme import apply_theme
HTML=apply_theme(HTML,'followup')
HTML=HTML.replace('<p id="execution">','<p id="review-status" class="notice"></p><p id="execution">')
HTML=HTML.replace("latest=d;text('final'", "latest=d;const review=d.review_progress??{};text('review-status',review.stage?'Manuscript review: '+review.stage+' / '+(review.state??'pending')+' — '+(review.detail??'')+' (updated '+new Date(review.updated_at).toLocaleString()+')':'Manuscript review status not recorded');text('final'")


def make_handler(root=DEFAULT_ROOT, *, predecessor=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/status":
                payload = json.dumps(snapshot(root, predecessor=predecessor), allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif path == "/generator.json":
                source=predecessor or _json(Path(root)/'study.json',{}).get('predecessor',DEFAULT_PREDECESSOR)
                payload=json.dumps(generator_snapshot(source),allow_nan=False).encode()
                content_type='application/json; charset=utf-8'
            elif path == "/":
                payload, content_type = HTML.encode(), "text/html; charset=utf-8"
            elif path == "/health":
                payload, content_type = b"ok", "text/plain; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--predecessor", default=None)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if args.once:
        print(json.dumps(snapshot(args.root, predecessor=args.predecessor), indent=2, allow_nan=False))
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.root, predecessor=args.predecessor))
    print(f"BINDRA follow-up dashboard: http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
