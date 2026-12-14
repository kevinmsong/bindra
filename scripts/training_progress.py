"""Local, read-only training dashboard and durable milestone journal.

Does not load a model, change training settings, restart workers, or send messages.
"""
from __future__ import annotations

import argparse
import ctypes
import html
import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Chicago")
GROUPS = (("davis", "bindra"), ("davis", "bindra_global"))
ACTIVE = {"davis_bindra": GROUPS[0], "davis_global": GROUPS[1]}


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def worker_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        # Do NOT use os.kill(pid, 0): Windows os.kill can terminate a process.
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def snapshot(root):
    root = Path(root)
    state = read_json(root / "status.json") or {"state": "unavailable"}
    auxiliaries=[read_json(p) for pattern in ('protein_upstream/progress.json','pretrain-*/progress.json','pretrain-*/refit-all-eligible/progress.json') for p in root.glob(pattern)]
    auxiliaries=[a for a in auxiliaries if a]
    auxiliary=max(auxiliaries,key=lambda a:a.get('updated_at','')) if auxiliaries else None
    if state.get('active_step') in ('davis_bindra','davis_optimization'):auxiliary=None
    from bindra.manuscript.protocol import benchmark_models,benchmark_datasets,benchmark_seeds,baseline_benchmark_seeds,benchmark_configurations
    seeds=baseline_benchmark_seeds(root)
    configuration_ids=benchmark_configurations(root)
    groups = tuple((dataset, model) for dataset in benchmark_datasets(root) for model in benchmark_models(root))
    trials = []
    discontinued_trials = []
    final_runs = []
    group_counts = []
    for dataset, model in groups:
        directory = root / dataset / "matched" / model
        group = []
        folders = {p.parent for pattern in ("tuning-*/fold-*/history.json", "tuning-*/fold-*/progress.json") for p in directory.glob(pattern)}
        for folder in sorted(folders):
            path = folder / "history.json"
            data = read_json(path)
            telemetry = read_json(folder / "progress.json")
            rows = data.get("history", []) if data else []
            if not rows and not telemetry:
                continue
            best = min(rows, key=lambda r: r["validation_mse"]) if rows else None
            config = int(path.parent.parent.name.split("-")[-1])+1
            fold = int(path.parent.name.split("-")[-1])+1
            record = {"dataset": dataset, "model": model, "configuration": config, "fold": fold,
                "complete": (path.parent / "complete.json").exists(),
                "latest_epoch": rows[-1]["epoch"]+1 if rows else 0, "best_epoch": best["epoch"]+1 if best else None,
                "best_validation_mse": best["validation_mse"] if best else None,
                "latest_validation_mse": rows[-1]["validation_mse"] if rows else None,
                "latest_training_mse": rows[-1]["training_mse"] if rows else None,
                "seconds_per_epoch": rows[-1].get("seconds") if rows else None,
                "config": data["config"] if data else telemetry["config"],
                "updated_at": max(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() if path.exists() else "", (telemetry or {}).get("updated_at", "")),
                "telemetry": telemetry, "final": False,
                "path": str(path), "history": [{"epoch": r["epoch"]+1,
                    "validation_mse": r["validation_mse"], "training_mse": r["training_mse"]} for r in rows]}
            if config in configuration_ids:group.append(record)
            else:discontinued_trials.append(record)
        trials.extend(group)
        selection = read_json(directory / "selection.json")
        for folder in sorted({p.parent for pattern in ("seed-*/history.json", "seed-*/progress.json") for p in directory.glob(pattern)}):
            data = read_json(folder / "history.json") or {}
            telemetry = read_json(folder / "progress.json")
            rows = data.get("history", [])
            if not rows and not telemetry:
                continue
            final_runs.append({"dataset": dataset, "model": model, "final": True,
                "seed": int(folder.name.split("-")[-1]), "configuration": None, "fold": None,
                "complete": (folder / "metrics.json").exists() and (folder / "test_predictions.parquet").exists(), "latest_epoch": rows[-1]["epoch"]+1 if rows else 0,
                "config": data.get("config", (telemetry or {}).get("config", {})),
                "best_validation_mse": None, "selected_cv_mse": selection["selected"]["mean_validation_mse"] if selection else None,
                "seconds_per_epoch": rows[-1].get("seconds") if rows else None,
                "path": str(folder / "history.json"), "telemetry": telemetry,
                "updated_at": max(datetime.fromtimestamp((folder / "history.json").stat().st_mtime, timezone.utc).isoformat() if rows else "", (telemetry or {}).get("updated_at", "")),
                "history": [{"epoch": r["epoch"]+1, "validation_mse": None, "training_mse": r["training_mse"]} for r in rows]})
        final_complete = sum((directory/f'seed-{seed}/metrics.json').exists() and
            (directory/f'seed-{seed}/test_predictions.parquet').exists() for seed in seeds)
        group_counts.append({"dataset": dataset, "model": model,
            "tuning_complete": sum(t["complete"] for t in group), "tuning_total": 5*len(configuration_ids),
            "final_test_seeds_complete": final_complete, "final_test_seeds_total": len(seeds)})
    active_group = ACTIVE.get(state.get("active_step"))
    current = [t for t in trials if active_group == (t["dataset"], t["model"]) and not t["complete"]]
    current = max(current, key=lambda t: t["updated_at"]) if current else None
    if not current:
        unfinished = [t for t in final_runs if active_group == (t["dataset"], t["model"]) and not t["complete"]]
        current = max(unfinished, key=lambda t: t["updated_at"]) if unfinished else None
    optimization=read_json(root/'optimization_status.json')
    if state.get('active_step')=='davis_optimization' and optimization and optimization.get('active_trial'):
        folder=Path(optimization['active_trial']);pulse=read_json(folder/'progress.json')
        data=read_json(folder/'history.json') or {};rows=data.get('history',[])
        auxiliary={'stage':'Davis optimization','phase':optimization['phase']+' / '+optimization['candidate'],
            'unit':'architecture','completed':optimization['architecture'],'total':'validation-selected search'}
        if pulse:
            current={'dataset':'davis','model':'bindra_optimized','configuration':optimization['candidate'],
                'fold':int(folder.name.split('-')[-1])+1 if folder.name.startswith('fold-') else None,
                'final':pulse.get('final',False),'seed':pulse.get('seed'),'config':pulse['config'],
                'telemetry':pulse,'latest_epoch':pulse.get('completed_epoch',0),
                'seconds_per_epoch':pulse.get('seconds_per_epoch'),
                'best_validation_mse':pulse.get('best_validation_mse'),
                'path':str(folder/'history.json'),
                'history':[{'epoch':r['epoch']+1,'validation_mse':r['validation_mse'],'training_mse':r['training_mse']} for r in rows]}
    status = state.get("state", "unknown")
    alive = worker_alive(state.get("pid"))
    if status == "running" and not alive:
        status = "worker not running"
    if current:
        phase = "final training / official-test scoring" if current.get("final") else "tuning"
    elif active_group and (root / active_group[0] / "matched" / active_group[1] / "selection.json").exists():
        phase = "final training / official-test scoring"
    else:
        phase = "loading or pretraining the next fold" if active_group else state.get("active_step", "idle")
    if current and current.get("telemetry"):
        pulse = current["telemetry"]
        pulse["process_alive"] = worker_alive(pulse.get("pid"))
        pulse["age_seconds"] = max(0., (datetime.now(timezone.utc)-datetime.fromisoformat(pulse["updated_at"])).total_seconds())
    configurations = []
    for dataset, model in groups:
        for number in configuration_ids:
            folds = [t for t in trials if (t["dataset"], t["model"], t["configuration"]) == (dataset, model, number) and t["complete"]]
            configurations.append({"dataset": dataset, "model": model, "configuration": number,
                "folds_complete": len(folds), "mean_validation_mse": sum(t["best_validation_mse"] for t in folds)/5 if len(folds)==5 else None})
    data={"version": 2, "root": str(root.resolve()), "checked_at": datetime.now(timezone.utc).isoformat(),"auxiliary":auxiliary,"track":state.get('track'),
        "checked_at_local": datetime.now(TZ).strftime("%b %d, %I:%M:%S %p %Z"),
        "state": status, "worker_alive": alive, "worker_pid": state.get("pid"),
        "active_step": state.get("active_step"), "active_phase": phase, "error": state.get("error"),
        "current": current, "groups": group_counts, "trials": trials, "final_runs": final_runs,
        "configurations": configurations,
        "completed_tuning_trials": sum(t["complete"] for t in trials), "total_tuning_trials": 5*len(configuration_ids)*len(groups),
        "discontinued_trials":discontinued_trials,
        "steps": {key: value.get("state") for key, value in state.get("steps", {}).items()},
        "optimization":optimization,
        "result_scope": f"Davis training-pool validation only selects models. Initial benchmark: {len(seeds)} seed(s); optimized benchmark: {len(benchmark_seeds(root))} seeds."}
    from scripts.dashboard_data import details
    data.update(details(root,data));data['dashboard_revision']=3
    return data


def changes(previous, current):
    events = []
    old = {(t["dataset"], t["model"], t["configuration"], t["fold"]): t for t in (previous or {}).get("trials", [])}
    if previous and (previous["state"], previous.get("active_step")) != (current["state"], current.get("active_step")):
        events.append(f"Study {current['state']}; stage {current.get('active_step')}")
    for trial in current["trials"]:
        key = (trial["dataset"], trial["model"], trial["configuration"], trial["fold"])
        before = old.get(key)
        label = f"{trial['dataset'].upper()} {trial['model']}, configuration {trial['configuration']}, fold {trial['fold']}"
        if before and not before["complete"] and trial["complete"]:
            events.append(f"Completed {label}: best validation MSE {trial['best_validation_mse']:.4f} at epoch {trial['best_epoch']}")
        elif before and trial["best_validation_mse"] is not None and (before["best_validation_mse"] is None or trial["best_validation_mse"] < before["best_validation_mse"]):
            events.append(f"New best {label}: validation MSE {trial['best_validation_mse']:.4f} at epoch {trial['best_epoch']}")
        elif not before and not trial["complete"]:
            events.append(f"Started {label}")
    old_final = {(t["dataset"], t["model"], t["seed"]): t for t in (previous or {}).get("final_runs", [])}
    for run in current.get("final_runs", []):
        before = old_final.get((run["dataset"], run["model"], run["seed"]))
        if run["complete"] and (not before or not before["complete"]):
            events.append(f"Official-test predictions ready: {run['dataset'].upper()} {run['model']}, seed {run['seed']}")
        elif not before:
            events.append(f"Started full-pool final training: {run['dataset'].upper()} {run['model']}, seed {run['seed']}")
    if previous and current.get("current"):
        run = current["current"]
        previous_run = previous.get("current")
        same = previous_run and (run.get("path") == previous_run.get("path"))
        if same and run["latest_epoch"]//10 > previous_run["latest_epoch"]//10:
            identity=f"seed {run['seed']}" if run.get('final') else f"configuration {run['configuration']}, fold {run['fold']}"
            events.append(f"Progress checkpoint: {run['dataset'].upper()} {run['model']}, {identity}, epoch {run['latest_epoch']} completed")
    before=(previous or {}).get('dashboard',{}).get('optimization',{})
    after=current.get('dashboard',{}).get('optimization',{})
    if after.get('frozen') and not before.get('frozen'):events.append('Optimization candidate list is frozen; model selection uses training-pool validation only')
    if previous and (after.get('screened',0),after.get('confirmation_folds_done',0))!=(before.get('screened',0),before.get('confirmation_folds_done',0)):
        events.append(f"Optimization progress: {after.get('screened',0)} candidates screened; {after.get('confirmation_folds_done',0)} confirmation folds completed")
    return events



def page(data, events):
    """Render the same responsive dashboard for live HTTP and saved snapshots."""
    template = Path(__file__).with_name('training_dashboard.html').read_text(encoding='utf-8')
    initial = json.dumps({**data, 'events': events[-100:]}).replace('<', '\\u003c')
    return template.replace('__INITIAL__', initial)


def ensure_monitor(root, port=8766):
    """Restore the read-only monitor when the training supervisor is alive."""
    from urllib.request import urlopen
    import subprocess
    import sys
    root = Path(root).resolve()
    if port==8766:port=int((read_json(root/'dashboard.json') or {}).get('port',port))
    try:
        with urlopen(f'http://127.0.0.1:{port}/progress.json', timeout=1) as response:
            existing = json.load(response)
        if existing.get('root') == str(root) and existing.get('version') == 2:
            return
        print(f'Progress port {port} belongs to another monitor; leaving it unchanged.', flush=True)
        return
    except OSError:
        pass
    directory = root / 'live_progress'
    directory.mkdir(parents=True, exist_ok=True)
    record = read_json(directory / 'monitor.json') or {}
    if record.get('pending_start') and worker_alive(record.get('pid')):
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(record['started_at'])).total_seconds()
        if age < 30:
            return  # A just-launched monitor may still be initializing.
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'live_progress.supervised.stdout.log').open('a') as stdout, (logs / 'live_progress.supervised.stderr.log').open('a') as stderr:
        process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.training_progress', '--root', str(root), '--port', str(port)],
            cwd=Path(__file__).resolve().parents[1], stdout=stdout, stderr=stderr,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    write_atomic(directory / 'monitor.json', {'pid': process.pid, 'port': port,
        'pending_start': True, 'started_at': datetime.now(timezone.utc).isoformat(),
        'interval_seconds': 5, 'url': f'http://127.0.0.1:{port}/', 'notification_scope': 'local dashboard; no chat scheduling'})


def write_atomic(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="runs/manuscript/20261012")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once:
        data = snapshot(args.root)
        current = data.get("current")
        if current:
            data["current"] = {k: v for k, v in current.items() if k != "history"}
        data["final_runs"] = [{k: v for k, v in t.items() if k != "history"} for t in data.get("final_runs", [])]
        data["folds_in_current_configuration"] = [
            {k: v for k, v in t.items() if k not in ("history", "path", "config")}
            for t in data.pop("trials") if current and (t["dataset"], t["model"], t["configuration"]) ==
            (current["dataset"], current["model"], current["configuration"])]
        print(json.dumps(data, indent=2))
        return
    directory = Path(args.root) / "live_progress"
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_json(directory / "summary.json")
    events = read_json(directory / "milestones.json") or []
    shared = {"summary": previous, "events": events}
    lock = threading.Lock()
    def refresh():
        before = shared["summary"]
        latest = snapshot(args.root)
        for message in changes(before, latest):
            event = {"utc_time": latest["checked_at"], "local_time": latest["checked_at_local"], "message": message}
            events.append(event)
            with (directory / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event)+"\n")
        with lock:
            shared["summary"] = latest
            shared["events"] = events[-100:]
        write_atomic(directory / "summary.json", latest)
        write_atomic(directory / "milestones.json", events[-100:])
        (directory / "index.html").write_text(page(latest, events), encoding="utf-8")
    refresh()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/progress.json", "/health"):
                self.send_error(404)
                return
            with lock:
                summary, recent = shared["summary"], shared["events"]
            if self.path == "/health":
                body = b"ok"; kind = "text/plain"
            elif self.path == "/progress.json":
                body = json.dumps({**summary, 'events': recent}).encode(); kind = "application/json"
            else:
                body = page(summary, recent).encode(); kind = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    write_atomic(directory / "monitor.json", {"pid": os.getpid(), "port": args.port, "interval_seconds": 5,
        "url": f"http://127.0.0.1:{args.port}/", "notification_scope": "local dashboard and event journal; no automatic chat messages"})
    def background():
        while True:
            time.sleep(5)
            try:
                refresh()
            except Exception as exc:
                print(f"Monitor refresh error: {exc}", flush=True)
    threading.Thread(target=background, daemon=True).start()
    print(f"BINDRA live training: http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
