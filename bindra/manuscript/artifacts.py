"""Atomic artifacts and explicit provenance for long-running studies."""
from __future__ import annotations
import hashlib
import json
import os
import math
import numbers
import time
from pathlib import Path
from datetime import datetime, timezone

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def replace_with_retry(temporary,path,attempts=24):
    """Flush file contents before replacement; retry temporary sharing locks."""
    synced=False
    for attempt in range(attempts):
        try:
            if not synced:
                with Path(temporary).open('r+b') as handle:
                    handle.flush();os.fsync(handle.fileno())
                synced=True
            os.replace(temporary,path);return
        except PermissionError as exc:
            if attempt==attempts-1 or (os.name!='nt' and getattr(exc,'winerror',None) not in (5,32)):raise
            time.sleep(min(.5,.1*(attempt+1)))

def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    def clean(value):
        if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [clean(v) for v in value]
        if isinstance(value,numbers.Real) and not math.isfinite(value):return None
        if hasattr(value,"item") and not isinstance(value,(str,bytes)):
            try:return clean(value.item())
            except (ValueError,RuntimeError):pass
        return value
    temporary.write_text(json.dumps(clean(payload), indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    replace_with_retry(temporary, path)

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def reference_manifest(path="runs/random_pair-v2/best.pt"):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {"path": str(Path(path).resolve()), "sha256": sha256(path),
            "epoch": payload["epoch"], "weights": "EMA" if payload.get("ema") else "raw",
            "original_provenance": payload["provenance"],
            "provenance_correction": {"field": "ligand_encoder", "original_artifact_modified": False,
                "note": "Historical resume metadata describes initialization before resumed weights were loaded. The ligand arm descends from pretrain-random_pair-v1; the original checkpoint is preserved. See docs/BENCHMARK.md for the weight comparison."}}
