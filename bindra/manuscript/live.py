"""Throttled, non-fatal telemetry; never consumes training RNG state."""
from __future__ import annotations
import os
import time
from pathlib import Path
from bindra.manuscript.artifacts import timestamp, write_json


class TrainingProgress:
    def __init__(self, path, *, interval=5., **fields):
        self.path = Path(path)
        self.interval = interval
        self.last_write = float('-inf')
        self.fields = {'kind': 'bindra-training-progress-v1', 'pid': os.getpid(), **fields}
        self.warned = False

    def update(self, *, force=False, **fields):
        self.fields.update(fields)
        now = time.monotonic()
        if not force and now-self.last_write < self.interval:
            return
        try:
            write_json(self.path, {**self.fields, 'updated_at': timestamp()})
            self.last_write = now
        except OSError as exc:
            if not self.warned:
                print(f'Live progress write unavailable: {exc}', flush=True)
                self.warned = True
