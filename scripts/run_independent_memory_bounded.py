"""Run the unchanged study with bounded CUDA caching to avoid WDDM paging."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import runpy
import sys

# Must precede importing torch. These settings affect allocation, not precision.
os.environ['PYTORCH_ALLOC_CONF'] = 'garbage_collection_threshold:0.75,max_split_size_mb:128'
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    device = max(range(torch.cuda.device_count()),
                 key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    torch.cuda.set_per_process_memory_fraction(0.8, device)
    out = ROOT / 'runs/manuscript/20261024/independent-evaluation'
    record = {
        'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'purpose': 'Keep allocator reservations below physical VRAM saturation under Windows WDDM.',
        'device': device,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'python_prefix': sys.prefix,
        'memory_fraction': 0.8,
        'allocator_configuration': os.environ['PYTORCH_ALLOC_CONF'],
        'training_source_sha256': hashlib.sha256((ROOT / 'reference/train.py').read_bytes()).hexdigest(),
        'protocol_sha256': hashlib.sha256((out / 'protocol.json').read_bytes()).hexdigest(),
        'model_batch_optimizer_rng_precision_selection_unchanged': True,
        'scope': 'Allocator-only runtime change. Training speed must be remeasured.',
    }
    (out / 'memory_allocator_execution.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    runpy.run_path(str(ROOT / 'scripts/run_independent_revision.py'), run_name='__main__')


if __name__ == '__main__':
    main()
