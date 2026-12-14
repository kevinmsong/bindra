"""Device-only RNG compatibility for immutable historical fit implementations.

torch.load(map_location=cuda) moves saved CPU ByteTensors to CUDA too.
The training loop and its checksum remain unchanged; this recorded shim restores
CPU RNG ByteTensors before delegating to the original restoration function.
"""
from pathlib import Path


def cpu_rng_state(value):
    return {**value, 'torch': value['torch'].cpu(),
            'cuda': [state.cpu() for state in value['cuda']]}


def install(root):
    from . import followup_training as training
    from .artifacts import sha256, write_json, timestamp
    if not getattr(training.restore_rng, '_bindra_cpu_rng_compatibility', False):
        original = training.restore_rng
        def restore(value):
            return original(cpu_rng_state(value))
        restore._bindra_cpu_rng_compatibility = True
        training.restore_rng = restore
    write_json(Path(root)/'resume_compatibility.json', {
        'schema':'bindra-cpu-rng-restoration-v1', 'installed_at':timestamp(),
        'source_sha256':sha256(Path(__file__)),
        'immutable_fit_implementation_sha256':sha256(Path(training.__file__)),
        'behavior':'Restore torch/CUDA RNG ByteTensors on CPU after checkpoint map_location; no model, optimizer, data, loss, or training-configuration changes.'})
