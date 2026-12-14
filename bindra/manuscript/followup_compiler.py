"""Isolate Dynamo's compilation cache between sequential research fits.

The numerically gated score-layer compiler and immutable training implementation
are retained. Cache guards for previous models must not exhaust a later model's
allowance when it switches from training to inference.
"""
from pathlib import Path


def install(root):
    import torch
    from . import followup_training as training
    from .artifacts import sha256, timestamp, write_json
    minimum_limit = 64
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, minimum_limit)
    if not getattr(training._compile, '_bindra_fit_cache_isolation', False):
        original = training._compile
        def isolated(*args, **kwargs):
            torch._dynamo.reset()
            return original(*args, **kwargs)
        isolated._bindra_fit_cache_isolation = True
        training._compile = isolated
    write_json(Path(root)/'compiler_runtime.json', {
        'schema':'bindra-per-fit-compiler-cache-v1', 'installed_at':timestamp(),
        'source_sha256':sha256(Path(__file__)), 'torch_version':torch.__version__,
        'recompile_limit':torch._dynamo.config.recompile_limit,
        'cache_reset':'before each numerically gated score-layer compilation',
        'immutable_fit_implementation_sha256':sha256(Path(training.__file__)),
        'model_loss_data_and_optimizer_unchanged':True,
        'behavior':'Separate cache lifetimes across fits; reserve guards for training/inference and dynamic batch shapes. Retain existing forward/gradient checks and Inductor/Triton backend.'})
