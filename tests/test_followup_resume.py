"""Checkpoint RNG restoration normalizes device without changing RNG values."""
import random

import numpy as np
import torch

from bindra.manuscript.followup_resume import cpu_rng_state, install


def test_cpu_normalization_preserves_all_rng_values():
    value={'python':random.getstate(), 'numpy':np.random.get_state(),
           'torch':torch.get_rng_state(), 'cuda':[torch.get_rng_state()]}
    normalized=cpu_rng_state(value)
    assert normalized['python'] == value['python']
    assert normalized['numpy'] is value['numpy']
    assert torch.equal(normalized['torch'], value['torch'])
    assert normalized['torch'].device.type == 'cpu'
    assert torch.equal(normalized['cuda'][0], value['cuda'][0])


def test_install_delegates_once_with_cpu_tensors_and_records_source(tmp_path, monkeypatch):
    from bindra.manuscript import followup_training
    calls=[]
    monkeypatch.setattr(followup_training, 'restore_rng', lambda value: calls.append(value))
    class GPUState:
        def cpu(self):
            return torch.get_rng_state()
    install(tmp_path)
    install(tmp_path)
    followup_training.restore_rng({'torch':GPUState(), 'cuda':[GPUState()]})
    assert len(calls) == 1
    assert calls[0]['torch'].device.type == calls[0]['cuda'][0].device.type == 'cpu'
    assert (tmp_path/'resume_compatibility.json').exists()
