"""Cache isolation keeps the validated compiler and model state intact."""
import json

import torch

from bindra.manuscript.followup_compiler import install


def test_every_fit_resets_cache_once_and_delegates_to_original_gate(tmp_path, monkeypatch):
    from bindra.manuscript import followup_training as training
    events=[]
    monkeypatch.setattr(training, '_compile', lambda *a, **k: events.append(('gate', a, k)) or {'enabled':True})
    monkeypatch.setattr(torch._dynamo, 'reset', lambda: events.append(('reset',)))
    monkeypatch.setattr(torch._dynamo.config, 'recompile_limit', 8)
    install(tmp_path)
    install(tmp_path)
    assert training._compile('model', out='first') == {'enabled':True}
    assert training._compile('other', out='second') == {'enabled':True}
    assert [e[0] for e in events] == ['reset','gate','reset','gate']
    assert events[1][1] == ('model',) and events[1][2] == {'out':'first'}
    assert torch._dynamo.config.recompile_limit == 64
    record=json.loads((tmp_path/'compiler_runtime.json').read_text())
    assert record['model_loss_data_and_optimizer_unchanged']


def test_install_preserves_model_parameters_and_rng_state(tmp_path, monkeypatch):
    from bindra.manuscript import followup_training as training
    monkeypatch.setattr(training, '_compile', training._compile)
    monkeypatch.setattr(torch._dynamo.config, 'recompile_limit', 8)
    model=torch.nn.Linear(4,2)
    parameters={k:v.clone() for k,v in model.state_dict().items()}
    state=torch.get_rng_state().clone()
    install(tmp_path)
    assert torch.equal(state,torch.get_rng_state())
    assert all(torch.equal(v,parameters[k]) for k,v in model.state_dict().items())
