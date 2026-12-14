"""A numerical regression must prevent accelerated long-run training."""
import json
import torch
from bindra.manuscript.memory_profile import acceleration_equivalence
from bindra.manuscript import speed


def test_numerical_gate_passes_equivalent_execution_without_consuming_rng(tmp_path):
    (tmp_path/'acceleration_policy.json').write_text(json.dumps({'compiled_segments':True,'fused_adam':True}))
    torch.manual_seed(7);model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Dropout(.4),torch.nn.Linear(5,1))
    result=acceleration_equivalence(model,torch.randn(4,3),torch.device('cpu'),tmp_path)
    assert result['passed'] and result['gradient_parameter_names_match'] and result['deterministic_operations_preserve_rng']
    assert result['prediction_max_absolute_difference']==0
    assert result['gradient_global_relative_l2_difference']==0
    assert all(p.grad is None for p in model.parameters())


def test_numerical_regression_is_not_treated_as_a_compiler_fallback(tmp_path,monkeypatch):
    (tmp_path/'acceleration_policy.json').write_text(json.dumps({'compiled_segments':True}))
    torch.manual_seed(7);model=torch.nn.Linear(3,1)
    def corrupt(*args):
        with torch.no_grad():model.weight.mul_(2.)
    monkeypatch.setattr(speed,'configure_acceleration',corrupt)
    result=acceleration_equivalence(model,torch.randn(4,3),torch.device('cpu'),tmp_path)
    assert not result['passed'] and result['prediction_max_absolute_difference']>1e-4


def test_refit_and_wide_training_inherit_the_same_policy(tmp_path):
    policy={'compiled_segments':True,'fused_adam':True,'compiler_failure_policy':'disclose compiler fallback'}
    (tmp_path/'acceleration_policy.json').write_text(json.dumps(policy))
    assert speed.runtime_policy(tmp_path/'pretrain/refit-all-eligible')==policy
    assert speed.runtime_policy(tmp_path/'davis/matched/bindra/tuning-0/fold-0')==policy
