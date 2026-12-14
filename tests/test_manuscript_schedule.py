"""Execution amendments control scheduling and report completion requirements."""
import json
import pytest
from bindra.manuscript.protocol import benchmark_models,benchmark_stages
from bindra.manuscript.artifacts import write_json


def test_active_schedule_preserves_the_original_protocol(tmp_path):
    original={'core_models':['bindra','bindra_global']}
    write_json(tmp_path/'protocol.json',original)
    write_json(tmp_path/'execution_amendments.json',{'models_to_train':['bindra']})
    assert benchmark_models(tmp_path)==('bindra',)
    assert benchmark_stages(tmp_path)==('davis_bindra',)
    assert json.loads((tmp_path/'protocol.json').read_text())==original
    from bindra.manuscript.pipeline import run
    with pytest.raises(ValueError,match='excluded'):
        run(tmp_path,stage='davis_global')
    assert not (tmp_path/'worker.lock').exists()


def test_report_does_not_wait_for_excluded_baselines(tmp_path,monkeypatch):
    from bindra.manuscript import protocol,supporting_report
    from bindra.manuscript.report import build_report
    write_json(tmp_path/'execution_amendments.json',{'models_to_train':['bindra']})
    write_json(tmp_path/'literature_registry.json',{'models':[]})
    monkeypatch.setattr(protocol,'load_benchmark',lambda dataset:None)
    monkeypatch.setattr(supporting_report,'supporting_report',lambda root:{
        'generator':{'complete':False},'structures':{'complete':False},
        'companion':{'complete':False},'fishing':{'status':'pending'}})
    build_report(tmp_path)
    status=json.loads((tmp_path/'report_status.json').read_text())
    assert status['pending']==['davis/bindra: 0/5 final seeds scored']
    assert status['cross_attention_ablation'].startswith('not performed')
