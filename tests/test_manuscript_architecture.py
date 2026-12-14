"""Check the wider model's pretraining compatibility and protocol boundaries."""
import json
import numpy as np
import pytest
import torch
from bindra.manuscript import benchmark_training as training
from bindra.encoders.ligand_kpgt import KPGTConfig
from bindra.encoders.ligand_featurizers import LigandBatchBuilder


def test_wider_model_preserves_ligand_weights_and_reaches_dta_modules():
    torch.set_num_threads(2);torch.manual_seed(31)
    compact=training.BenchmarkBindra(dropout=0.)
    wider=training.BenchmarkBindra(dropout=0.,architecture='wider192')
    weights=compact.backbone.ligand_encoder.module.state_dict()
    wider.backbone.ligand_encoder.module.load_state_dict(weights,strict=True)
    assert all(torch.equal(v,wider.backbone.ligand_encoder.module.state_dict()[k]) for k,v in weights.items())
    builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
    ligand=builder.collate([builder.featurize(s) for s in ['CCO','c1ccccc1']])
    protein=torch.randn(2,9,1152);mask=torch.ones(2,9,dtype=torch.bool)
    prediction=wider((protein,mask,ligand))
    assert prediction.shape==(2,) and torch.isfinite(prediction).all()
    (prediction-torch.tensor([6.,7.])).square().mean().backward()
    for module in [wider.backbone.ligand_encoder,wider.backbone.adapters,wider.backbone.fusion,
                   wider.backbone.film,wider.backbone.protein_pool,wider.backbone.ligand_pool,wider.score]:
        assert any(p.grad is not None and bool((p.grad!=0).any()) for p in module.parameters())
    assert all(p.grad is None for p in wider.backbone.heads.parameters())
    wider.eval()
    with torch.no_grad():
        expected=wider((protein,mask,ligand))
        padded=torch.cat([protein,torch.randn(2,5,1152)],dim=1)
        padded_mask=torch.cat([mask,torch.zeros(2,5,dtype=torch.bool)],dim=1)
        torch.testing.assert_close(wider((padded,padded_mask,ligand)),expected,rtol=1e-5,atol=1e-6)


def test_prespecified_manifest_cannot_be_overridden(tmp_path):
    assert training.benchmark_architecture(tmp_path)=='compact160'
    (tmp_path/'benchmark_architecture.json').write_text(json.dumps({'profile':'wider192'}))
    assert training.benchmark_architecture(tmp_path)=='wider192'
    with pytest.raises(ValueError,match='conflicts'):
        training.benchmark_architecture(tmp_path,'compact160')
    with pytest.raises(ValueError,match='unknown'):
        training.benchmark_architecture(tmp_path,'invalid')


def test_resume_rejects_changed_architecture_before_loading_weights(tmp_path,monkeypatch):
    from test_manuscript_training import fixture
    monkeypatch.setattr(training,'build_model',lambda *args,**kwargs:torch.nn.Linear(1,1))
    b,x=fixture();kwargs={'config':{'learning_rate':.01,'dropout':.1},'seed':17,'device':torch.device('cpu'),'batch_size':3}
    training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path,max_epochs=1,**kwargs)
    with pytest.raises(ValueError,match='architecture mismatch'):
        training.fit(b,'fixture',x,np.arange(8),np.array([8,9]),out=tmp_path,max_epochs=2,architecture='wider192',**kwargs)


def test_larger_global_only_width_remains_compatible():
    torch.set_num_threads(2)
    model=training.BenchmarkBindra(global_only=True,dropout=0.,architecture='wider192')
    builder=LigandBatchBuilder.for_config(KPGTConfig.mini())
    ligand=builder.collate([builder.featurize('CCO')])
    assert model((torch.randn(1,5,1152),torch.ones(1,5,dtype=torch.bool),ligand)).shape==(1,)
