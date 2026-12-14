"""Shortening a run must preserve its saved state and original LR trajectory."""
from dataclasses import replace
import pytest
import torch
from bindra.training.pretrain import PretrainConfig,PretrainRunner,MoleculeLoader
from bindra.encoders.ligand_featurizers import LigandBatchBuilder
from bindra.encoders.ligand_kpgt_arm import KPGTLigandArmModule
from bindra.encoders.ligand_kpgt import KPGTConfig


def test_shortened_resume_preserves_weights_optimizer_and_schedule(tmp_path):
    torch.set_num_threads(2)
    ligand=KPGTConfig.mini(d_g_feats=32,n_heads=4,n_mol_layers=2,d_hpath_ratio=2,n_trainable_layers=2)
    builder=LigandBatchBuilder.for_config(ligand)
    config=PretrainConfig(epochs=2,schedule_epochs=3,batch_size=4,learning_rate=.001,patience=0,seed=99)
    def runner(directory,settings):
        torch.manual_seed(55)
        return PretrainRunner(KPGTLigandArmModule(ligand),settings,run_directory=directory)
    def loaders():
        return (MoleculeLoader(['CCO','CCN','CCC','c1ccccc1'],builder,batch_size=4,prefetch_workers=0,seed=99),
                MoleculeLoader(['CC','CO'],builder,batch_size=2,prefetch_workers=0,shuffle=False))
    full=runner(tmp_path/'full',config);full.fit(*loaders())
    partial=runner(tmp_path/'partial',replace(config,epochs=1));partial.fit(*loaders())
    resumed=runner(tmp_path/'partial',config);resumed.load_checkpoint(tmp_path/'partial/last.pt');resumed.fit(*loaders())
    assert resumed.epoch==2 and resumed.global_step==full.global_step
    assert resumed.optimizer.param_groups[0]['lr']==full.optimizer.param_groups[0]['lr']
    assert all(torch.equal(v,resumed.predictor.state_dict()[k]) for k,v in full.predictor.state_dict().items())
    assert full.optimizer.state_dict()['param_groups']==resumed.optimizer.state_dict()['param_groups']
    for k,value in full.optimizer.state_dict()['state'].items():
        for name,item in value.items():
            assert torch.equal(item,resumed.optimizer.state_dict()['state'][k][name])
    assert [h['loss'] for h in full.history]==[h['loss'] for h in resumed.history]


def test_schedule_horizon_cannot_be_shorter_than_cap():
    with pytest.raises(ValueError,match='stopping cap'):PretrainConfig(epochs=20,schedule_epochs=19)
    assert PretrainConfig(epochs=20,schedule_epochs=30).to_dict()['epochs']==20
