import pytest
import torch
from bindra.heads.affinity import AffinityPrediction
from bindra.training.losses.affinity import AffinityLossConfig,AffinityTargets,affinity_loss,AffinityLossError
from bindra.training.losses.ranking import RankingLossConfig,margin_per_endpoint

def test_training_sigma_validation_and_ranking_provenance():
    values={'Kd':.8,'Ki':.5,'IC50':.6}
    assert AffinityLossConfig(endpoint_sigmas=values).to_dict()['endpoint_sigmas']==values
    with pytest.raises(AffinityLossError):AffinityLossConfig(endpoint_sigmas={'Kd':float('nan'),'Ki':.5,'IC50':.6})
    config=RankingLossConfig(weight=.1,endpoint_margins=values)
    assert margin_per_endpoint(config)==values
    assert config.to_dict()['margin_source']=='explicit training-only endpoint margins'

def test_balancing_changes_loss_not_reported_exact_errors():
    values=torch.zeros(4,3,requires_grad=True)
    target=AffinityTargets(endpoint_index=torch.tensor([0,2,2,2]),p_value=torch.tensor([2.,0.,0.,0.]),
        is_exact=torch.ones(4,dtype=torch.bool),is_primary=torch.ones(4,dtype=torch.bool),
        lower_bound=torch.full((4,),float('nan')),upper_bound=torch.full((4,),float('nan')))
    prediction=AffinityPrediction(values)
    plain=affinity_loss(prediction,target)
    balanced=affinity_loss(prediction,target,config=AffinityLossConfig(balance_exact_endpoints=True))
    assert float(balanced.exact_loss.detach())==pytest.approx(float(plain.exact_loss.detach())*2)
    assert balanced.exact_rmse==plain.exact_rmse
    balanced.total.backward()
    assert values.grad[:,1].abs().sum()==0
