"""Unverified transcriptions and alternate splits must not enter the main comparison."""
from bindra.manuscript.literature import build_registry


def test_primary_review_filter_and_protocol_separation(tmp_path):
    models={m['name']:m for m in build_registry(tmp_path)['models']}
    assert models['DeepDTA']['include_primary_numeric_comparison']
    assert not models['GraphDTA']['include_primary_numeric_comparison'] # alias of GIN
    assert models['GraphDTA (GIN)']['davis']=={'mse':.229,'ci':.893}
    assert not models['ELECTRA-DTA']['include_primary_numeric_comparison']
    assert models['SSM-DTA']['comparison_group']=='different_random_70_10_20'
    assert models['NHGNN-DTA']['comparison_group']=='different_random_80_10_10'
    assert models['ProSmith']['comparison_group']=='different_random_80_10_10'
    assert models['ProSmith']['davis']['mse']==.186
    assert models['FusionDTA']['davis']['mse']==.208
    assert models['FusionDTA (KD, large)']['davis']['mse']==.205
    assert all('kiba' not in m for m in models.values())
