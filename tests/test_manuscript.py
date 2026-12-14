import numpy as np
import pytest
from bindra.manuscript.protocol import load_benchmark, regression_metrics
from bindra.eval.metrics import _concordance_index

def brute_ci(y,p):
    numerator=denominator=0
    for i in range(len(y)):
        for j in range(i):
            if y[i]==y[j]:continue
            denominator+=1
            numerator+=0.5 if p[i]==p[j] else float((y[i]-y[j])*(p[i]-p[j])>0)
    return numerator/denominator if denominator else np.nan

def test_comparable_pairs_with_ties():
    rng=np.random.default_rng(42)
    for _ in range(50):
        y=rng.integers(0,4,20);p=rng.integers(0,3,20)
        assert _concordance_index(y,p)==pytest.approx(brute_ci(y,p))
    assert _concordance_index(np.array([1,1,2]),np.array([1,1,2]))==1
    assert _concordance_index(np.arange(3),np.ones(3))==.5
    assert np.isnan(_concordance_index(np.ones(3),np.arange(3)))

@pytest.mark.parametrize("name,size",[("davis",5010),("kiba",19709)])
def test_official_indexing(name,size):
    from pathlib import Path
    if not Path("data/external",name,"Y").exists():pytest.skip("external dataset unavailable")
    x=load_benchmark(name)
    assert len(x.test)==size
    for i in range(5):
        train,val=x.inner(i)
        assert not set(train)&set(val)
        assert not set(train)&set(x.test)
        assert not set(val)&set(x.test)
        assert len(train)+len(val)+len(x.test)==len(x.frame)

def test_scale_and_rm2():
    y=np.array([5.,6.,7.,8.]);p=y.copy()
    out=regression_metrics(y,p,scale="pKd",threshold=7)
    assert out["mse"]==0 and out["rm2_deepdta"]==pytest.approx(1)
    assert out["average_precision"]==1
    transfer=regression_metrics(y,p,scale="KIBA_score",magnitude=False)
    assert "mse" not in transfer and "rm2_deepdta" not in transfer

def test_bindingdb_cli_uses_comparable_pair_ci():
    from bindra.cli.evaluate import _metrics
    y=np.repeat([5.,6.,7.],30);p=np.linspace(4.9,7.1,len(y))
    report=_metrics(y,p,np.zeros(len(y),int),np.ones(len(y),bool))
    assert report['overall']['concordance_index']==pytest.approx(1.)
    assert report['overall']['mse']==pytest.approx(np.mean((y-p)**2))
