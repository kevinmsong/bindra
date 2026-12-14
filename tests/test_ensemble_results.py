"""Study completion must reflect matched frozen queries and actual draw budgets."""
import pandas as pd
import pytest
from bindra.manuscript.artifacts import write_json
from bindra.manuscript.ensemble_results import generator_results


@pytest.mark.parametrize('queries,draws',[(['q1','q2'],99),(['q1'],100)])
def test_generator_report_rejects_missing_queries_or_unmatched_draw_budgets(tmp_path,queries,draws):
    root=tmp_path;folder=root/'generator/structured/seed-20261001';folder.mkdir(parents=True)
    pd.DataFrame({'pair_id':['q1','q2']}).to_parquet(root/'generator/queries.parquet',index=False)
    write_json(folder/'complete.json',{'n_queries':len(queries)})
    write_json(folder/'evaluation.json',{'queries':[{'query':query,'n_samples':draws} for query in queries]})
    with pytest.raises(ValueError,match='unmatched frozen query/draw budgets'):generator_results(root)
