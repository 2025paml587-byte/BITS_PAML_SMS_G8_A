import pandas as pd

from src.a3.cost_model_validator import engine_payload, h3_verdict


def test_engine_payload_uses_float64_aggregates():
    assert engine_payload(5, 10, 4) == 3392
    assert engine_payload(2, 6, 1) == 216


def test_h3_requires_both_original_thresholds():
    table = pd.DataFrame({'d_features': [10, 10], 'n_workers': [4, 4],
                          'k_clusters': [2, 8], 'speedup': [1.5, 3.0]})
    assert h3_verdict(table)['verdict'] == 'Supported'
    table.loc[1, 'speedup'] = 2.0
    assert h3_verdict(table)['verdict'] == 'Partial'
    table.loc[0, 'speedup'] = 2.3
    assert h3_verdict(table)['verdict'] == 'Refuted'
