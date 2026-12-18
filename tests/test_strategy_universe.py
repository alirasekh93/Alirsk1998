import numpy as np
import pandas as pd
import pytest

from core.validation import holm_adjust, compare_strategy_universe, _binomial_sign_pvalue


def candles(n=420, seed=123):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.00015, 0.009, n)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.maximum(np.abs(rng.normal(0.35, 0.1, n)), 0.03)
    idx = pd.date_range('2024-01-01', periods=n, freq='h', tz='UTC')
    return pd.DataFrame({
        'Open': open_, 'High': np.maximum(open_, close) + spread,
        'Low': np.minimum(open_, close) - spread,
        'Close': close, 'Volume': rng.uniform(10, 100, n),
    }, index=idx)


def test_holm_adjustment_preserves_order_and_monotonicity():
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adjusted, [0.04, 0.09, 0.09, 0.2])
    assert all(0 <= p <= 1 for p in adjusted)


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        holm_adjust([0.1, float('nan')])
    with pytest.raises(ValueError):
        holm_adjust([1.1])


def test_exact_sign_test_direction_and_empty_sample():
    assert _binomial_sign_pvalue(10, 0) < 0.01
    assert _binomial_sign_pvalue(0, 10) > 0.99
    assert _binomial_sign_pvalue(0, 0) == 1.0


def test_strategy_universe_reports_full_family_and_adjustment():
    d1, d2 = candles(seed=1), candles(seed=2)
    report, summary = compare_strategy_universe(
        {'BTC/USDT | 1h': d1, 'ETH/USDT | 4h': d2},
        strategies=('trend_following', 'mean_reversion'),
        min_trades_for_inference=5)
    assert len(report) == 4
    assert summary['Tested combinations'] == 4
    assert 'Holm adjusted p' in report
    assert 'Family-wise flag' in report
    assert report['Holm adjusted p'].between(0, 1).all()
    assert summary['Correction'] == 'Holm-Bonferroni family-wise error control'


def test_strategy_universe_flags_small_samples_and_rejects_bad_inputs():
    d = candles()
    report, summary = compare_strategy_universe(
        {'BTC/USDT | 1h': d}, strategies=('trend_following',),
        min_trades_for_inference=200)
    assert not bool(report.iloc[0]['Inference eligible'])
    assert summary['Inference-eligible combinations'] == 0
    with pytest.raises(ValueError):
        compare_strategy_universe({}, strategies=('trend_following',))
    with pytest.raises(ValueError):
        compare_strategy_universe({'x': d}, strategies=('unknown',))
