import numpy as np
import pandas as pd
import pytest
from core.two_leg_liquidity import evaluate_two_leg_liquidity_setup


def frame_from_close(close):
    close = np.asarray(close, dtype=float)
    idx = pd.date_range('2024-01-01', periods=len(close), freq='h', tz='UTC')
    return pd.DataFrame({'Open': close, 'High': close + 0.4,
                         'Low': close - 0.4, 'Close': close,
                         'Volume': 1000.0}, index=idx)


def test_insufficient_history_waits():
    out = evaluate_two_leg_liquidity_setup(frame_from_close(np.linspace(100, 90, 15)))
    assert out['status'] == 'WAIT'
    assert out['execution'] == 'DISABLED'


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        evaluate_two_leg_liquidity_setup(frame_from_close(np.linspace(100, 90, 80)), min_leg_ratio=2, max_leg_ratio=1)


def test_no_complete_pattern_waits_and_never_executes():
    out = evaluate_two_leg_liquidity_setup(frame_from_close(np.linspace(100, 90, 100)))
    assert out['status'] == 'WAIT'
    assert out['side'] is None
    assert out['execution'] == 'DISABLED'


def test_missing_ohlc_columns_waits():
    out = evaluate_two_leg_liquidity_setup(pd.DataFrame({'Close': np.arange(100) + 1}))
    assert out['status'] == 'WAIT'


def test_bullish_two_leg_liquidity_sweep_with_confirmation_returns_research_signal():
    n = 50
    anchors = {0: 110, 10: 120, 20: 100, 30: 112, 47: 103, 48: 101, 49: 102}
    x = np.arange(n)
    keys = sorted(anchors)
    close = np.interp(x, keys, [anchors[k] for k in keys])
    opn = close.copy(); high = close + 0.25; low = close - 0.25
    opn[-2], close[-2], high[-2], low[-2] = 100.5, 100.0, 101.0, 99.5
    opn[-1], close[-1], high[-1], low[-1] = 99.0, 102.0, 103.0, 98.0
    high[10], low[20], high[30] = 120, 100, 112
    idx = pd.date_range('2024-01-01', periods=n, freq='h', tz='UTC')
    frame = pd.DataFrame({'Open': opn, 'High': high, 'Low': low, 'Close': close}, index=idx)
    out = evaluate_two_leg_liquidity_setup(frame)
    assert out['status'] == 'RESEARCH_SIGNAL'
    assert out['side'] == 'LONG'
    assert out['entry'] == 102.0
    assert out['stop_loss'] == 98.0
    assert out['tp1'] == 106.0
    assert out['execution'] == 'DISABLED'
