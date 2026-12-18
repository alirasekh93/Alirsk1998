import numpy as np
import pandas as pd
import pytest
from core.performance import performance_diagnostics


def fixture_data():
    idx = pd.date_range('2024-01-01', periods=260, freq='h', tz='UTC')
    close = np.linspace(100, 130, len(idx))
    frame = pd.DataFrame({'Open': close, 'High': close + 1, 'Low': close - 1,
                          'Close': close, 'Volume': 100.0}, index=idx)
    trades = pd.DataFrame({'net_pnl': [20.0, -10.0, 5.0],
                           'entry_time': [str(idx[220]), str(idx[230]), str(idx[240])]})
    equity = pd.DataFrame({'time': idx[1:5], 'equity': [10100, 9900, 10000, 10200]})
    return frame, trades, equity


def test_performance_diagnostics_calculates_trade_and_benchmark_metrics():
    frame, trades, equity = fixture_data()
    report = performance_diagnostics(frame, trades, equity, 10000, final_equity=10150)
    s = report['summary']
    assert s['Profit factor'] == pytest.approx(2.5)
    assert s['Expectancy per trade'] == pytest.approx(5.0)
    assert s['Closed trades'] == 3
    assert s['Buy & hold return % (gross, long-only)'] == pytest.approx(30.0)
    assert s['Strategy excess return vs buy & hold (pp)'] == pytest.approx(-28.5)
    assert 'BULL' in set(report['regime_performance']['Regime'])


def test_performance_drawdown_and_recovery_metrics():
    frame, trades, _ = fixture_data()
    equity = pd.DataFrame({'equity': [10000, 11000, 9000, 10500, 11000, 11200]})
    s = performance_diagnostics(frame, trades, equity, 10000, 11200)['summary']
    assert s['Maximum drawdown %'] == pytest.approx(-18.18181818)
    assert s['Maximum drawdown cash'] == pytest.approx(-2000)
    assert s['Recovery after deepest trough (bars; null = not recovered)'] == 2
    assert s['Recovery factor'] == pytest.approx(0.6)


def test_performance_validation_and_empty_trades():
    frame, _, equity = fixture_data()
    result = performance_diagnostics(frame, pd.DataFrame(), equity, 10000, 10000)
    assert result['summary']['Closed trades'] == 0
    with pytest.raises(ValueError):
        performance_diagnostics(frame, pd.DataFrame(), equity, 0)
    bad = frame.copy(); bad['Close'] = -1
    with pytest.raises(ValueError):
        performance_diagnostics(bad, pd.DataFrame(), equity, 10000)


def test_final_settlement_is_included_in_drawdown():
    frame, trades, _ = fixture_data()
    equity = pd.DataFrame({'equity': [10000, 10500, 10400]})
    s = performance_diagnostics(frame, trades, equity, 10000, 9800)['summary']
    assert s['Maximum drawdown cash'] == pytest.approx(-700)
    assert s['Maximum drawdown %'] == pytest.approx(-700 / 10500 * 100)
