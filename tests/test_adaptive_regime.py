import numpy as np
import pandas as pd
import pytest
from core.validation import adaptive_regime_guidance


def make_frame(n=360, mode='bull'):
    idx = pd.date_range('2023-01-01', periods=n, freq='h', tz='UTC')
    if mode == 'bull':
        close = np.linspace(100, 180, n)
        spread = np.full(n, 0.6)
    elif mode == 'bear':
        close = np.linspace(180, 100, n)
        spread = np.full(n, 0.6)
    elif mode == 'sideways':
        close = 120 + np.sin(np.arange(n) / 5) * 0.5
        spread = np.full(n, 0.2)
    else:
        close = np.linspace(100, 130, n)
        spread = np.full(n, 0.5)
        spread[-1] = 15.0
    return pd.DataFrame({'Open': close, 'High': close + spread,
                         'Low': close - spread, 'Close': close,
                         'Volume': np.full(n, 1000.0)}, index=idx)


def test_bull_regime_prefers_long_trend_following():
    out = adaptive_regime_guidance(make_frame(mode='bull'), {'signal': 'LONG'})
    assert out['regime'] == 'BULL'
    assert out['strategy'] == 'TREND_FOLLOWING_LONG_BIAS'
    assert out['signal_status'] == 'ALLOW_RESEARCH'
    assert out['execution'] == 'DISABLED'


def test_bear_regime_flags_long_conflict():
    out = adaptive_regime_guidance(make_frame(mode='bear'), {'signal': 'LONG'})
    assert out['regime'] == 'BEAR'
    assert out['signal_status'] == 'WAIT_CONFLICT'


def test_insufficient_history_means_no_trade():
    out = adaptive_regime_guidance(make_frame(n=210))
    assert out['regime'] == 'INSUFFICIENT_HISTORY'
    assert out['risk_multiplier'] == 0
    assert out['signal_status'] == 'WAIT'


def test_invalid_volatility_multiplier_rejected():
    with pytest.raises(ValueError):
        adaptive_regime_guidance(make_frame(), volatility_multiplier=1.0)


def test_sideways_market_recommends_range_research_with_reduced_risk():
    out = adaptive_regime_guidance(make_frame(mode='sideways'), {'signal': 'LONG'})
    assert out['regime'] == 'SIDEWAYS'
    assert out['strategy'] == 'RANGE_OR_MEAN_REVERSION_RESEARCH'
    assert out['risk_multiplier'] == 0.5
    assert out['signal_status'] == 'WAIT'


def test_abnormal_volatility_recommends_standing_aside():
    out = adaptive_regime_guidance(make_frame(mode='volatile'), {'signal': 'SHORT'})
    assert out['regime'] == 'HIGH_VOLATILITY'
    assert out['strategy'] == 'REDUCE_RISK_OR_STAND_ASIDE'
    assert out['risk_multiplier'] == 0.25
    assert out['signal_status'] == 'WAIT'


def test_shift_engine_confirms_stable_bull_regime():
    from core.validation import detect_regime_shift, adaptive_strategy_decision
    frame = make_frame(mode='bull')
    report = detect_regime_shift(frame, confirmation_bars=3)
    assert report['raw_regime'] == 'BULL'
    assert report['confirmed'] is True
    assert report['consecutive_bars'] >= 3
    decision = adaptive_strategy_decision(frame, {'signal': 'LONG'})
    assert decision['strategy'] == 'TREND_FOLLOWING_LONG_BIAS'
    assert decision['signal_status'] == 'ALLOW_RESEARCH'
    assert decision['execution'] == 'DISABLED'


def test_shift_engine_waits_during_unconfirmed_transition():
    from core.validation import detect_regime_shift, adaptive_strategy_decision
    frame = make_frame(mode='bull')
    # Append only one sharply declining candle: a single observation cannot
    # trigger a confirmed regime switch.
    last = frame.iloc[-1].copy()
    last['Open'] = 100.0
    last['High'] = 101.0
    last['Low'] = 90.0
    last['Close'] = 91.0
    last['Volume'] = 1000.0
    frame.loc[frame.index[-1] + pd.Timedelta(hours=1)] = last
    report = detect_regime_shift(frame, confirmation_bars=3)
    assert report['confirmed'] is False
    decision = adaptive_strategy_decision(frame, {'signal': 'SHORT'})
    assert decision['signal_status'] == 'WAIT_TRANSITION'
    assert decision['risk_multiplier'] == 0.0


def test_shift_engine_rejects_invalid_confirmation_count():
    from core.validation import detect_regime_shift
    with pytest.raises(ValueError):
        detect_regime_shift(make_frame(), confirmation_bars=0)


def test_backtest_supports_only_known_strategy_modes():
    from core.engine import backtest
    frame = make_frame(n=360, mode='bull')
    backtest(frame, strategy_mode='trend_following')
    backtest(frame, strategy_mode='mean_reversion')
    with pytest.raises(ValueError):
        backtest(frame, strategy_mode='future_oracle')


def test_walk_forward_strategy_selection_uses_training_then_oos_windows():
    from core.validation import walk_forward_strategy_selection
    frame = make_frame(n=620, mode='bull')
    folds, candidates, summary = walk_forward_strategy_selection(
        frame, warmup_bars=240, test_bars=120, step_bars=120,
        min_train_trades=1)
    assert len(folds) == 3
    assert set(folds['Selected strategy']).issubset(
        {'trend_following', 'mean_reversion', 'NO_TRADE'})
    assert len(candidates) == 6
    assert summary['Folds'] == 3
    assert 'test outcomes are not used' in summary['Strategy selection']


def test_walk_forward_strategy_selection_rejects_short_history():
    from core.validation import walk_forward_strategy_selection
    with pytest.raises(ValueError):
        walk_forward_strategy_selection(make_frame(n=250), warmup_bars=240, test_bars=120)
