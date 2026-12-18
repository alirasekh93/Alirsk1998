import numpy as np,pandas as pd
from core.engine import normalize_ohlcv,indicators,latest_signal,backtest,position_size

def sample(n=500):
    rng=np.random.default_rng(7); ret=rng.normal(.0002,.012,n); close=100*np.exp(np.cumsum(ret)); op=np.r_[close[0],close[:-1]]
    spread=np.abs(rng.normal(.5,.15,n)); idx=pd.date_range('2024-01-01',periods=n,freq='h',tz='UTC')
    return pd.DataFrame({'Open':op,'High':np.maximum(op,close)+spread,'Low':np.minimum(op,close)-spread,'Close':close,'Volume':rng.uniform(10,100,n)},index=idx)

def test_indicators_and_signal():
    d=sample(); assert len(indicators(d))>400; assert latest_signal(d)['signal'] in ('LONG','SHORT','WAIT')

def test_backtest_metrics_finite():
    m,t,e=backtest(sample()); assert m['Trades']>=0; assert np.isfinite(m['Final equity']); assert 'drawdown_pct' in e

def test_risk_cap():
    p=position_size(10000,100,95,1,2); assert p.notional<=20000+1e-8; assert p.risk_cash<=100+1e-8


def test_isolated_liquidation_estimate_direction_and_validation():
    from core.engine import estimate_isolated_liquidation_price
    long_liq=estimate_isolated_liquidation_price(100,'LONG',10,.005)
    short_liq=estimate_isolated_liquidation_price(100,'SHORT',10,.005)
    assert long_liq < 100 < short_liq
    assert np.isclose(long_liq,90.5)
    import pytest
    with pytest.raises(ValueError): estimate_isolated_liquidation_price(100,'LONG',200,.005)


def test_funding_payment_sign():
    from core.engine import estimate_funding_payment
    assert estimate_funding_payment(10000,.001,'LONG') == 10
    assert estimate_funding_payment(10000,.001,'SHORT') == -10
    assert estimate_funding_payment(10000,-.001,'LONG') == -10


def test_multi_timeframe_consensus():
    from core.engine import multi_timeframe_analysis
    d=sample()
    result=multi_timeframe_analysis({'1h':d,'4h':d})
    assert result['consensus'] in ('LONG','SHORT','MIXED')
    assert set(result['timeframes']) == {'1h','4h'}


def test_paper_account_open_close_and_short_pnl():
    from core.paper import PaperAccount
    account=PaperAccount(starting_cash=1000)
    p=account.open_position('BTC/USDT','SHORT',100,2,110,80,fee_rate=0.001)
    assert account.mark_to_market({'BTC/USDT':90}) < 1020
    result=account.close_position(p['id'],90,fee_rate=0.001)
    assert result['gross_pnl'] == 20
    assert result['net_pnl'] < 20
    assert not account.positions
    assert account.cash > 1000


def test_portfolio_risk_aggregate_and_symbol_caps():
    from core.risk import assess_portfolio, PortfolioLimits
    limits = PortfolioLimits(max_positions=3, max_total_risk_pct=2,
                              max_gross_exposure_pct=150,
                              max_symbol_exposure_pct=100,
                              max_daily_loss_pct=3)
    current = [{'symbol':'BTC/USDT','side':'LONG','entry':100,'qty':2,'stop':95}]
    candidate = {'symbol':'ETH/USDT','side':'SHORT','entry':100,'qty':2,'stop':105}
    result = assess_portfolio(1000, current, candidate, limits=limits)
    assert result['approved'] is True
    assert result['total_open_risk_pct'] == 2.0
    too_large = {'symbol':'BTC/USDT','side':'LONG','entry':100,'qty':10,'stop':95}
    blocked = assess_portfolio(1000, current, too_large, limits=limits)
    assert blocked['approved'] is False
    assert any('اکسپوژر نماد' in reason for reason in blocked['reasons'])


def test_portfolio_daily_loss_and_position_count_guards():
    from core.risk import assess_portfolio, PortfolioLimits
    limits = PortfolioLimits(max_positions=1, max_total_risk_pct=3,
                              max_gross_exposure_pct=200,
                              max_symbol_exposure_pct=100,
                              max_daily_loss_pct=2)
    pos = {'symbol':'BTC/USDT','side':'LONG','entry':100,'qty':1,'stop':95}
    result = assess_portfolio(1000, [], pos, realized_daily_pnl=-20, limits=limits)
    assert result['approved'] is False
    assert len(result['reasons']) == 1
    second = {'symbol':'ETH/USDT','side':'SHORT','entry':100,'qty':1,'stop':105}
    result2 = assess_portfolio(1000, [pos], second, limits=limits)
    assert result2['approved'] is False


def test_paper_daily_realized_pnl_uses_close_timestamp_and_net_fees():
    from core.paper import PaperAccount
    from datetime import datetime, timezone
    account = PaperAccount(starting_cash=1000)
    account.open_position('BTC/USDT', 'LONG', 100, 1, 90, 120,
                          fee_rate=0.001,
                          timestamp=datetime(2026, 12, 15, 10, tzinfo=timezone.utc))
    closed = account.close_position(1, 110, fee_rate=0.001,
                                    timestamp='2026-12-15T11:00:00Z')
    assert np.isclose(closed['net_pnl'], 9.79)
    assert np.isclose(account.realized_pnl('2026-12-15'), 9.79)
    assert account.realized_pnl('2026-12-14') == 0


def test_paper_bar_stop_wins_when_stop_and_target_both_hit():
    from core.paper import PaperAccount
    account = PaperAccount(starting_cash=1000)
    account.open_position('ETH/USDT', 'LONG', 100, 1, 95, 110, fee_rate=0,
                          timestamp='2026-12-15T10:00:00Z')
    exits = account.process_bar('ETH/USDT', 100, 112, 93,
                                timestamp='2026-12-15T11:00:00Z', fee_rate=0)
    assert len(exits) == 1
    assert exits[0]['exit'] == 95
    assert exits[0]['reason'] == 'STOP_BOTH_HIT'
    assert not account.positions
    assert account.realized_pnl('2026-12-15') == -5


def test_paper_bar_gap_through_stop_fills_at_open():
    from core.paper import PaperAccount
    account = PaperAccount(starting_cash=1000)
    account.open_position('BTC/USDT', 'SHORT', 100, 1, 105, 90, fee_rate=0)
    exits = account.process_bar('BTC/USDT', 110, 112, 108, fee_rate=0)
    assert exits[0]['exit'] == 110
    assert exits[0]['reason'] == 'STOP_GAP'


def test_paper_bar_rejects_invalid_ohlc():
    from core.paper import PaperAccount
    import pytest
    account = PaperAccount()
    with pytest.raises(ValueError):
        account.process_bar('BTC/USDT', 100, 95, 90)


def test_quality_detects_inconsistent_ohlc_and_engine_rejects_it():
    from core.quality import inspect_ohlcv
    import pytest
    d = sample(80)
    d.iloc[10, d.columns.get_loc('High')] = d.iloc[10]['Low'] - 1
    report = inspect_ohlcv(d)
    assert not report['valid']
    assert any('ناسازگار' in e for e in report['errors'])
    with pytest.raises(ValueError, match='Invalid market data'):
        normalize_ohlcv(d)


def test_quality_reports_missing_candles_and_duplicate_timestamps():
    from core.quality import inspect_ohlcv
    d = sample(80).drop(sample(80).index[30])
    d = pd.concat([d, d.iloc[[10]]]).sort_index(kind='stable')
    report = inspect_ohlcv(d, timeframe='1h', now=d.index[-1] + pd.Timedelta(hours=1))
    assert report['valid']
    assert report['duplicate_timestamps'] == 1
    assert report['missing_candles'] == 1
    assert report['warnings']


def test_quality_detects_negative_volume_and_stale_data():
    from core.quality import inspect_ohlcv
    d = sample(80)
    d.iloc[-1, d.columns.get_loc('Volume')] = -1
    report = inspect_ohlcv(d, max_age='30min', now=d.index[-1] + pd.Timedelta(hours=2))
    assert not report['valid']
    assert any('منفی' in e for e in report['errors'])
    assert any('قدیمی' in w for w in report['warnings'])


def test_quality_rejects_non_numeric_ohlc():
    from core.quality import inspect_ohlcv
    d = sample(80)
    d['Close'] = d['Close'].astype(object)
    d.iloc[5, d.columns.get_loc('Close')] = 'bad'
    report = inspect_ohlcv(d)
    assert not report['valid']


def test_rsi_handles_strong_one_way_uptrend():
    from core.engine import indicators
    idx = pd.date_range('2025-01-01', periods=100, freq='h', tz='UTC')
    close = np.arange(100, 200, dtype=float)
    d = pd.DataFrame({'Open': close, 'High': close + 1, 'Low': close - 1,
                      'Close': close, 'Volume': 10.0}, index=idx)
    assert indicators(d)['RSI14'].iloc[-1] == 100.0

def test_backtest_rejects_invalid_parameters():
    import pytest
    d = sample()
    with pytest.raises(ValueError, match='RR'):
        backtest(d, rr=0)
    with pytest.raises(ValueError, match='leverage'):
        backtest(d, leverage=21)
    with pytest.raises(ValueError, match='finite'):
        backtest(d, fee_rate=float('nan'))


def test_signal_gate_requires_data_quality_and_mtf_alignment():
    from core.decision import evaluate_signal
    signal = {'signal':'LONG','rsi':60,'atr':1,'entry':100}
    clean = {'valid':True,'warnings':[]}
    aligned = {'consensus':'LONG'}
    accepted = evaluate_signal(signal, quality=clean, mtf=aligned, volume_ratio=1.0)
    assert accepted['decision'] == 'CONFIRMED'
    opposed = evaluate_signal(signal, quality=clean, mtf={'consensus':'SHORT'}, volume_ratio=1.0)
    assert opposed['decision'] == 'WAIT'
    assert any(c['check']=='Multi-timeframe' and c['passed'] is False for c in opposed['checks'])


def test_signal_gate_blocks_stale_data_extreme_volatility_and_missing_volume():
    from core.decision import evaluate_signal
    signal = {'signal':'SHORT','rsi':40,'atr':8,'entry':100}
    quality = {'valid':True,'warnings':['آخرین کندل قدیمی است']}
    result = evaluate_signal(signal, quality=quality,
                             mtf={'consensus':'SHORT'}, volume_ratio=None)
    assert result['decision'] == 'WAIT'
    failed = {c['check'] for c in result['checks'] if c['passed'] is False}
    assert {'Data quality','Volatility'} <= failed
    assert any(c['check']=='Volume' and c['passed'] is None for c in result['checks'])


def test_rule_based_agents_expose_review_and_keep_execution_disabled():
    from core.agents import analyze
    d = sample(160)
    quality = {'valid':True,'warnings':[]}
    report = analyze(d, 'TEST/USDT', quality=quality, mtf={'consensus':'MIXED'})
    assert report['execution'] == 'DISABLED'
    assert report['review']['decision'] in ('WAIT','CONFIRMED')
    assert 'Chief' in report['agents'] and 'Skeptic' in report['agents']


def test_trade_risk_metrics_and_empty_input():
    from core.validation import trade_risk_metrics
    trades = pd.DataFrame({'net_pnl': [100.0, -50.0, 150.0, -25.0]})
    m = trade_risk_metrics(trades, 10000)
    assert m['Expectancy'] == 43.75
    assert m['Sharpe (per-trade)'] > 0
    assert m['Sortino (per-trade)'] > 0
    assert trade_risk_metrics(pd.DataFrame(), 10000)['Expectancy'] == 0


def test_walk_forward_is_chronological_and_out_of_sample():
    from core.validation import walk_forward_validation
    d = sample(500)
    folds, summary = walk_forward_validation(d, warmup_bars=120, test_bars=100, step_bars=100)
    assert len(folds) == 3
    assert folds.iloc[0]['Test start'] == str(d.index[120])
    assert folds.iloc[1]['Test start'] == str(d.index[220])
    assert summary['Folds'] == 3


def test_walk_forward_rejects_short_windows_and_insufficient_data():
    from core.validation import walk_forward_validation
    import pytest
    d = sample(100)
    with pytest.raises(ValueError): walk_forward_validation(d, warmup_bars=50, test_bars=60)
    with pytest.raises(ValueError): walk_forward_validation(d, warmup_bars=80, test_bars=80)


def test_monte_carlo_is_reproducible_and_reports_percentiles():
    from core.validation import monte_carlo_trades
    trades = pd.DataFrame({'net_pnl': [100.0, -60.0, 80.0, -20.0, 40.0]})
    a = monte_carlo_trades(trades, 1000, simulations=500, seed=42)
    b = monte_carlo_trades(trades, 1000, simulations=500, seed=42)
    assert a == b
    assert a['Terminal equity P05'] <= a['Terminal equity median'] <= a['Terminal equity P95']
    assert a['Ruin probability %'] == 0


def test_monte_carlo_rejects_empty_and_invalid_simulation_count():
    from core.validation import monte_carlo_trades
    import pytest
    with pytest.raises(ValueError): monte_carlo_trades(pd.DataFrame(), 1000)
    with pytest.raises(ValueError): monte_carlo_trades(pd.DataFrame({'net_pnl':[1]}), 1000, 10)


def test_train_only_parameter_selection_and_later_holdout_evaluation():
    from core.validation import optimize_train_then_test
    d = sample(500)
    grid, report = optimize_train_then_test(
        d, train_fraction=0.7, rr_values=(1.5, 2.0),
        atr_values=(1.0, 1.5), min_train_trades=1)
    assert len(grid) == 4
    assert report['Train end'] < report['Holdout start']
    assert report['Selected RR'] in (1.5, 2.0)
    assert report['Selected ATR multiplier'] in (1.0, 1.5)
    assert report['Holdout trades'] >= 0


def test_optimizer_rejects_invalid_split_and_unusable_grid():
    from core.validation import optimize_train_then_test
    import pytest
    d = sample(300)
    with pytest.raises(ValueError, match='fraction'):
        optimize_train_then_test(d, train_fraction=0.95)
    with pytest.raises(ValueError, match='minimum number'):
        optimize_train_then_test(d, rr_values=(1.0,), atr_values=(1.0,), min_train_trades=10000)


def test_backtest_uses_pretest_candles_for_indicator_warmup_without_trading_them():
    import pytest
    d = sample(260)
    start = 180
    metrics, trades, equity = backtest(d, start_index=start)
    assert not equity.empty
    assert equity.iloc[0]['time'] == d.index[start]
    assert equity.iloc[-1]['time'] == d.index[-1]
    assert metrics['Initial capital'] == 10000
    with pytest.raises(ValueError, match='start_index'):
        backtest(d, start_index=0)
    with pytest.raises(ValueError, match='start_index'):
        backtest(d, start_index=len(d))


def test_walk_forward_equity_windows_start_exactly_at_test_start():
    from core.validation import walk_forward_validation
    d = sample(500)
    folds, _ = walk_forward_validation(d, warmup_bars=120, test_bars=100,
                                       step_bars=100)
    assert folds.iloc[0]['Test start'] == str(d.index[120])
    assert folds.iloc[0]['Test end'] == str(d.index[219])
    assert folds.iloc[1]['Test start'] == str(d.index[220])


def test_parameter_sensitivity_compares_same_oos_folds_and_sorts_results():
    from core.validation import parameter_sensitivity
    d = sample(500)
    report = parameter_sensitivity(
        d, rr_values=(1.5, 2.0), atr_values=(1.0, 1.5),
        warmup_bars=120, test_bars=100, step_bars=100)
    assert len(report) == 4
    assert set(report['Folds']) == {3}
    assert report.iloc[0]['Median fold return %'] >= report.iloc[-1]['Median fold return %']
    assert set(report['RR']) == {1.5, 2.0}
    assert set(report['ATR multiplier']) == {1.0, 1.5}


def test_optimizer_holdout_starts_with_training_history_for_indicators():
    from core.validation import optimize_train_then_test
    d = sample(500)
    grid, report = optimize_train_then_test(
        d, train_fraction=0.7, rr_values=(1.5,), atr_values=(1.0,),
        min_train_trades=1)
    assert report['Holdout start'] == str(d.index[report['Split index']])
    assert 'training candles initialize indicators' in report['Indicator warmup'].lower()


def test_regime_classifier_detects_strong_bull_and_bear_trends():
    from core.validation import classify_market_regime
    idx = pd.date_range('2025-01-01', periods=500, freq='h', tz='UTC')
    for direction, expected in ((1, 'BULL'), (-1, 'BEAR')):
        close = 100 * np.exp(direction * np.arange(500) * 0.002)
        op = np.r_[close[0], close[:-1]]
        d = pd.DataFrame({'Open': op, 'High': np.maximum(op, close) * 1.001,
                          'Low': np.minimum(op, close) * .999,
                          'Close': close, 'Volume': 100.0}, index=idx)
        labels = classify_market_regime(d)
        assert labels.iloc[-1] == expected
        assert 'INSUFFICIENT_HISTORY' in set(labels.iloc[:30])


def test_regime_trade_attribution_uses_previous_completed_candle_only():
    from core.validation import regime_performance
    d = sample(500)
    entry_time = str(d.index[300])
    trades = pd.DataFrame({'entry_time': [entry_time], 'net_pnl': [125.0]})
    original = regime_performance(d, trades)
    altered = d.copy()
    # Change only the entry candle's close while keeping its OHLC internally valid.
    altered.iloc[300, altered.columns.get_loc('Close')] *= 1.2
    altered.iloc[300, altered.columns.get_loc('High')] = max(
        altered.iloc[300]['Open'], altered.iloc[300]['Close']) * 1.001
    altered.iloc[300, altered.columns.get_loc('Low')] = min(
        altered.iloc[300]['Open'], altered.iloc[300]['Close']) * .999
    changed = regime_performance(altered, trades)
    original_trade_regime = original.loc[original['Trades'] == 1, 'Regime'].iloc[0]
    changed_trade_regime = changed.loc[changed['Trades'] == 1, 'Regime'].iloc[0]
    assert original_trade_regime == changed_trade_regime
    assert original.loc[original['Regime'] == original_trade_regime, 'Net PnL'].iloc[0] == 125.0


def test_regime_performance_handles_empty_trades_and_invalid_threshold():
    from core.validation import classify_market_regime, regime_performance
    import pytest
    d = sample(260)
    report = regime_performance(d, pd.DataFrame())
    assert set(report['Regime']) == {'BULL', 'BEAR', 'SIDEWAYS', 'UNCLASSIFIED'}
    with pytest.raises(ValueError, match='threshold'):
        classify_market_regime(d, slope_threshold_pct=float('nan'))


def test_regime_performance_marks_trades_without_entry_time_unclassified():
    from core.validation import regime_performance
    d = sample(260)
    report = regime_performance(d, pd.DataFrame({'net_pnl': [10.0, -5.0]}))
    unclassified = report.loc[report['Regime'] == 'UNCLASSIFIED'].iloc[0]
    assert unclassified['Trades'] == 2


def test_market_matrix_compares_all_inputs_and_keeps_failures_visible():
    from core.validation import compare_market_matrix
    good = sample(260)
    bad = good.copy()
    bad.iloc[20, bad.columns.get_loc('High')] = bad.iloc[20]['Low'] - 1
    report = compare_market_matrix({'BTC | 1h': good, 'BROKEN | 4h': bad})
    assert len(report) == 2
    assert set(report['Status']) == {'OK', 'ERROR'}
    good_row = report[report['Market / timeframe'] == 'BTC | 1h'].iloc[0]
    bad_row = report[report['Market / timeframe'] == 'BROKEN | 4h'].iloc[0]
    assert good_row['Candles'] == 260
    assert good_row['Signal'] in ('LONG', 'SHORT', 'WAIT')
    assert 'Invalid' in bad_row['Error'] or 'ناسازگار' in bad_row['Error']


def test_market_matrix_rejects_empty_input():
    from core.validation import compare_market_matrix
    import pytest
    with pytest.raises(ValueError):
        compare_market_matrix({})


def test_market_discovery_filters_inactive_wrong_market_and_low_volume():
    from core.scanner import discover_crypto_symbols

    class FakeExchange:
        def load_markets(self):
            return {
                'BTC/USDT': {'active': True, 'quote': 'USDT', 'base': 'BTC', 'spot': True, 'swap': False},
                'ETH/USDT': {'active': True, 'quote': 'USDT', 'base': 'ETH', 'spot': True, 'swap': False},
                'DOGE/USDT': {'active': False, 'quote': 'USDT', 'base': 'DOGE', 'spot': True, 'swap': False},
                'BTC/USDC': {'active': True, 'quote': 'USDC', 'base': 'BTC', 'spot': True, 'swap': False},
                'BTC/USDT:USDT': {'active': True, 'quote': 'USDT', 'base': 'BTC', 'spot': False, 'swap': True},
            }

        def fetch_tickers(self, symbols):
            return {
                'BTC/USDT': {'quoteVolume': 100_000_000},
                'ETH/USDT': {'quoteVolume': 1_000_000},
            }

    found = discover_crypto_symbols('spot', min_quote_volume=5_000_000,
                                    top_n=10, exchange=FakeExchange())
    assert found == [{'symbol': 'BTC/USDT', 'quote_volume_24h': 100_000_000.0}]


def test_market_discovery_future_contracts_and_ordering():
    from core.scanner import discover_crypto_symbols

    class FakeExchange:
        def load_markets(self):
            return {
                'BTC/USDT:USDT': {'active': True, 'quote': 'USDT', 'base': 'BTC', 'swap': True},
                'ETH/USDT:USDT': {'active': True, 'quote': 'USDT', 'base': 'ETH', 'future': True},
                'XRP/USDT': {'active': True, 'quote': 'USDT', 'base': 'XRP', 'spot': True},
            }

        def fetch_tickers(self, symbols):
            return {'BTC/USDT:USDT': {'quoteVolume': 20},
                    'ETH/USDT:USDT': {'quoteVolume': 50}}

    found = discover_crypto_symbols('future', min_quote_volume=0,
                                    top_n=1, exchange=FakeExchange())
    assert found[0]['symbol'] == 'ETH/USDT:USDT'


def test_market_discovery_rejects_invalid_parameters():
    import pytest
    from core.scanner import discover_crypto_symbols
    with pytest.raises(ValueError):
        discover_crypto_symbols('options')
    with pytest.raises(ValueError):
        discover_crypto_symbols('spot', min_quote_volume=-1)
    with pytest.raises(ValueError):
        discover_crypto_symbols('spot', top_n=0)


def test_portfolio_correlation_guard_blocks_same_direction_exposure():
    from core.risk import assess_portfolio, PortfolioLimits
    rng = np.random.default_rng(123)
    rets = rng.normal(0, 0.01, 120)
    prices = pd.DataFrame({
        'BTC/USDT': 100 * np.cumprod(1 + rets),
        'ETH/USDT': 50 * np.cumprod(1 + rets * 0.98 + rng.normal(0, 0.0001, len(rets))),
    })
    existing = {'symbol': 'BTC/USDT', 'side': 'LONG', 'entry': 100,
                'qty': 0.1, 'stop': 90}
    proposed = {'symbol': 'ETH/USDT', 'side': 'LONG', 'entry': 50,
                'qty': 0.2, 'stop': 45}
    report = assess_portfolio(10000, [existing], proposed=proposed,
                              close_prices=prices,
                              limits=PortfolioLimits(max_directional_correlation=0.85))
    assert not report['approved']
    assert report['correlation_alerts'][0]['directional_correlation'] > 0.85


def test_portfolio_correlation_guard_allows_opposite_direction_hedge():
    from core.risk import assess_portfolio, PortfolioLimits
    rng = np.random.default_rng(321)
    rets = rng.normal(0, 0.01, 120)
    prices = pd.DataFrame({
        'BTC/USDT': 100 * np.cumprod(1 + rets),
        'ETH/USDT': 50 * np.cumprod(1 + rets + rng.normal(0, 0.0001, len(rets))),
    })
    existing = {'symbol': 'BTC/USDT', 'side': 'LONG', 'entry': 100,
                'qty': 0.1, 'stop': 90}
    proposed = {'symbol': 'ETH/USDT', 'side': 'SHORT', 'entry': 50,
                'qty': 0.2, 'stop': 55}
    report = assess_portfolio(10000, [existing], proposed=proposed,
                              close_prices=prices,
                              limits=PortfolioLimits(max_directional_correlation=0.85))
    assert report['approved']
    assert report['correlation_alerts'] == []


def test_portfolio_correlation_threshold_validation():
    import pytest
    from core.risk import PortfolioLimits
    with pytest.raises(ValueError):
        PortfolioLimits(max_directional_correlation=1.1)


def test_scan_crypto_multitimeframe_consensus_and_score(monkeypatch):
    import core.data
    import core.scanner
    from core.scanner import scan_crypto
    monkeypatch.setattr(core.data, 'fetch_crypto', lambda symbol, tf, limit, market, **kwargs: object())
    signals = {
        '1h': {'signal':'LONG','entry':100,'rsi':60,'atr':2,'ema20':99,'ema50':98,'reason':'up'},
        '4h': {'signal':'LONG','entry':100,'rsi':58,'atr':3,'ema20':99,'ema50':97,'reason':'up'},
        '1d': {'signal':'WAIT','entry':100,'rsi':50,'atr':4,'ema20':99,'ema50':99,'reason':'flat'},
    }
    monkeypatch.setattr(core.scanner, 'latest_signal', lambda frame: signals.pop(next(iter(signals))))
    result = scan_crypto(['BTC/USDT'], timeframe='1h', timeframes=['1h','4h','1d'])
    assert result[0]['mtf_consensus'] == 'LONG'
    assert result[0]['mtf_coverage'] == '3/3'
    assert result[0]['rank_score'] > 0
    assert '1h:LONG' in result[0]['timeframe_signals']


def test_scan_crypto_marks_partial_timeframe_coverage(monkeypatch):
    import core.data
    import core.scanner
    from core.scanner import scan_crypto
    def fake_fetch(symbol, tf, limit, market, **kwargs):
        if tf == '4h':
            raise RuntimeError('temporary outage')
        return object()
    monkeypatch.setattr(core.data, 'fetch_crypto', fake_fetch)
    monkeypatch.setattr(core.scanner, 'latest_signal', lambda frame: {
        'signal':'SHORT','entry':100,'rsi':40,'atr':2,'ema20':98,'ema50':99,'reason':'down'})
    result = scan_crypto(['ETH/USDT'], timeframe='1h', timeframes=['1h','4h'])
    assert result[0]['mtf_coverage'] == '1/2'
    assert result[0]['status'].startswith('PARTIAL:')


def test_monte_carlo_block_bootstrap_is_reproducible_and_reports_method():
    from core.validation import monte_carlo_trades
    trades = pd.DataFrame({'net_pnl': [10, -8, 12, -9, 11, -7, 13, -8]})
    a = monte_carlo_trades(trades, simulations=200, seed=19, method='block', block_size=3)
    b = monte_carlo_trades(trades, simulations=200, seed=19, method='block', block_size=3)
    assert a == b
    assert a['Method'] == 'Circular moving-block bootstrap'
    assert a['Block size'] == 3
    assert 0 <= a['Ruin probability %'] <= 100


def test_monte_carlo_rejects_invalid_bootstrap_method_and_block_size():
    import pytest
    from core.validation import monte_carlo_trades
    trades = pd.DataFrame({'net_pnl': [1, -1, 2, -2]})
    with pytest.raises(ValueError):
        monte_carlo_trades(trades, simulations=100, method='unknown')
    with pytest.raises(ValueError):
        monte_carlo_trades(trades, simulations=100, method='block', block_size=0)


def test_shared_capital_allocator_respects_aggregate_risk_and_ranking():
    from core.risk import allocate_portfolio_candidates, PortfolioLimits
    candidates = [
        {"symbol": "AAA/USDT", "side": "LONG", "entry": 100, "stop": 95, "score": 70},
        {"symbol": "BBB/USDT", "side": "SHORT", "entry": 50, "stop": 52, "score": 95},
        {"symbol": "CCC/USDT", "side": "LONG", "entry": 20, "stop": 19, "score": 60},
        {"symbol": "DDD/USDT", "side": "LONG", "entry": 10, "stop": 9, "score": 40},
    ]
    limits = PortfolioLimits(max_positions=5, max_total_risk_pct=2,
                             max_gross_exposure_pct=200,
                             max_symbol_exposure_pct=100,
                             max_daily_loss_pct=3)
    result = allocate_portfolio_candidates(10000, candidates, limits=limits,
                                           risk_per_trade_pct=1)
    assert result["allocations"][0]["symbol"] == "BBB/USDT"
    assert result["portfolio"]["approved"]
    assert result["portfolio"]["total_open_risk_pct"] <= 2 + 1e-9
    assert len(result["allocations"]) == 2
    assert len(result["rejected"]) == 2
    assert result["assumptions"]["execution"] == "not_executed"


def test_shared_capital_allocator_caps_symbol_and_rejects_bad_candidates():
    import pytest
    from core.risk import allocate_portfolio_candidates, PortfolioLimits
    limits = PortfolioLimits(max_positions=4, max_total_risk_pct=3,
                             max_gross_exposure_pct=200,
                             max_symbol_exposure_pct=50,
                             max_daily_loss_pct=3)
    result = allocate_portfolio_candidates(1000, [
        {"symbol": "AAA", "side": "LONG", "entry": 100, "stop": 90, "score": 10},
        {"symbol": "BAD", "side": "LONG", "entry": 100, "stop": 110, "score": 9},
    ], limits=limits, risk_per_trade_pct=1)
    assert result["allocations"][0]["notional"] <= 500 + 1e-9
    assert any(x["symbol"] == "BAD" for x in result["rejected"])
    with pytest.raises(ValueError):
        allocate_portfolio_candidates(1000, [], risk_per_trade_pct=0)


def test_portfolio_backtest_shared_equity_outputs_and_repeatability():
    from core.engine import portfolio_backtest
    d1 = sample(420)
    d2 = sample(420)
    # Force identical timestamps but distinct price paths.
    d2 = d2.copy(); d2['Open'] *= 1.7; d2['High'] *= 1.7; d2['Low'] *= 1.7; d2['Close'] *= 1.7
    kwargs = dict(initial_capital=10000, risk_pct=1, max_positions=2,
                  max_total_risk_pct=2, max_gross_exposure_pct=150)
    m1, t1, e1 = portfolio_backtest({'AAA/USDT': d1, 'BBB/USDT': d2}, **kwargs)
    m2, t2, e2 = portfolio_backtest({'AAA/USDT': d1, 'BBB/USDT': d2}, **kwargs)
    assert m1 == m2
    assert list(t1.columns) == list(t2.columns)
    assert np.allclose(e1.equity, e2.equity)
    assert m1['Max concurrent positions'] <= 2
    assert (e1.open_risk <= e1.equity.max() * 0.020001).all()  # fixed entry risk can drift as equity changes
    assert np.isfinite(m1['Final equity'])


def test_portfolio_backtest_rejects_bad_inputs_and_misaligned_data():
    from core.engine import portfolio_backtest
    import pytest
    d = sample(300)
    with pytest.raises(ValueError):
        portfolio_backtest({})
    with pytest.raises(ValueError):
        portfolio_backtest({'A': d}, max_positions=0)
    d2 = sample(300).copy()
    d2.index = d2.index + pd.Timedelta(minutes=30)
    with pytest.raises(ValueError):
        portfolio_backtest({'A': d, 'B': d2})


def test_exchange_order_constraints_round_down_and_reject_minimums():
    from core.exchange import validate_order_constraints, quantize_down
    assert quantize_down(1.239, .01) == 1.23
    ok = validate_order_constraints(1.239, 100.09, amount_step=.01,
                                    price_tick=.1, min_amount=.1, min_cost=10)
    assert ok['valid'] and ok['quantity'] == 1.23 and ok['price'] == 100.0
    bad = validate_order_constraints(.009, 100, amount_step=.01, min_amount=.01)
    assert not bad['valid'] and 'quantity_below_minimum' in bad['reasons']


def test_exchange_order_constraints_maximums_and_invalid_values():
    import pytest
    from core.exchange import validate_order_constraints
    result = validate_order_constraints(3, 100, max_amount=2, max_cost=200)
    assert not result['valid']
    assert {'quantity_above_maximum', 'notional_above_maximum'} <= set(result['reasons'])
    with pytest.raises(ValueError): validate_order_constraints(float('nan'), 10)


def test_futures_position_cashflows_multiple_funding_events():
    from core.engine import futures_position_cashflows
    long = futures_position_cashflows(10000, 'LONG', [.001, -.0005], .0004)
    short = futures_position_cashflows(10000, 'SHORT', [.001, -.0005], .0004)
    assert np.isclose(long['funding_cost'], 5)
    assert np.isclose(short['funding_cost'], -5)
    assert long['funding_events'] == 2
    assert np.isclose(long['total_cost_estimate'], 13)


def test_futures_cashflows_reject_invalid_rates():
    import pytest
    from core.engine import futures_position_cashflows
    with pytest.raises(ValueError): futures_position_cashflows(1000, 'LONG', [.1])


def _trend_frame(n=250):
    x = np.arange(n)
    close = 100 * np.exp(.0008*x + .008*np.sin(x/5))
    open_ = np.r_[close[0], close[:-1]]
    idx = pd.date_range('2024-01-01', periods=n, freq='h', tz='UTC')
    return pd.DataFrame({'Open':open_, 'High':np.maximum(open_,close)*1.003,
                         'Low':np.minimum(open_,close)*.997, 'Close':close,
                         'Volume':100}, index=idx)


def test_portfolio_backtest_applies_timestamped_funding_to_open_position():
    from core.engine import portfolio_backtest
    frame = _trend_frame()
    event_ts = int(pd.Timestamp('2024-01-03T08:00:00Z').timestamp()*1000)
    base, base_trades, _ = portfolio_backtest({'BTC/USDT':frame}, max_positions=1)
    funded, funded_trades, _ = portfolio_backtest(
        {'BTC/USDT':frame}, max_positions=1,
        funding_events={'BTC/USDT':[{'timestamp':event_ts,'funding_rate':.001,'mark_price':104.2}]})
    assert funded['Funding events applied'] == 1
    assert np.isclose(funded['Funding cost'], 104.2 * float(base_trades.iloc[0].qty) * .001)
    assert funded['Final equity'] < base['Final equity']
    assert funded_trades.iloc[0].funding_cost > 0


def test_portfolio_funding_rejects_missing_mark_price_and_unknown_symbol():
    import pytest
    from core.engine import portfolio_backtest
    frame = _trend_frame()
    event_ts = int(pd.Timestamp('2024-01-03T08:00:00Z').timestamp()*1000)
    with pytest.raises(ValueError):
        portfolio_backtest({'BTC/USDT':frame}, funding_events={'BTC/USDT':[{'timestamp':event_ts,'funding_rate':.001}]})
    with pytest.raises(ValueError):
        portfolio_backtest({'BTC/USDT':frame}, funding_events={'ETH/USDT':[]})


def test_generic_public_funding_history_and_contract_specs_with_mock_client():
    from core.exchange import fetch_funding_history, fetch_contract_specs
    class FakeClient:
        def __init__(self):
            self.markets = {'BTC/USDT:USDT': {'symbol':'BTC/USDT:USDT','swap':True,
                'base':'BTC','quote':'USDT','settle':'USDT','contractSize':1,
                'linear':True,'inverse':False,'maker':.0002,'taker':.0005,
                'limits':{'amount':{'min':.001,'max':100},'cost':{'min':5}},
                'info':{'filters':[{'filterType':'LOT_SIZE','stepSize':'0.001','minQty':'0.001','maxQty':'100'},
                    {'filterType':'PRICE_FILTER','tickSize':'0.10'},
                    {'filterType':'MIN_NOTIONAL','notional':'5'}]}}}
        def load_markets(self): return self.markets
        def market(self, symbol): return self.markets[symbol]
        def fetch_funding_rate_history(self, symbol, since=None, limit=None):
            return [{'timestamp':1700000000000,'fundingRate':.0001,'markPrice':35000}]
    client=FakeClient()
    events=fetch_funding_history('kraken', 'BTC/USDT:USDT', limit=10, client=client)
    specs=fetch_contract_specs('kraken', 'BTC/USDT:USDT', client=client)
    assert events[0]['funding_rate'] == .0001 and events[0]['mark_price'] == 35000
    assert specs['min_amount'] == .001
    assert specs['min_notional'] == 5


def test_public_provider_allowlist_excludes_binance():
    from core.data import SUPPORTED_PUBLIC_EXCHANGES, _public_exchange
    import pytest
    assert 'binance' not in SUPPORTED_PUBLIC_EXCHANGES
    with pytest.raises(ValueError):
        _public_exchange('binance', 'spot')


def test_exchange_independent_csv_loader_normalizes_and_sorts():
    from core.independent_data import load_ohlcv_csv
    csv = b'timestamp,open,high,low,close,volume\n2024-01-01T01:00:00Z,10,12,9,11,4\n2024-01-01T00:00:00Z,9,11,8,10,3\n'
    d = load_ohlcv_csv(csv)
    assert len(d) == 2 and d.index.is_monotonic_increasing
    assert d.index.tz is not None and list(d.columns) == ['Open','High','Low','Close','Volume']


def test_exchange_independent_csv_rejects_invalid_ohlc_and_duplicates():
    import pytest
    from core.independent_data import load_ohlcv_csv
    bad = b'timestamp,open,high,low,close,volume\n2024-01-01,10,9,8,10,1\n'
    with pytest.raises(ValueError, match='OHLC'):
        load_ohlcv_csv(bad)
    duplicate = b'timestamp,open,high,low,close,volume\n2024-01-01,10,11,9,10,1\n2024-01-01,10,11,9,10,1\n'
    with pytest.raises(ValueError, match='تکراری'):
        load_ohlcv_csv(duplicate)


def test_cross_source_price_comparison_flags_divergence():
    from core.independent_data import compare_ohlcv_sources
    idx = pd.date_range('2024-01-01', periods=3, freq='h', tz='UTC')
    a = pd.DataFrame({'Open':[100]*3,'High':[102]*3,'Low':[99]*3,'Close':[100]*3,'Volume':[1]*3}, index=idx)
    b = a.copy(); b['Close'] = [102]*3; b['High'] = [103]*3
    result = compare_ohlcv_sources({'A':a,'B':b}, price_tolerance_pct=.5)
    assert result['aligned_rows'] == 3 and result['within_tolerance'] is False
    assert result['max_close_spread_pct'] > .5


def test_overfit_diagnostics_flags_weak_holdout_and_profit_concentration():
    from core.validation import overfit_diagnostics
    train = pd.DataFrame({'net_pnl': [10.0, 8.0, -2.0, 9.0] * 8})
    holdout = pd.DataFrame({'net_pnl': [100.0] + [-20.0] * 19})
    report = overfit_diagnostics(train, holdout, simulations=300, seed=4)
    assert report['Training']['Trades'] == 32
    assert report['Holdout']['Trades'] == 20
    assert len(report['Holdout mean trade PnL bootstrap 95% CI']) == 2
    assert any('half' in warning for warning in report['Warnings'])


def test_overfit_diagnostics_is_reproducible_and_handles_empty_holdout():
    from core.validation import overfit_diagnostics
    train = pd.DataFrame({'net_pnl': [2.0, -1.0] * 12})
    empty = overfit_diagnostics(train, pd.DataFrame(), simulations=200, seed=9)
    assert empty['Bootstrap simulations'] == 0
    assert empty['Holdout mean trade PnL bootstrap 95% CI'] == [None, None]
    a = overfit_diagnostics(train, pd.DataFrame({'net_pnl': [3.0, -1.0] * 12}), 200, 9)
    b = overfit_diagnostics(train, pd.DataFrame({'net_pnl': [3.0, -1.0] * 12}), 200, 9)
    assert a['Holdout mean trade PnL bootstrap 95% CI'] == b['Holdout mean trade PnL bootstrap 95% CI']


def test_overfit_diagnostics_rejects_invalid_inputs():
    import pytest
    from core.validation import overfit_diagnostics
    with pytest.raises(ValueError):
        overfit_diagnostics(pd.DataFrame(), pd.DataFrame(), simulations=100)
    with pytest.raises(ValueError):
        overfit_diagnostics(pd.DataFrame({'net_pnl': [float('inf')]}), pd.DataFrame(), simulations=200)
