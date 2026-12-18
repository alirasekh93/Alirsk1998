import numpy as np
import pandas as pd

from core.paper import PaperAccount
from core.risk import PortfolioLimits
import core.adaptive_portfolio as adaptive


def frame(marker):
    idx = pd.date_range('2025-01-01', periods=260, freq='h', tz='UTC')
    close = np.linspace(100, 110, len(idx))
    return pd.DataFrame({
        'Open': close, 'High': close + 1, 'Low': close - 1,
        'Close': close + marker, 'Volume': 1000.0,
    }, index=idx)


def fake_signal(data, rr=2.0, atr_mult=1.5):
    marker = round(float(data['Close'].iloc[-1] - np.linspace(100, 110, len(data))[-1]))
    side = {1: 'LONG', 2: 'SHORT', 3: 'LONG'}[marker]
    entry = float(data['Close'].iloc[-1])
    return {'signal': side, 'entry': entry,
            'stop': entry - 2 if side == 'LONG' else entry + 2,
            'target': entry + 4 if side == 'LONG' else entry - 4,
            'ema20': entry + 1 if side == 'LONG' else entry - 1,
            'ema50': entry - 1 if side == 'LONG' else entry + 1,
            'timestamp': str(data.index[-1]), 'atr': 1.0, 'rsi': 60.0}


def fake_decision(data, signal, confirmation_bars=3):
    marker = round(float(data['Close'].iloc[-1] - np.linspace(100, 110, len(data))[-1]))
    regime = {1: 'BULL', 2: 'BEAR', 3: 'SIDEWAYS'}[marker]
    return {'signal_status': 'ALLOW_RESEARCH' if regime in ('BULL', 'BEAR') else 'WAIT',
            'raw_regime': regime, 'confirmed': True,
            'reason': 'test fixture'}


def test_regime_gate_and_shared_allocation(monkeypatch):
    monkeypatch.setattr(adaptive, 'latest_signal', fake_signal)
    monkeypatch.setattr(adaptive, 'adaptive_strategy_decision', fake_decision)
    report = adaptive.build_regime_aware_portfolio(
        {'AAA/USDT': frame(1), 'BBB/USDT': frame(2), 'CCC/USDT': frame(3)},
        equity=10000, risk_per_trade_pct=0.5,
        limits=PortfolioLimits(max_positions=3, max_total_risk_pct=1.0,
                               max_gross_exposure_pct=100.0,
                               max_symbol_exposure_pct=100.0))
    statuses = report['decisions'].set_index('symbol')['status'].to_dict()
    assert statuses['AAA/USDT'] == 'ALLOCATED'
    assert statuses['BBB/USDT'] == 'ALLOCATED'
    assert statuses['CCC/USDT'] == 'WAIT'
    assert len(report['allocations']) == 2
    assert report['portfolio']['total_open_risk_pct'] <= 1.0
    assert report['assumptions']['execution'] == 'not_executed'


def test_regime_conflict_is_not_allocated(monkeypatch):
    monkeypatch.setattr(adaptive, 'latest_signal', fake_signal)
    monkeypatch.setattr(adaptive, 'adaptive_strategy_decision', fake_decision)
    # Marker 1 gives LONG, while a forced BEAR decision creates a conflict.
    monkeypatch.setattr(adaptive, 'adaptive_strategy_decision',
                        lambda *a, **k: {'signal_status': 'WAIT_CONFLICT',
                                         'raw_regime': 'BEAR', 'confirmed': True,
                                         'reason': 'conflict'})
    report = adaptive.build_regime_aware_portfolio({'AAA/USDT': frame(1)}, 10000)
    assert report['allocations'] == []
    assert report['decisions'].iloc[0]['status'] == 'WAIT_CONFLICT'


def test_paper_router_opens_only_once_and_never_executes_exchange_orders():
    account = PaperAccount(starting_cash=10000)
    allocation = [{'symbol': 'AAA/USDT', 'side': 'LONG', 'entry': 100.0,
                   'stop': 98.0, 'target': 104.0, 'qty': 10.0,
                   'risk_cash': 20.0}]
    limits = PortfolioLimits(max_positions=3, max_total_risk_pct=3.0,
                             max_gross_exposure_pct=200.0,
                             max_symbol_exposure_pct=100.0)
    opened = adaptive.open_allocations_in_paper(account, allocation, limits,
                                                equity=10000)
    assert len(opened) == 1
    assert len(account.positions) == 1
    assert len(adaptive.open_allocations_in_paper(account, allocation, limits,
                                                  equity=10000)) == 0
    assert len(account.history) == 1


def test_paper_router_caps_risk_reference_at_actual_account_starting_cash():
    account = PaperAccount(starting_cash=1000)
    allocation = [{'symbol': 'AAA/USDT', 'side': 'LONG', 'entry': 100.0,
                   'stop': 90.0, 'target': 120.0, 'qty': 30.0,
                   'risk_cash': 300.0}]
    limits = PortfolioLimits(max_positions=3, max_total_risk_pct=3.0,
                             max_gross_exposure_pct=200.0,
                             max_symbol_exposure_pct=100.0)
    opened = adaptive.open_allocations_in_paper(
        account, allocation, limits, equity=100000)
    assert opened == []
    assert account.positions == []


def test_paper_account_roundtrip_persists_positions_history_and_bar_cursor(tmp_path):
    from core.paper_store import save_paper_account, load_paper_account
    account = PaperAccount(starting_cash=5000)
    account.last_processed_bar = {'AAA/USDT': '2025-01-01T00:00:00+00:00'}
    account.open_position('AAA/USDT', 'LONG', 100, 1, 95, 110)
    path = tmp_path / 'paper.json'
    save_paper_account(account, path)
    restored = load_paper_account(path)
    assert restored.starting_cash == 5000
    assert restored.cash == account.cash
    assert restored.positions == account.positions
    assert restored.history == account.history
    assert restored.last_processed_bar == account.last_processed_bar


def test_paper_cycle_processes_each_bar_once_and_routes_allocations(monkeypatch):
    from core.paper_cycle import run_paper_cycle
    account = PaperAccount(starting_cash=10000)
    limits = PortfolioLimits(max_positions=2, max_total_risk_pct=1.0,
                             max_gross_exposure_pct=100.0,
                             max_symbol_exposure_pct=100.0)
    idx = pd.date_range('2025-01-01', periods=260, freq='h', tz='UTC')
    close = np.linspace(100, 110, len(idx)) + 1
    data = pd.DataFrame({'Open': close, 'High': close + .5,
                         'Low': close - .5, 'Close': close,
                         'Volume': 1000.0}, index=idx)
    monkeypatch.setattr('core.adaptive_portfolio.latest_signal', lambda d, **k: {
        'signal': 'LONG', 'entry': float(d.Close.iloc[-1]),
        'stop': float(d.Close.iloc[-1])-2, 'target': float(d.Close.iloc[-1])+4,
        'ema20': float(d.Close.iloc[-1])+1, 'ema50': float(d.Close.iloc[-1])-1,
        'timestamp': str(d.index[-1]), 'atr': 1.0, 'rsi': 60.0})
    monkeypatch.setattr('core.adaptive_portfolio.adaptive_strategy_decision', lambda *a, **k: {
        'signal_status':'ALLOW_RESEARCH','raw_regime':'BULL','confirmed':True,'reason':'test'})
    first = run_paper_cycle(account, {'AAA/USDT': data}, limits)
    second = run_paper_cycle(account, {'AAA/USDT': data}, limits)
    assert len(first['processed_bars']) == 1
    assert len(second['processed_bars']) == 0
    assert len(first['opened']) == 1
    assert len(account.positions) == 1
    assert first['execution'] == 'paper_only_no_exchange_orders'
