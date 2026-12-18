import json
from datetime import date
import pytest
from core.paper import PaperAccount
from core.paper_reporting import daily_paper_report
from paper_runner import load_config


def test_daily_report_counts_closed_trades_and_net_pnl():
    account = PaperAccount(starting_cash=1000)
    account.open_position('BTC/USDT', 'LONG', 100, 1, 90, 120,
                          timestamp='2026-12-16T08:00:00+00:00', fee_rate=0)
    account.close_position(1, 110, timestamp='2026-12-16T09:00:00+00:00', fee_rate=0)
    report = daily_paper_report(account, date(2026, 12, 16))
    assert report['opened'] == 1
    assert report['closed'] == 1
    assert report['wins'] == 1
    assert report['realized_net_pnl'] == 10
    assert report['win_rate_pct'] == 100


def test_daily_report_no_closed_trades_has_no_fake_win_rate():
    account = PaperAccount(starting_cash=1000)
    report = daily_paper_report(account, '2026-12-16')
    assert report['closed'] == 0
    assert report['win_rate_pct'] is None


def test_runner_config_validates_interval_and_symbols(tmp_path):
    path = tmp_path / 'cfg.json'
    cfg = {'exchange_id':'kraken','market_type':'spot','timeframe':'1h',
           'symbols':['BTC/USDT'],'account_path':'paper.json','report_dir':'reports',
           'poll_seconds':300}
    path.write_text(json.dumps(cfg))
    assert load_config(str(path))['poll_seconds'] == 300
    cfg['poll_seconds'] = 5
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_config(str(path))


def test_runner_config_rejects_unsupported_market(tmp_path):
    path = tmp_path / 'cfg.json'
    path.write_text(json.dumps({'exchange_id':'kraken','market_type':'margin','timeframe':'1h',
        'symbols':['BTC/USDT'],'account_path':'paper.json','report_dir':'reports'}))
    with pytest.raises(ValueError):
        load_config(str(path))


def test_completed_candles_excludes_forming_bar():
    import pandas as pd
    from paper_runner import _completed_candles
    now = pd.Timestamp('2026-12-16T05:25:00Z').floor('h')
    frame = pd.DataFrame({'Close':[1,2,3]}, index=[now-pd.Timedelta(hours=2), now-pd.Timedelta(hours=1), now])
    result = _completed_candles(frame, '1h', now=now)
    assert len(result) == 2
    assert result.index[-1] == now-pd.Timedelta(hours=1)


def test_runner_config_sets_bounded_failure_backoff(tmp_path):
    path = tmp_path / 'cfg.json'
    cfg = {'exchange_id':'kraken','market_type':'spot','timeframe':'1h',
           'symbols':['BTC/USDT'],'account_path':'paper.json','report_dir':'reports',
           'poll_seconds':300}
    path.write_text(json.dumps(cfg))
    assert load_config(str(path))['failure_backoff_max_seconds'] == 2400
    cfg['failure_backoff_max_seconds'] = 120
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='failure_backoff'):
        load_config(str(path))


def test_runner_config_rejects_excessive_backoff(tmp_path):
    path = tmp_path / 'cfg.json'
    cfg = {'exchange_id':'kraken','market_type':'spot','timeframe':'1h',
           'symbols':['BTC/USDT'],'account_path':'paper.json','report_dir':'reports',
           'poll_seconds':300, 'failure_backoff_max_seconds':90000}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='failure_backoff'):
        load_config(str(path))


def test_failed_cycle_state_can_be_rolled_back():
    from paper_runner import _restore_account_state
    account = PaperAccount(starting_cash=1000)
    before = PaperAccount(starting_cash=account.starting_cash, cash=account.cash)
    account.open_position('BTC/USDT', 'LONG', 100, 1, 90, 120, fee_rate=0)
    _restore_account_state(account, before)
    assert account.positions == []
    assert account.cash == 1000


def test_runner_rejects_stale_market_data(monkeypatch):
    import pandas as pd
    from paper_runner import run_once
    from core.risk import PortfolioLimits
    now = pd.Timestamp.now(tz='UTC').floor('h')
    idx = pd.date_range(end=now - pd.Timedelta(hours=5), periods=100, freq='h')
    frame = pd.DataFrame({
        'Open': 100.0, 'High': 102.0, 'Low': 99.0, 'Close': 101.0,
        'Volume': 10.0,
    }, index=idx)
    monkeypatch.setattr('paper_runner.fetch_crypto', lambda *a, **k: frame)
    monkeypatch.setattr('paper_runner._completed_candles', lambda f, tf: f)
    account = PaperAccount(starting_cash=1000)
    cfg = {'symbols':['BTC/USDT'], 'timeframe':'1h', 'exchange_id':'kraken',
           'market_type':'spot', 'candle_limit':500}
    with pytest.raises(RuntimeError, match='No healthy market data'):
        run_once(cfg, account, PortfolioLimits())
    assert account.positions == []
    assert not getattr(account, 'last_processed_bar', {})


def test_runner_health_report_is_atomic_json_snapshot(tmp_path):
    import json
    from paper_runner import write_health_report
    cfg = {'report_dir': str(tmp_path)}
    report = {'BTC/USDT': {'valid': True, 'errors': [], 'warnings': [], 'age_seconds': 60}}
    path = write_health_report(report, {}, cfg)
    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['overall_status'] == 'HEALTHY'
    assert payload['symbols']['BTC/USDT']['valid'] is True
    assert payload['execution_mode'] == 'paper_only_no_exchange_orders'


def test_runner_health_report_marks_partial_failures_degraded(tmp_path):
    import json
    from paper_runner import write_health_report
    path = write_health_report({'BTC/USDT': {'valid': True}}, {'ETH/USDT': 'provider timeout'},
                               {'report_dir': str(tmp_path)})
    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['overall_status'] == 'DEGRADED'
    assert payload['fetch_or_validation_errors']['ETH/USDT'] == 'provider timeout'
