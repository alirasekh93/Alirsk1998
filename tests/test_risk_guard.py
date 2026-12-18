from core.paper import PaperAccount
from core.risk_guard import evaluate_risk_guard
from core.paper_store import save_paper_account, load_paper_account


def _closed_losses(count):
    a = PaperAccount(starting_cash=1000)
    for i in range(count):
        p = a.open_position(f'S{i}', 'LONG', 100, 1, 90, 120, fee_rate=0,
                            timestamp=f'2026-12-{i+1:02d}T00:00:00+00:00')
        a.close_position(p['id'], 95, fee_rate=0,
                         timestamp=f'2026-12-{i+1:02d}T01:00:00+00:00')
    return a


def test_consecutive_losses_block_new_entries():
    a = _closed_losses(3)
    r = evaluate_risk_guard(a, equity=985, realized_daily_pnl=0,
                            max_consecutive_losses=3)
    assert not r['allow_new_entries']
    assert 'consecutive_loss_limit_reached' in r['reasons']


def test_win_resets_consecutive_loss_streak():
    a = _closed_losses(2)
    p = a.open_position('WIN', 'LONG', 100, 1, 90, 120, fee_rate=0)
    a.close_position(p['id'], 110, fee_rate=0)
    r = evaluate_risk_guard(a, equity=1010, realized_daily_pnl=0,
                            max_consecutive_losses=2)
    assert r['allow_new_entries']
    assert r['consecutive_losses'] == 0


def test_drawdown_uses_persisted_peak_equity():
    a = PaperAccount(starting_cash=1000)
    r = evaluate_risk_guard(a, equity=880, realized_daily_pnl=0, max_drawdown_pct=10)
    assert not r['allow_new_entries']
    assert r['drawdown_pct'] == 12


def test_peak_equity_survives_account_restart(tmp_path):
    a = PaperAccount(starting_cash=1000)
    evaluate_risk_guard(a, equity=1200, realized_daily_pnl=0)
    path = tmp_path / 'account.json'
    save_paper_account(a, path)
    restored = load_paper_account(path)
    r = evaluate_risk_guard(restored, equity=1100, realized_daily_pnl=0,
                            max_drawdown_pct=9)
    assert r['peak_equity'] == 1200
    assert r['drawdown_pct'] > 8.3
    assert r['allow_new_entries']


def test_emergency_stop_blocks_entries_but_is_reported(tmp_path):
    stop = tmp_path / 'PAPER_STOP'
    stop.write_text('stop')
    a = PaperAccount(starting_cash=1000)
    r = evaluate_risk_guard(a, equity=1000, realized_daily_pnl=0,
                            emergency_stop_file=str(stop))
    assert not r['allow_new_entries']
    assert r['manual_stop_active']
    assert r['existing_positions_still_managed']


def test_risk_guard_rejects_invalid_parameters():
    a = PaperAccount(starting_cash=1000)
    try:
        evaluate_risk_guard(a, equity=1000, realized_daily_pnl=0,
                            max_drawdown_pct=0)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid drawdown threshold accepted')
