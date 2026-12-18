import pytest
from core.paper import PaperAccount
from core.trade_management import manage_open_positions


def test_partial_close_allocates_entry_fee_and_keeps_remainder():
    account = PaperAccount()
    p = account.open_position("BTC/USDT", "LONG", 100, 2, 90, 130, fee_rate=0.001)
    record = account.close_partial_position(p["id"], 1, 110, fee_rate=0.001)
    assert record["qty"] == 1
    assert p["qty"] == 1
    assert p["entry_fee"] == pytest.approx(0.1)
    assert record["net_pnl"] == pytest.approx(9.79)
    assert account.cash == pytest.approx(10009.69)


def test_management_tightens_long_stop_and_takes_partial_once():
    account = PaperAccount()
    p = account.open_position("ETH/USDT", "LONG", 100, 2, 90, 140, fee_rate=0.001)
    result = manage_open_positions(account, {"ETH/USDT": 116},
        {"ETH/USDT": 2}, fee_rate=0.001, break_even_r=1,
        partial_take_r=1.5, partial_fraction=0.5, trailing_atr=2)
    assert len(result["partial_closes"]) == 1
    assert p["qty"] == pytest.approx(1)
    assert p["partial_taken"] is True
    assert p["stop"] > 100
    result2 = manage_open_positions(account, {"ETH/USDT": 117},
        {"ETH/USDT": 2}, fee_rate=0.001)
    assert result2["partial_closes"] == []


def test_management_never_widens_long_stop_or_short_stop():
    account = PaperAccount()
    long = account.open_position("L", "LONG", 100, 1, 95, 120)
    short = account.open_position("S", "SHORT", 100, 1, 105, 80)
    long["stop"] = 99
    short["stop"] = 101
    manage_open_positions(account, {"L": 102, "S": 98}, {"L": 1, "S": 1})
    assert long["stop"] >= 99
    assert short["stop"] <= 101


def test_partial_exit_counts_toward_daily_realized_pnl_and_report():
    from core.paper_reporting import daily_paper_report
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).isoformat()
    account = PaperAccount()
    p = account.open_position("X", "LONG", 100, 2, 90, 130, timestamp=stamp)
    account.close_partial_position(p["id"], 1, 110, timestamp=stamp)
    assert account.realized_pnl() == pytest.approx(9.874)
    report = daily_paper_report(account)
    assert report["partial_closes"] == 1
    assert report["realized_net_pnl"] == pytest.approx(9.874)
