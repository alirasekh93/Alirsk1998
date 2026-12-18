import pytest
from core.stress import stress_test_portfolio, DEFAULT_SCENARIOS


def sample_positions():
    return [
        {"symbol": "BTC/USDT", "side": "LONG", "entry": 50000, "qty": 0.1},
        {"symbol": "ETH/USDT", "side": "SHORT", "entry": 2500, "qty": 2},
    ]


def test_stress_scenarios_calculate_market_and_costs():
    r = stress_test_portfolio(10000, sample_positions(), [
        {"name": "crash", "market_shock_pct": -10, "spread_bps": 10,
         "slippage_bps": 20, "funding_bps_per_8h": 5}
    ], holding_hours=8, taker_fee_bps=5)
    s = r["scenarios"][0]
    # Long loses 500; short gains 500; only explicitly modelled costs remain.
    assert s["gross_market_pnl"] == pytest.approx(0)
    assert s["execution_cost"] == pytest.approx(40.0)
    assert s["funding_cost"] == pytest.approx(5.0)
    assert s["estimated_net_pnl"] == pytest.approx(-45.0)
    assert r["execution"] == "not_executed"


def test_short_position_receives_opposite_shock_and_outage_is_adverse():
    r = stress_test_portfolio(10000, [{"symbol":"X", "side":"SHORT", "entry":100, "qty":10}], [
        {"name":"outage", "market_shock_pct":-5, "outage_adverse_pct":-4}
    ], taker_fee_bps=0)
    assert r["scenarios"][0]["gross_market_pnl"] == pytest.approx(90)


def test_default_scenarios_include_required_stress_types():
    r = stress_test_portfolio(10000, sample_positions())
    assert r["scenario_count"] == len(DEFAULT_SCENARIOS)
    assert r["worst_scenario"] == "liquidity_and_outage"


@pytest.mark.parametrize("equity,positions", [
    (0, []), (1000, [{"symbol":"X", "side":"BUY", "entry":1, "qty":1}]),
    (1000, [{"symbol":"X", "side":"LONG", "entry":0, "qty":1}]),
])
def test_invalid_inputs_rejected(equity, positions):
    with pytest.raises(ValueError):
        stress_test_portfolio(equity, positions)


def test_negative_cost_or_empty_scenarios_rejected():
    with pytest.raises(ValueError):
        stress_test_portfolio(1000, [], [{"spread_bps":-1}])
    with pytest.raises(ValueError):
        stress_test_portfolio(1000, [], [])
