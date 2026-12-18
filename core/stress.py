"""Deterministic portfolio stress scenarios for research and paper accounts.

This is a scenario calculator, not a liquidation engine or execution simulator.
All shocks and costs are explicit assumptions supplied by the caller.
"""
from __future__ import annotations
import math
from typing import Iterable

DEFAULT_SCENARIOS = [
    {"name": "market_selloff", "market_shock_pct": -15.0, "spread_bps": 20.0, "slippage_bps": 30.0, "funding_bps_per_8h": 5.0, "outage_adverse_pct": 0.0},
    {"name": "correlated_crash", "market_shock_pct": -30.0, "spread_bps": 50.0, "slippage_bps": 100.0, "funding_bps_per_8h": 15.0, "outage_adverse_pct": 0.0},
    {"name": "liquidity_and_outage", "market_shock_pct": -8.0, "spread_bps": 150.0, "slippage_bps": 250.0, "funding_bps_per_8h": 10.0, "outage_adverse_pct": -5.0},
    {"name": "funding_spike", "market_shock_pct": 2.0, "spread_bps": 25.0, "slippage_bps": 40.0, "funding_bps_per_8h": 100.0, "outage_adverse_pct": 0.0},
]


def stress_test_portfolio(equity: float, positions: Iterable[dict],
                          scenarios: list[dict] | None = None,
                          holding_hours: float = 24.0,
                          taker_fee_bps: float = 6.0) -> dict:
    """Estimate scenario PnL for positions with symbol/side/entry/qty.

    Funding is charged on notional for each 8h interval and conservatively
    treated as a cost for either direction. Market and outage shocks are
    adverse to longs; shorts receive the opposite price move. Spread/slippage
    are charged on round-trip notional. No margin/liquidation claim is made.
    """
    def finite(value, label, minimum=None):
        x = float(value)
        if not math.isfinite(x) or (minimum is not None and x < minimum):
            raise ValueError(f"{label} must be finite and >= {minimum}")
        return x
    equity = finite(equity, "equity", 0.0000001)
    holding_hours = finite(holding_hours, "holding_hours", 0.0)
    taker_fee_bps = finite(taker_fee_bps, "taker_fee_bps", 0.0)
    pos = list(positions)
    gross = 0.0
    normalized = []
    for p in pos:
        symbol = str(p.get("symbol", "")).strip()
        side = p.get("side")
        if not symbol or side not in ("LONG", "SHORT"):
            raise ValueError("Each position needs symbol and LONG/SHORT side")
        entry = finite(p.get("entry"), "entry", 0.0000001)
        qty = finite(p.get("qty"), "qty", 0.0000001)
        notional = entry * qty
        gross += notional
        normalized.append({"symbol": symbol, "side": side, "entry": entry,
                           "qty": qty, "notional": notional})
    chosen = DEFAULT_SCENARIOS if scenarios is None else scenarios
    if not isinstance(chosen, list) or not chosen:
        raise ValueError("scenarios must be a non-empty list")
    results = []
    for s in chosen:
        name = str(s.get("name", "scenario")).strip() or "scenario"
        market = finite(s.get("market_shock_pct", 0), "market_shock_pct")
        outage = finite(s.get("outage_adverse_pct", 0), "outage_adverse_pct")
        spread = finite(s.get("spread_bps", 0), "spread_bps", 0)
        slip = finite(s.get("slippage_bps", 0), "slippage_bps", 0)
        funding = finite(s.get("funding_bps_per_8h", 0), "funding_bps_per_8h", 0)
        gross_market_pnl = 0.0
        for p in normalized:
            signed_shock = market + outage
            direction = 1.0 if p["side"] == "LONG" else -1.0
            gross_market_pnl += p["notional"] * direction * signed_shock / 100.0
        execution_cost = gross * (2.0 * taker_fee_bps + spread + slip) / 10000.0
        funding_cost = gross * funding / 10000.0 * (holding_hours / 8.0)
        net = gross_market_pnl - execution_cost - funding_cost
        results.append({"name": name, "gross_market_pnl": gross_market_pnl,
                        "execution_cost": execution_cost, "funding_cost": funding_cost,
                        "estimated_net_pnl": net,
                        "estimated_equity": equity + net,
                        "estimated_return_pct": net / equity * 100.0,
                        "estimated_drawdown_from_start_pct": min(0.0, net / equity * 100.0),
                        "breaches_equity_floor": equity + net <= 0})
    worst = min(results, key=lambda x: x["estimated_net_pnl"])
    return {"initial_equity": equity, "gross_notional": gross,
            "gross_exposure_pct": gross / equity * 100.0,
            "holding_hours": holding_hours, "taker_fee_bps": taker_fee_bps,
            "scenario_count": len(results), "worst_scenario": worst["name"],
            "worst_estimated_net_pnl": worst["estimated_net_pnl"],
            "worst_estimated_return_pct": worst["estimated_return_pct"],
            "scenarios": results,
            "limitations": ["سناریوها فرضی‌اند و پیش‌بینی بازار نیستند.",
                            "Funding با فرض هزینه بودن برای هر دو جهت محاسبه شده است.",
                            "مارجین، tierهای نگهداری، liquidation و نقدشوندگی واقعی مدل نشده‌اند.",
                            "شوک بازار به‌صورت هم‌زمان روی همه نمادها اعمال می‌شود؛ هم‌بستگی تجربی تخمین زده نمی‌شود."],
            "execution": "not_executed"}
