"""Regime-aware multi-symbol candidate screening and paper allocation.

All outputs are research plans. This module never submits exchange orders.
"""
from __future__ import annotations

import math
import pandas as pd

from .engine import latest_signal
from .validation import adaptive_strategy_decision
from .risk import PortfolioLimits, allocate_portfolio_candidates


def build_regime_aware_portfolio(frames: dict[str, pd.DataFrame], equity: float,
                                 risk_per_trade_pct: float = 0.5,
                                 max_leverage: float = 1.0,
                                 limits: PortfolioLimits | None = None,
                                 rr: float = 2.0,
                                 atr_mult: float = 1.5,
                                 close_prices: pd.DataFrame | None = None,
                                 confirmation_bars: int = 3) -> dict:
    """Screen current signals through confirmed regimes, then allocate shared risk.

    Trend-following signals are admitted only in confirmed matching regimes:
    LONG in BULL and SHORT in BEAR. SIDEWAYS, HIGH_VOLATILITY, transitions,
    insufficient history and conflicting directions are rejected. Mean-reversion
    signals are deliberately not fabricated; they require a separately validated
    entry model before they can be routed here.
    """
    if not isinstance(frames, dict) or not frames:
        raise ValueError("frames must be a non-empty symbol-to-OHLCV mapping")
    decisions, candidates = [], []
    seen = set()
    for raw_symbol, frame in frames.items():
        symbol = str(raw_symbol).strip()
        if not symbol or symbol in seen:
            raise ValueError("Symbols must be non-empty and unique")
        seen.add(symbol)
        try:
            signal = latest_signal(frame, rr=rr, atr_mult=atr_mult)
            decision = adaptive_strategy_decision(
                frame, signal, confirmation_bars=confirmation_bars)
            side = signal["signal"]
            allowed = (decision["signal_status"] == "ALLOW_RESEARCH" and
                       ((decision["raw_regime"] == "BULL" and side == "LONG") or
                        (decision["raw_regime"] == "BEAR" and side == "SHORT")))
            # Transparent ranking heuristic; not a probability estimate.
            strength = abs(float(signal["ema20"]) - float(signal["ema50"])) / float(signal["entry"]) * 100.0
            if allowed:
                candidates.append({
                    "symbol": symbol, "side": side,
                    "entry": float(signal["entry"]), "stop": float(signal["stop"]),
                    "target": float(signal["target"]), "score": strength,
                    "regime": decision["raw_regime"],
                    "signal_timestamp": signal["timestamp"],
                })
            decisions.append({
                "symbol": symbol, "signal": side,
                "regime": decision["raw_regime"],
                "regime_confirmed": bool(decision["confirmed"]),
                "status": "CANDIDATE" if allowed else decision["signal_status"],
                "entry": signal["entry"], "stop": signal["stop"],
                "target": signal["target"], "rank_score": strength,
                "reason": decision["reason"],
            })
        except Exception as exc:
            decisions.append({"symbol": symbol, "signal": "ERROR", "regime": "UNKNOWN",
                              "regime_confirmed": False, "status": "DATA_OR_ANALYSIS_ERROR",
                              "entry": None, "stop": None, "target": None,
                              "rank_score": 0.0, "reason": str(exc)[:240]})

    allocation = allocate_portfolio_candidates(
        equity=equity, candidates=candidates, limits=limits,
        risk_per_trade_pct=risk_per_trade_pct, max_leverage=max_leverage,
        close_prices=close_prices)
    target_by_symbol = {x["symbol"]: x["target"] for x in candidates}
    allocation_by_symbol = {x["symbol"]: {**x, "target": target_by_symbol[x["symbol"]]}
                            for x in allocation["allocations"]}
    rejected_by_symbol = {x["symbol"]: x["reason"] for x in allocation["rejected"]}
    for row in decisions:
        if row["status"] == "CANDIDATE":
            if row["symbol"] in allocation_by_symbol:
                row["status"] = "ALLOCATED"
                row["quantity"] = allocation_by_symbol[row["symbol"]]["qty"]
                row["risk_cash"] = allocation_by_symbol[row["symbol"]]["risk_cash"]
            else:
                row["status"] = "REJECTED_BY_PORTFOLIO_LIMITS"
                row["reason"] = rejected_by_symbol.get(row["symbol"], "Portfolio constraints")
    return {
        "decisions": pd.DataFrame(decisions),
        "allocations": list(allocation_by_symbol.values()),
        "rejected": allocation["rejected"],
        "portfolio": allocation["portfolio"],
        "equity": float(equity),
        "close_prices": close_prices,
        "assumptions": {
            **allocation["assumptions"],
            "regime_gate": "BULL_LONG / BEAR_SHORT only; all other states blocked",
            "ranking": "absolute EMA20-EMA50 gap as percent of price; not a win probability",
            "mean_reversion": "not routed until a separately validated entry model exists",
            "execution": "not_executed",
        },
    }


def open_allocations_in_paper(account, allocations: list[dict], limits: PortfolioLimits,
                              equity: float,
                              realized_daily_pnl: float = 0.0,
                              close_prices: pd.DataFrame | None = None,
                              fee_rate: float = 0.0006) -> list[dict]:
    """Open approved allocations in the local PaperAccount, atomically per item."""
    opened = []
    # Never let a user-entered scan equity inflate the actual local paper account.
    effective_equity = min(float(equity), float(account.starting_cash))
    if not math.isfinite(effective_equity) or effective_equity <= 0:
        raise ValueError("Paper account equity must be finite and positive")
    for item in allocations:
        if any(p["symbol"] == item["symbol"] for p in account.positions):
            continue
        proposed = {k: item[k] for k in ("symbol", "side", "entry", "qty", "stop")}
        # Recheck against the existing account, including current open exposure.
        from .risk import assess_portfolio
        gate = assess_portfolio(effective_equity, account.positions, proposed=proposed,
                                realized_daily_pnl=realized_daily_pnl,
                                limits=limits, close_prices=close_prices)
        if not gate["approved"]:
            continue
        try:
            position = account.open_position(
                item["symbol"], item["side"], item["entry"], item["qty"],
                item["stop"], item["target"], fee_rate=fee_rate)
            opened.append(position)
        except ValueError:
            # Preserve earlier valid paper entries; do not partially corrupt this item.
            continue
    return opened
