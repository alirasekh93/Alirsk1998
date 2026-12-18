"""Portfolio-level risk controls for research and paper trading.

This module never submits orders. It evaluates whether a proposed paper position
fits configured limits using stop-distance risk and gross notional exposure.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
from typing import Iterable
import pandas as pd


@dataclass(frozen=True)
class PortfolioLimits:
    max_positions: int = 5
    max_total_risk_pct: float = 3.0
    max_gross_exposure_pct: float = 200.0
    max_symbol_exposure_pct: float = 100.0
    max_daily_loss_pct: float = 3.0
    max_directional_correlation: float = 0.85

    def __post_init__(self):
        if self.max_positions < 1:
            raise ValueError("max_positions must be at least 1")
        for name in ("max_total_risk_pct", "max_gross_exposure_pct",
                     "max_symbol_exposure_pct", "max_daily_loss_pct"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (not math.isfinite(float(self.max_directional_correlation)) or
                not 0 < float(self.max_directional_correlation) <= 1):
            raise ValueError("max_directional_correlation must be in (0, 1]")


def _finite_positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def assess_portfolio(equity: float, positions: Iterable[dict],
                     proposed: dict | None = None,
                     realized_daily_pnl: float = 0.0,
                     limits: PortfolioLimits | None = None,
                     close_prices: pd.DataFrame | None = None) -> dict:
    """Return exposure metrics and explicit approval/rejection reasons.

    Position dictionaries require symbol, side, entry, qty and stop. Notional is
    measured at entry; risk is absolute entry-to-stop loss before fees/slippage.
    If close_prices is supplied (columns are symbols), highly correlated
    same-direction exposure is blocked using trailing close-to-close returns.
    """
    equity = _finite_positive(equity, "equity")
    if not math.isfinite(float(realized_daily_pnl)):
        raise ValueError("realized_daily_pnl must be finite")
    limits = limits or PortfolioLimits()
    current = list(positions)
    candidates = current + ([proposed] if proposed is not None else [])
    total_risk = gross = 0.0
    by_symbol: dict[str, float] = {}
    for p in candidates:
        symbol = str(p.get("symbol", "")).strip()
        side = p.get("side")
        if not symbol or side not in ("LONG", "SHORT"):
            raise ValueError("Each position needs a symbol and LONG/SHORT side")
        entry = _finite_positive(p.get("entry"), "entry")
        qty = _finite_positive(p.get("qty"), "qty")
        stop = _finite_positive(p.get("stop"), "stop")
        if (side == "LONG" and stop >= entry) or (side == "SHORT" and stop <= entry):
            raise ValueError(f"Stop is on the wrong side for {symbol}")
        total_risk += abs(entry - stop) * qty
        notional = entry * qty
        gross += notional
        by_symbol[symbol] = by_symbol.get(symbol, 0.0) + notional

    daily_loss_pct = max(0.0, -float(realized_daily_pnl) / equity * 100.0)
    metrics = {
        "open_positions_including_proposed": len(candidates),
        "total_open_risk": total_risk,
        "total_open_risk_pct": total_risk / equity * 100.0,
        "gross_exposure": gross,
        "gross_exposure_pct": gross / equity * 100.0,
        "symbol_exposure": by_symbol,
        "daily_realized_loss_pct": daily_loss_pct,
        "limits": asdict(limits),
    }
    reasons = []
    correlation_alerts = []
    if close_prices is not None and len(candidates) > 1:
        if not isinstance(close_prices, pd.DataFrame):
            raise ValueError("close_prices must be a pandas DataFrame")
        returns = close_prices.apply(pd.to_numeric, errors="coerce").pct_change(fill_method=None).replace([float("inf"), -float("inf")], float("nan"))
        sides = {str(p["symbol"]): (1 if p["side"] == "LONG" else -1) for p in candidates}
        symbols = list(dict.fromkeys(str(p["symbol"]) for p in candidates))
        for i, left in enumerate(symbols):
            for right in symbols[i + 1:]:
                if left not in returns or right not in returns:
                    continue
                pair = returns[[left, right]].dropna()
                if len(pair) < 30:
                    continue
                corr = float(pair[left].corr(pair[right]))
                directional_corr = corr * sides[left] * sides[right]
                if math.isfinite(directional_corr) and directional_corr >= limits.max_directional_correlation:
                    correlation_alerts.append({"symbols": [left, right],
                                               "correlation": corr,
                                               "directional_correlation": directional_corr})
                    reasons.append(f"هم‌بستگی جهت‌دار {left} و {right} بیش از سقف مجاز است")
    if len(candidates) > limits.max_positions:
        reasons.append("حداکثر تعداد پوزیشن‌ها رد می‌شود")
    if metrics["total_open_risk_pct"] > limits.max_total_risk_pct + 1e-12:
        reasons.append("ریسک تجمیعی پوزیشن‌ها از سقف مجاز بیشتر می‌شود")
    if metrics["gross_exposure_pct"] > limits.max_gross_exposure_pct + 1e-12:
        reasons.append("اکسپوژر ناخالص پرتفوی از سقف مجاز بیشتر می‌شود")
    for symbol, notional in by_symbol.items():
        if notional / equity * 100.0 > limits.max_symbol_exposure_pct + 1e-12:
            reasons.append(f"اکسپوژر نماد {symbol} از سقف مجاز بیشتر می‌شود")
    if daily_loss_pct >= limits.max_daily_loss_pct:
        reasons.append("سقف زیان روزانه پر شده است؛ ورود جدید متوقف شود")
    metrics["correlation_alerts"] = correlation_alerts
    metrics["approved"] = not reasons
    metrics["reasons"] = reasons
    return metrics


def allocate_portfolio_candidates(equity: float, candidates: Iterable[dict],
                                  limits: PortfolioLimits | None = None,
                                  risk_per_trade_pct: float = 1.0,
                                  max_leverage: float = 1.0,
                                  close_prices: pd.DataFrame | None = None) -> dict:
    """Allocate shared portfolio capital across ranked candidate positions.

    Candidates need symbol, side, entry and stop; optional score sorts descending.
    Quantity is constrained by per-trade risk, remaining aggregate stop risk,
    gross exposure and per-symbol exposure. This is an allocation planner only:
    it does not model fills, margin tiers, funding, or execute orders.
    """
    equity = _finite_positive(equity, "equity")
    risk_per_trade_pct = float(risk_per_trade_pct)
    max_leverage = float(max_leverage)
    if not math.isfinite(risk_per_trade_pct) or not 0 < risk_per_trade_pct <= 5:
        raise ValueError("risk_per_trade_pct must be in (0, 5]")
    if not math.isfinite(max_leverage) or not 0 < max_leverage <= 20:
        raise ValueError("max_leverage must be in (0, 20]")
    limits = limits or PortfolioLimits()
    ranked = list(candidates)
    ranked.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    accepted: list[dict] = []
    rejected: list[dict] = []
    for candidate in ranked:
        try:
            symbol = str(candidate.get("symbol", "")).strip()
            side = candidate.get("side")
            entry = _finite_positive(candidate.get("entry"), "entry")
            stop = _finite_positive(candidate.get("stop"), "stop")
            if not symbol or side not in ("LONG", "SHORT"):
                raise ValueError("Candidate needs symbol and LONG/SHORT side")
            if (side == "LONG" and stop >= entry) or (side == "SHORT" and stop <= entry):
                raise ValueError("Stop is on the wrong side of entry")
            distance = abs(entry - stop)
            current = assess_portfolio(equity, accepted, limits=limits,
                                       close_prices=close_prices)
            risk_room = max(0.0, equity * limits.max_total_risk_pct / 100 - current["total_open_risk"])
            gross_room = max(0.0, equity * limits.max_gross_exposure_pct / 100 - current["gross_exposure"])
            symbol_used = current["symbol_exposure"].get(symbol, 0.0)
            symbol_room = max(0.0, equity * limits.max_symbol_exposure_pct / 100 - symbol_used)
            trade_risk_cash = equity * risk_per_trade_pct / 100
            qty = min(trade_risk_cash / distance, risk_room / distance,
                      gross_room * max_leverage / entry,
                      symbol_room * max_leverage / entry)
            if qty <= 0:
                rejected.append({"symbol": symbol, "reason": "ظرفیت ریسک یا سرمایه پرتفوی باقی نمانده است"})
                continue
            position = {"symbol": symbol, "side": side, "entry": entry,
                        "qty": qty, "stop": stop,
                        "score": float(candidate.get("score", 0.0)),
                        "risk_cash": qty * distance,
                        "notional": qty * entry}
            check = assess_portfolio(equity, accepted, position,
                                     limits=limits, close_prices=close_prices)
            if check["approved"]:
                accepted.append(position)
            else:
                rejected.append({"symbol": symbol, "reason": "; ".join(check["reasons"])})
        except (TypeError, ValueError, OverflowError) as exc:
            rejected.append({"symbol": str(candidate.get("symbol", "?")),
                             "reason": str(exc)})
    summary = assess_portfolio(equity, accepted, limits=limits,
                               close_prices=close_prices)
    return {"allocations": accepted, "rejected": rejected,
            "portfolio": summary,
            "assumptions": {"risk_per_trade_pct": risk_per_trade_pct,
                            "max_leverage": max_leverage,
                            "allocation_order": "score_descending",
                            "execution": "not_executed"}}
