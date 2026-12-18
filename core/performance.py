"""Consolidated, descriptive backtest diagnostics (not a forecast)."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .validation import regime_performance


def performance_diagnostics(frame: pd.DataFrame, trades: pd.DataFrame,
                            equity: pd.DataFrame, initial_capital: float,
                            final_equity: float | None = None) -> dict:
    """Return trade, equity-curve, buy-and-hold and regime diagnostics.

    Sharpe/Sortino are per-bar (not annualized), because a reliable bars/year
    convention depends on the instrument, venue calendar and timeframe.
    Buy-and-hold is a gross long-only price benchmark excluding costs.
    """
    initial = float(initial_capital)
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError("Initial capital must be finite and positive")
    if frame is None or len(frame) < 2 or "Close" not in frame:
        raise ValueError("At least two candles with Close are required")
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(close) < 2 or (close <= 0).any() or not np.isfinite(close.to_numpy()).all():
        raise ValueError("Close prices must contain at least two finite positive values")

    t = trades.copy() if trades is not None else pd.DataFrame()
    pnl = (pd.to_numeric(t["net_pnl"], errors="coerce").dropna()
           if not t.empty and "net_pnl" in t else pd.Series(dtype=float))
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    profit_factor = gross_profit / gross_loss if gross_loss else (math.inf if gross_profit else 0.0)

    eq = equity.copy() if equity is not None else pd.DataFrame()
    if not eq.empty and "equity" in eq:
        curve = pd.to_numeric(eq["equity"], errors="coerce").dropna()
        curve = pd.concat([pd.Series([initial]), curve.reset_index(drop=True)], ignore_index=True)
    else:
        curve = pd.Series([initial])
    if not np.isfinite(curve.to_numpy(dtype=float)).all() or (curve <= 0).any():
        raise ValueError("Equity curve must contain finite positive values")
    peaks = curve.cummax()
    dd_cash = curve - peaks
    dd_pct = (curve / peaks - 1.0) * 100.0
    trough_pos = int(dd_pct.idxmin()) if len(dd_pct) else 0
    max_dd_pct = float(dd_pct.min()) if len(dd_pct) else 0.0
    max_dd_cash = float(dd_cash.min()) if len(dd_cash) else 0.0
    # Longest underwater run, measured in observed bars including initial point.
    underwater = (dd_pct < -1e-12).to_numpy()
    longest_underwater = run = 0
    for flag in underwater:
        run = run + 1 if flag else 0
        longest_underwater = max(longest_underwater, run)
    # Recovery duration after the deepest trough; None means no recovery in sample.
    recovery_bars = None
    if trough_pos < len(curve) - 1:
        later = curve.iloc[trough_pos + 1:]
        recovered = np.flatnonzero(later.to_numpy() >= float(peaks.iloc[trough_pos]))
        if len(recovered):
            recovery_bars = int(recovered[0] + 1)
    if trough_pos == 0 or max_dd_cash == 0:
        recovery_bars = 0
    returns = curve.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    downside_dev = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    sharpe = float(returns.mean() / volatility) if volatility > 0 else 0.0
    sortino = float(returns.mean() / downside_dev) if downside_dev > 0 else 0.0

    end_equity = float(final_equity) if final_equity is not None else float(curve.iloc[-1])
    if not math.isfinite(end_equity) or end_equity <= 0:
        raise ValueError("Final equity must be finite and positive")
    # Include final forced settlement (fees/slippage) in drawdown diagnostics
    # when the engine's last marked candle differs from the settled balance.
    if final_equity is not None and not math.isclose(float(curve.iloc[-1]), end_equity, rel_tol=1e-12, abs_tol=1e-12):
        curve = pd.concat([curve, pd.Series([end_equity])], ignore_index=True)
        peaks = curve.cummax()
        dd_cash = curve - peaks
        dd_pct = (curve / peaks - 1.0) * 100.0
        trough_pos = int(dd_pct.idxmin())
        max_dd_pct = float(dd_pct.min())
        max_dd_cash = float(dd_cash.min())
        underwater = (dd_pct < -1e-12).to_numpy()
        longest_underwater = run = 0
        for flag in underwater:
            run = run + 1 if flag else 0
            longest_underwater = max(longest_underwater, run)
        recovery_bars = None
        if trough_pos < len(curve) - 1:
            later = curve.iloc[trough_pos + 1:]
            recovered = np.flatnonzero(later.to_numpy() >= float(peaks.iloc[trough_pos]))
            if len(recovered):
                recovery_bars = int(recovered[0] + 1)
        if trough_pos == 0 or max_dd_cash == 0:
            recovery_bars = 0
    net_profit = end_equity - initial
    recovery_factor = net_profit / abs(max_dd_cash) if max_dd_cash < 0 else (math.inf if net_profit > 0 else 0.0)
    bh_return = (float(close.iloc[-1]) / float(close.iloc[0]) - 1.0) * 100.0
    bh_end = initial * (1.0 + bh_return / 100.0)

    try:
        regimes = regime_performance(frame, t)
    except (ValueError, KeyError, TypeError):
        regimes = pd.DataFrame(columns=["Regime", "Candle share %", "Trades", "Win rate %", "Net PnL", "Average trade PnL", "Profit factor"])

    summary = {
        "Initial capital": initial,
        "Final equity (backtest metric)": end_equity,
        "Net profit": net_profit,
        "Profit factor": profit_factor,
        "Expectancy per trade": float(pnl.mean()) if len(pnl) else 0.0,
        "Average win": float(wins.mean()) if len(wins) else 0.0,
        "Average loss": float(losses.mean()) if len(losses) else 0.0,
        "Payoff ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else 0.0,
        "Sharpe per bar (not annualized)": sharpe,
        "Sortino per bar (not annualized)": sortino,
        "Maximum drawdown %": max_dd_pct,
        "Maximum drawdown cash": max_dd_cash,
        "Longest underwater period (bars)": int(longest_underwater),
        "Recovery after deepest trough (bars; null = not recovered)": recovery_bars,
        "Recovery factor": recovery_factor,
        "Buy & hold return % (gross, long-only)": bh_return,
        "Buy & hold ending equity (gross)": bh_end,
        "Strategy excess return vs buy & hold (pp)": (end_equity / initial - 1.0) * 100.0 - bh_return,
        "Closed trades": int(len(pnl)),
        "Win rate %": float((pnl > 0).mean() * 100.0) if len(pnl) else 0.0,
        "Metric notes": "Sharpe/Sortino are per-bar, not annualized. Buy & hold excludes fees, funding, dividends and execution costs. Regime attribution uses prior completed candle.",
    }
    return {"summary": summary, "regime_performance": regimes}
