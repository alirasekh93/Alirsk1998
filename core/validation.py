"""Out-of-sample and resampling diagnostics for the deterministic backtester.
Metrics are descriptive; they are not forecasts or guarantees.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .engine import backtest


def trade_risk_metrics(trades: pd.DataFrame, initial_capital: float) -> dict:
    if not math.isfinite(float(initial_capital)) or initial_capital <= 0:
        raise ValueError("Initial capital must be finite and positive")
    if trades is None or trades.empty or "net_pnl" not in trades:
        return {"Sharpe (per-trade)": 0.0, "Sortino (per-trade)": 0.0,
                "Average trade return %": 0.0, "Expectancy": 0.0,
                "Largest win": 0.0, "Largest loss": 0.0}
    pnl = pd.to_numeric(trades["net_pnl"], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(pnl):
        return {"Sharpe (per-trade)": 0.0, "Sortino (per-trade)": 0.0,
                "Average trade return %": 0.0, "Expectancy": 0.0,
                "Largest win": 0.0, "Largest loss": 0.0}
    r = pnl / initial_capital
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    downside = r[r < 0]
    downside_sd = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    return {
        "Sharpe (per-trade)": float(np.mean(r) / sd) if sd > 0 else 0.0,
        "Sortino (per-trade)": float(np.mean(r) / downside_sd) if downside_sd > 0 else 0.0,
        "Average trade return %": float(np.mean(r) * 100),
        "Expectancy": float(np.mean(pnl)),
        "Largest win": float(max(0.0, np.max(pnl))),
        "Largest loss": float(min(0.0, np.min(pnl))),
    }


def walk_forward_validation(frame: pd.DataFrame, warmup_bars: int = 180,
                             test_bars: int = 100, step_bars: int | None = None,
                             initial_capital: float = 10000.0,
                             risk_pct: float = 1.0, rr: float = 2.0,
                             atr_mult: float = 1.5, fee_rate: float = 0.0006,
                             slippage: float = 0.0003, leverage: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Run independent chronological test windows with fixed strategy parameters.

    Each fold uses all prior candles to initialize indicators, but trading and
    equity measurement begin only at the test window. No positions are carried
    between folds; each fold starts with a fresh balance.
    This is rolling out-of-sample stability analysis, not parameter optimization.
    """
    if warmup_bars < 60 or test_bars < 60:
        raise ValueError("Initial history and test windows must each contain at least 60 candles")
    step = test_bars if step_bars is None else int(step_bars)
    if step < 1:
        raise ValueError("Step must be positive")
    if frame is None or len(frame) < warmup_bars + test_bars:
        raise ValueError("Not enough candles for at least one walk-forward fold")
    rows = []
    start = warmup_bars
    fold = 1
    while start + test_bars <= len(frame):
        fold_data = frame.iloc[:start + test_bars]
        metrics, trades, _ = backtest(fold_data, initial_capital, risk_pct, rr,
                                      atr_mult, fee_rate, slippage, leverage,
                                      start_index=start)
        test = frame.iloc[start:start + test_bars]
        risk = trade_risk_metrics(trades, initial_capital)
        rows.append({"Fold": fold, "History cutoff": str(frame.index[start - 1]),
                     "Test start": str(test.index[0]), "Test end": str(test.index[-1]),
                     "Trades": metrics["Trades"], "Return %": metrics["Return %"],
                     "Max drawdown %": metrics["Max drawdown %"],
                     "Profit factor": metrics["Profit factor"],
                     **risk})
        fold += 1
        start += step
    if not rows:
        raise ValueError("No complete out-of-sample fold could be created")
    result = pd.DataFrame(rows)
    summary = {
        "Folds": int(len(result)),
        "Total OOS trades": int(result["Trades"].sum()),
        "Positive folds %": float((result["Return %"] > 0).mean() * 100),
        "Median fold return %": float(result["Return %"].median()),
        "Worst fold return %": float(result["Return %"].min()),
        "Median fold drawdown %": float(result["Max drawdown %"].median()),
    }
    return result, summary


def monte_carlo_trades(trades: pd.DataFrame, initial_capital: float = 10000.0,
                        simulations: int = 2000, seed: int = 7,
                        method: str = "iid", block_size: int = 5) -> dict:
    """Resample completed net trade PnLs using IID or circular moving blocks.

    Block bootstrap retains some local sequencing/clustering. Neither method
    models future market paths, changing regimes, or unrealized positions.
    """
    if not math.isfinite(float(initial_capital)) or initial_capital <= 0:
        raise ValueError("Initial capital must be finite and positive")
    if not 100 <= int(simulations) <= 50000:
        raise ValueError("Simulations must be between 100 and 50000")
    if method not in ("iid", "block"):
        raise ValueError("method must be 'iid' or 'block'")
    if isinstance(block_size, bool) or int(block_size) != block_size or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if trades is None or trades.empty or "net_pnl" not in trades:
        raise ValueError("Monte Carlo requires at least one completed trade")
    pnl = pd.to_numeric(trades["net_pnl"], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(pnl) or not np.isfinite(pnl).all():
        raise ValueError("Trade PnL values must be finite")
    rng = np.random.default_rng(seed)
    terminal, max_dd, ruin = [], [], 0
    n = len(pnl)
    for _ in range(int(simulations)):
        if method == "iid" or int(block_size) == 1:
            sample = rng.choice(pnl, size=n, replace=True)
        else:
            # Circular moving-block bootstrap; truncate the final block to n.
            chunks = []
            remaining = n
            while remaining > 0:
                start = int(rng.integers(0, n))
                take = min(int(block_size), remaining)
                indices = (start + np.arange(take)) % n
                chunks.append(pnl[indices])
                remaining -= take
            sample = np.concatenate(chunks)
        curve = initial_capital + np.cumsum(sample)
        peak = np.maximum.accumulate(np.r_[initial_capital, curve])[1:]
        dd = (curve / peak - 1.0) * 100.0
        terminal.append(float(curve[-1]))
        max_dd.append(float(np.min(dd)) if len(dd) else 0.0)
        ruin += int(np.any(curve <= 0))
    return {
        "Simulations": int(simulations), "Trades per path": int(n),
        "Terminal equity P05": float(np.percentile(terminal, 5)),
        "Terminal equity median": float(np.percentile(terminal, 50)),
        "Terminal equity P95": float(np.percentile(terminal, 95)),
        "Max drawdown P95 (less negative is better)": float(np.percentile(max_dd, 95)),
        "Max drawdown P05 (stress)": float(np.percentile(max_dd, 5)),
        "Ruin probability %": float(ruin / simulations * 100),
        "Method": ("Circular moving-block bootstrap" if method == "block" and int(block_size) > 1 else "IID bootstrap"),
        "Block size": int(block_size) if method == "block" else 1,
        "Limitation": "Resamples completed trade PnLs only; it does not model future market paths, regime changes, overlapping positions, or unrealized PnL.",
    }


def overfit_diagnostics(train_trades: pd.DataFrame, holdout_trades: pd.DataFrame,
                       simulations: int = 2000, seed: int = 17) -> dict:
    """Describe train-to-holdout degradation and trade-level fragility.

    The percentile interval is a bootstrap interval for mean net trade PnL,
    not a predictive interval for future returns. Small samples are flagged.
    """
    if isinstance(simulations, bool) or int(simulations) != simulations or not 200 <= int(simulations) <= 50000:
        raise ValueError("simulations must be an integer between 200 and 50000")

    def values(frame: pd.DataFrame) -> np.ndarray:
        if frame is None or frame.empty or "net_pnl" not in frame.columns:
            return np.array([], dtype=float)
        out = pd.to_numeric(frame["net_pnl"], errors="coerce").dropna().to_numpy(dtype=float)
        if not np.isfinite(out).all():
            raise ValueError("Trade PnL values must be finite")
        return out

    train = values(train_trades)
    test = values(holdout_trades)

    def stats(x: np.ndarray) -> dict:
        wins = x[x > 0]
        losses = x[x < 0]
        gross_loss = float(-losses.sum())
        positive_total = float(wins.sum())
        concentration = float(np.max(wins) / positive_total * 100.0) if len(wins) and positive_total > 0 else 0.0
        return {
            "Trades": int(len(x)),
            "Net PnL": float(x.sum()) if len(x) else 0.0,
            "Expectancy per trade": float(x.mean()) if len(x) else 0.0,
            "Profit factor": positive_total / gross_loss if gross_loss > 0 else (float("inf") if positive_total > 0 else 0.0),
            "Win rate %": float(np.mean(x > 0) * 100.0) if len(x) else 0.0,
            "Largest winner share of gross profit %": concentration,
        }

    train_stats, test_stats = stats(train), stats(test)
    expectancy_change = None
    if train_stats["Expectancy per trade"] != 0:
        expectancy_change = (test_stats["Expectancy per trade"] / abs(train_stats["Expectancy per trade"]) - 1.0) * 100.0

    ci_low = ci_high = None
    if len(test):
        rng = np.random.default_rng(seed)
        means = np.empty(int(simulations), dtype=float)
        for i in range(int(simulations)):
            means[i] = float(rng.choice(test, size=len(test), replace=True).mean())
        ci_low, ci_high = (float(v) for v in np.percentile(means, [2.5, 97.5]))

    warnings = []
    if len(train) < 20 or len(test) < 20:
        warnings.append("Fewer than 20 trades in train or holdout: statistical evidence is weak.")
    if len(test) and ci_low is not None and ci_low <= 0 <= ci_high:
        warnings.append("The 95% bootstrap interval for holdout mean trade PnL includes zero.")
    if test_stats["Largest winner share of gross profit %"] >= 50:
        warnings.append("At least half of holdout gross profit comes from one winning trade.")
    if train_stats["Expectancy per trade"] > 0 and test_stats["Expectancy per trade"] <= 0:
        warnings.append("Positive training expectancy did not persist in holdout.")
    if expectancy_change is not None and expectancy_change <= -50:
        warnings.append("Holdout expectancy degraded by at least 50% versus training.")
    if not warnings:
        warnings.append("No configured fragility warning was triggered; this is not proof of a durable edge.")

    return {
        "Training": train_stats,
        "Holdout": test_stats,
        "Holdout expectancy change vs training %": expectancy_change,
        "Holdout mean trade PnL bootstrap 95% CI": [ci_low, ci_high],
        "Bootstrap simulations": int(simulations) if len(test) else 0,
        "Warnings": warnings,
        "Limitations": "Trade-level bootstrap assumes observed trades are representative and ignores path dependence, overlapping exposures and changing market regimes. The interval is not a forecast and does not correct for multiple testing.",
    }


def optimize_train_then_test(frame: pd.DataFrame, train_fraction: float = 0.70,
                             rr_values=(1.5, 2.0, 2.5),
                             atr_values=(1.0, 1.5, 2.0),
                             initial_capital: float = 10000.0,
                             risk_pct: float = 1.0, fee_rate: float = 0.0006,
                             slippage: float = 0.0003, leverage: float = 1.0,
                             min_train_trades: int = 5) -> tuple[pd.DataFrame, dict]:
    """Select RR/ATR parameters on the chronological training segment only,
    then evaluate the single selected configuration on a later untouched holdout.

    Selection score is net return penalized by absolute maximum drawdown.
    This is a small transparent grid, not a guarantee against data snooping.
    """
    if frame is None or len(frame) < 180:
        raise ValueError("At least 180 candles are required for train/holdout optimization")
    if not 0.5 <= float(train_fraction) <= 0.9:
        raise ValueError("Training fraction must be between 0.5 and 0.9")
    rr_grid = sorted({float(x) for x in rr_values})
    atr_grid = sorted({float(x) for x in atr_values})
    if not rr_grid or not atr_grid or any(not math.isfinite(x) or x <= 0 for x in rr_grid + atr_grid):
        raise ValueError("RR and ATR grids must contain finite positive values")
    if min_train_trades < 1:
        raise ValueError("Minimum training trades must be positive")
    split = int(len(frame) * float(train_fraction))
    train, holdout = frame.iloc[:split], frame.iloc[split:]
    if len(train) < 100 or len(holdout) < 60:
        raise ValueError("Training segment needs 100 candles and holdout needs 60 candles")

    rows = []
    for rr in rr_grid:
        for atr in atr_grid:
            metrics, trades, _ = backtest(train, initial_capital, risk_pct, rr, atr,
                                          fee_rate, slippage, leverage)
            dd = abs(float(metrics["Max drawdown %"]))
            score = float(metrics["Return %"]) - dd
            eligible = int(metrics["Trades"]) >= int(min_train_trades)
            rows.append({"RR": rr, "ATR multiplier": atr,
                         "Train trades": int(metrics["Trades"]),
                         "Train return %": float(metrics["Return %"]),
                         "Train max drawdown %": float(metrics["Max drawdown %"]),
                         "Train profit factor": float(metrics["Profit factor"]),
                         "Selection score": score if eligible else -math.inf,
                         "Eligible": eligible})
    results = pd.DataFrame(rows).sort_values(
        ["Eligible", "Selection score", "Train trades"], ascending=[False, False, False]
    ).reset_index(drop=True)
    eligible_rows = results[results["Eligible"]]
    if eligible_rows.empty:
        raise ValueError("No parameter set reached the minimum number of training trades; widen history or reduce min_train_trades")
    chosen = eligible_rows.iloc[0]
    # Recompute the selected training configuration for apples-to-apples diagnostics.
    _, selected_train_trades, _ = backtest(
        train, initial_capital, risk_pct, float(chosen["RR"]),
        float(chosen["ATR multiplier"]), fee_rate, slippage, leverage
    )
    # Holdout is evaluated once, only after parameter selection is complete.
    hold_metrics, hold_trades, _ = backtest(
        frame, initial_capital, risk_pct, float(chosen["RR"]),
        float(chosen["ATR multiplier"]), fee_rate, slippage, leverage,
        start_index=split
    )
    summary = {
        "Split index": split,
        "Train start": str(train.index[0]), "Train end": str(train.index[-1]),
        "Holdout start": str(holdout.index[0]), "Holdout end": str(holdout.index[-1]),
        "Selected RR": float(chosen["RR"]),
        "Selected ATR multiplier": float(chosen["ATR multiplier"]),
        "Holdout return %": float(hold_metrics["Return %"]),
        "Holdout max drawdown %": float(hold_metrics["Max drawdown %"]),
        "Holdout trades": int(hold_metrics["Trades"]),
        "Holdout profit factor": float(hold_metrics["Profit factor"]),
        "Holdout PnL": float(hold_metrics["Net PnL"]),
        "Overfit diagnostics": overfit_diagnostics(selected_train_trades, hold_trades),
        "Indicator warmup": "Training candles initialize indicators; trading begins at the first holdout candle.",
        "Warning": "Holdout is a single historical sample; repeated tuning after viewing it invalidates its role as untouched data."
    }
    return results, {**summary, "holdout_trade_count": len(hold_trades)}


def parameter_sensitivity(frame: pd.DataFrame, rr_values=(1.5, 2.0, 2.5),
                          atr_values=(1.0, 1.5, 2.0), warmup_bars: int = 180,
                          test_bars: int = 100, step_bars: int | None = None,
                          initial_capital: float = 10000.0, risk_pct: float = 1.0,
                          fee_rate: float = 0.0006, slippage: float = 0.0003,
                          leverage: float = 1.0) -> pd.DataFrame:
    """Compare a small parameter grid across identical rolling OOS folds.

    Ranking is descriptive: median fold return first, then worst fold return.
    It is not a parameter optimizer and multiple comparisons can still overfit.
    """
    rr_grid = sorted({float(x) for x in rr_values})
    atr_grid = sorted({float(x) for x in atr_values})
    if not rr_grid or not atr_grid or any(
        not math.isfinite(x) or x <= 0 for x in rr_grid + atr_grid
    ):
        raise ValueError("RR and ATR grids must contain finite positive values")
    rows = []
    for rr in rr_grid:
        for atr in atr_grid:
            folds, summary = walk_forward_validation(
                frame, warmup_bars=warmup_bars, test_bars=test_bars,
                step_bars=step_bars, initial_capital=initial_capital,
                risk_pct=risk_pct, rr=rr, atr_mult=atr, fee_rate=fee_rate,
                slippage=slippage, leverage=leverage
            )
            rows.append({
                "RR": rr, "ATR multiplier": atr,
                "Folds": summary["Folds"],
                "OOS trades": summary["Total OOS trades"],
                "Positive folds %": summary["Positive folds %"],
                "Median fold return %": summary["Median fold return %"],
                "Worst fold return %": summary["Worst fold return %"],
                "Median fold drawdown %": summary["Median fold drawdown %"],
            })
    return pd.DataFrame(rows).sort_values(
        ["Median fold return %", "Worst fold return %", "Positive folds %"],
        ascending=False
    ).reset_index(drop=True)


def classify_market_regime(frame: pd.DataFrame, slope_lookback: int = 20,
                           slope_threshold_pct: float = 0.5) -> pd.Series:
    """Classify each candle using only that candle's close and trailing EMA200 slope.

    Bull/bear labels require price and EMA slope agreement. All other candles
    with sufficient history are sideways. The first warmup segment is marked
    INSUFFICIENT_HISTORY rather than guessed.
    """
    from .engine import normalize_ohlcv
    if isinstance(slope_lookback, bool) or int(slope_lookback) != slope_lookback or slope_lookback < 1:
        raise ValueError("slope_lookback must be a positive integer")
    if not math.isfinite(float(slope_threshold_pct)) or slope_threshold_pct < 0:
        raise ValueError("slope_threshold_pct must be finite and non-negative")
    d = normalize_ohlcv(frame)
    ema200 = d["Close"].ewm(span=200, adjust=False).mean()
    slope = (ema200 / ema200.shift(int(slope_lookback)) - 1.0) * 100.0
    regime = pd.Series("SIDEWAYS", index=d.index, dtype="object", name="Regime")
    enough = slope.notna()
    bull = enough & (d["Close"] > ema200) & (slope >= float(slope_threshold_pct))
    bear = enough & (d["Close"] < ema200) & (slope <= -float(slope_threshold_pct))
    regime.loc[bull] = "BULL"
    regime.loc[bear] = "BEAR"
    regime.loc[~enough] = "INSUFFICIENT_HISTORY"
    return regime


def regime_performance(frame: pd.DataFrame, trades: pd.DataFrame,
                       slope_lookback: int = 20,
                       slope_threshold_pct: float = 0.5) -> pd.DataFrame:
    """Attribute completed trades to the regime known at their entry open.

    Backtest entry_time is the current candle timestamp. To avoid look-ahead,
    regime is sampled from the preceding completed candle, not the entry
    candle's eventual close. Candle share is included as context, not exposure.
    """
    regimes = classify_market_regime(frame, slope_lookback, slope_threshold_pct)
    valid_regimes = ("BULL", "BEAR", "SIDEWAYS")
    counts = regimes[regimes.isin(valid_regimes)].value_counts()
    total_valid = int(counts.sum())
    trade_regimes: list[str] = []
    if trades is not None and not trades.empty:
        prior_regimes = regimes.shift(1)
        entry_times = trades["entry_time"] if "entry_time" in trades.columns else [None] * len(trades)
        for raw_time in entry_times:
            try:
                ts = pd.Timestamp(raw_time)
                # Match the entry candle; if timestamp is absent, use the
                # immediately preceding available candle only when exact
                # timestamp alignment can be established.
                pos = regimes.index.get_indexer([ts], method="nearest")[0]
                if pos < 1 or abs(regimes.index[pos] - ts) > pd.Timedelta(seconds=1):
                    trade_regimes.append("UNCLASSIFIED")
                else:
                    value = str(prior_regimes.iloc[pos])
                    trade_regimes.append(value if value in valid_regimes else "UNCLASSIFIED")
            except Exception:
                trade_regimes.append("UNCLASSIFIED")
    else:
        trade_regimes = []

    work = trades.copy() if trades is not None else pd.DataFrame()
    if not work.empty and "net_pnl" in work.columns:
        work["Regime"] = trade_regimes
        work["net_pnl"] = pd.to_numeric(work["net_pnl"], errors="coerce")
    rows = []
    for regime in valid_regimes:
        subset = work[work["Regime"] == regime] if not work.empty and "Regime" in work else pd.DataFrame()
        pnl = subset["net_pnl"].dropna() if not subset.empty and "net_pnl" in subset else pd.Series(dtype=float)
        wins = int((pnl > 0).sum())
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = float(-pnl[pnl < 0].sum())
        rows.append({
            "Regime": regime,
            "Candle share %": float(counts.get(regime, 0) / total_valid * 100) if total_valid else 0.0,
            "Trades": int(len(pnl)),
            "Win rate %": float(wins / len(pnl) * 100) if len(pnl) else 0.0,
            "Net PnL": float(pnl.sum()) if len(pnl) else 0.0,
            "Average trade PnL": float(pnl.mean()) if len(pnl) else 0.0,
            "Profit factor": (gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)),
        })
    unclassified = int(sum(x == "UNCLASSIFIED" for x in trade_regimes))
    rows.append({"Regime": "UNCLASSIFIED", "Candle share %": 0.0,
                 "Trades": unclassified, "Win rate %": 0.0, "Net PnL": 0.0,
                 "Average trade PnL": 0.0, "Profit factor": 0.0})
    return pd.DataFrame(rows)




def detect_regime_shift(frame: pd.DataFrame, slope_lookback: int = 20,
                        slope_threshold_pct: float = 0.5,
                        volatility_multiplier: float = 1.5,
                        confirmation_bars: int = 3) -> dict:
    """Detect a regime transition using only trailing, completed candles.

    A new state is considered confirmed only after `confirmation_bars`
    consecutive observations. Until then the engine reports TRANSITION and
    advises WAIT. This is deliberately conservative and does not predict
    future price direction.
    """
    from .engine import normalize_ohlcv
    if isinstance(confirmation_bars, bool) or int(confirmation_bars) != confirmation_bars or confirmation_bars < 1:
        raise ValueError("confirmation_bars must be a positive integer")
    if not math.isfinite(float(volatility_multiplier)) or volatility_multiplier <= 1.0:
        raise ValueError("volatility_multiplier must be finite and greater than 1")
    d = normalize_ohlcv(frame)
    if len(d) < 220:
        return {"state": "INSUFFICIENT_HISTORY", "raw_regime": "INSUFFICIENT_HISTORY",
                "previous_regime": None, "transition": False, "confirmed": False,
                "consecutive_bars": 0, "confidence": 0.0, "risk_multiplier": 0.0,
                "action": "WAIT", "reason": "حداقل ۲۲۰ کندل برای تشخیص رژیم و تغییر آن لازم است."}

    raw = classify_market_regime(d, slope_lookback, slope_threshold_pct).astype(str)
    close = d["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([(d["High"] - d["Low"]), (d["High"] - prev_close).abs(),
                    (d["Low"] - prev_close).abs()], axis=1).max(axis=1)
    atr_pct = tr.ewm(alpha=1/14, adjust=False).mean() / close * 100.0
    baseline = atr_pct.rolling(100, min_periods=60).median()
    high_vol = atr_pct > baseline * float(volatility_multiplier)
    raw.loc[high_vol & baseline.notna()] = "HIGH_VOLATILITY"

    current = str(raw.iloc[-1])
    run = 0
    for value in reversed(raw.tolist()):
        if value != current:
            break
        run += 1
    previous = None
    if run < len(raw):
        previous = str(raw.iloc[-run-1])
    confirmed = current in ("BULL", "BEAR", "SIDEWAYS", "HIGH_VOLATILITY") and run >= int(confirmation_bars)
    transition = current != previous and not confirmed
    confidence = min(1.0, run / float(confirmation_bars)) if current != "INSUFFICIENT_HISTORY" else 0.0
    if current == "HIGH_VOLATILITY":
        action, risk = ("REDUCE_RISK_OR_STAND_ASIDE", 0.0 if not confirmed else 0.25)
    elif not confirmed:
        action, risk = "WAIT_FOR_CONFIRMATION", 0.0
    elif current == "BULL":
        action, risk = "TREND_FOLLOWING_LONG_BIAS_RESEARCH", 1.0
    elif current == "BEAR":
        action, risk = "TREND_FOLLOWING_SHORT_BIAS_RESEARCH", 1.0
    else:
        action, risk = "RANGE_STRATEGY_RESEARCH_ONLY", 0.5
    return {"state": current if confirmed else ("TRANSITION" if transition else current),
            "raw_regime": current, "previous_regime": previous,
            "transition": bool(transition), "confirmed": bool(confirmed),
            "consecutive_bars": int(run), "confidence": float(confidence),
            "risk_multiplier": float(risk), "action": action,
            "current_atr_pct": float(atr_pct.iloc[-1]),
            "baseline_atr_pct": float(baseline.iloc[-1]) if pd.notna(baseline.iloc[-1]) else None,
            "reason": ("تغییر رژیم هنوز به تعداد کندل تأیید نرسیده؛ فعلاً WAIT." if not confirmed
                       else "رژیم با تعداد کندل تأییدشده پایدارتر است؛ این نتیجه همچنان پژوهشی است.")}


def adaptive_strategy_decision(frame: pd.DataFrame, signal: dict | None = None,
                               slope_lookback: int = 20,
                               slope_threshold_pct: float = 0.5,
                               volatility_multiplier: float = 1.5,
                               confirmation_bars: int = 3) -> dict:
    """Select a research strategy family and gate a candidate signal conservatively."""
    shift = detect_regime_shift(frame, slope_lookback, slope_threshold_pct,
                                volatility_multiplier, confirmation_bars)
    side = str((signal or {}).get("signal", "WAIT")).upper()
    regime = shift["raw_regime"]
    profiles = {
        "BULL": {"strategy": "TREND_FOLLOWING_LONG_BIAS", "allowed_side": "LONG", "risk": 1.0,
                 "checks": ["pullback_or_breakout_confirmation", "volume_confirmation", "stop_from_ATR"]},
        "BEAR": {"strategy": "TREND_FOLLOWING_SHORT_BIAS", "allowed_side": "SHORT", "risk": 1.0,
                 "checks": ["pullback_or_breakdown_confirmation", "volume_confirmation", "stop_from_ATR"]},
        "SIDEWAYS": {"strategy": "RANGE_MEAN_REVERSION_RESEARCH", "allowed_side": "NONE", "risk": 0.5,
                     "checks": ["range_boundary_confirmation", "avoid_mid_range_entries", "tight_risk_limit"]},
        "HIGH_VOLATILITY": {"strategy": "STAND_ASIDE_OR_REDUCED_RISK", "allowed_side": "NONE", "risk": 0.0,
                             "checks": ["wait_for_volatility_normalization"]},
    }
    profile = profiles.get(regime, {"strategy": "NO_TRADE", "allowed_side": "NONE", "risk": 0.0,
                                    "checks": ["obtain_more_valid_history"]})
    if not shift["confirmed"]:
        status = "WAIT_TRANSITION"
        risk = 0.0
    elif regime == "BULL":
        status = "ALLOW_RESEARCH" if side in ("LONG", "WAIT") else "WAIT_CONFLICT"
        risk = profile["risk"]
    elif regime == "BEAR":
        status = "ALLOW_RESEARCH" if side in ("SHORT", "WAIT") else "WAIT_CONFLICT"
        risk = profile["risk"]
    else:
        status, risk = "WAIT", profile["risk"]
    return {**shift, "strategy": profile["strategy"], "allowed_side": profile["allowed_side"],
            "signal": side, "signal_status": status, "risk_multiplier": float(risk),
            "required_checks": profile["checks"], "execution": "DISABLED",
            "warning": "این موتور فقط انتخاب خانواده استراتژی و فیلتر پژوهشی انجام می‌دهد؛ تا اعتبارسنجی خارج از نمونه، اجرای خودکار مجاز نیست."}

def adaptive_regime_guidance(frame: pd.DataFrame, signal: dict | None = None,
                             slope_lookback: int = 20,
                             slope_threshold_pct: float = 0.5,
                             volatility_multiplier: float = 1.5) -> dict:
    """Return conservative strategy guidance from trailing, completed candles.

    This is a research filter, not a strategy switch or execution instruction.
    The latest candle is used only for a current-state dashboard; backtests must
    call it on data truncated at each decision timestamp to avoid look-ahead.
    """
    from .engine import normalize_ohlcv
    if not math.isfinite(float(volatility_multiplier)) or volatility_multiplier <= 1.0:
        raise ValueError("volatility_multiplier must be finite and greater than 1")
    d = normalize_ohlcv(frame)
    if len(d) < 220:
        return {"regime": "INSUFFICIENT_HISTORY", "strategy": "NO_TRADE",
                "risk_multiplier": 0.0, "signal_status": "WAIT",
                "reason": "برای ارزیابی رژیم تطبیقی حداقل ۲۲۰ کندل لازم است.",
                "execution": "DISABLED"}
    close = d["Close"]
    ema200 = close.ewm(span=200, adjust=False).mean()
    slope = (ema200 / ema200.shift(int(slope_lookback)) - 1.0) * 100.0
    prev_close = close.shift(1)
    tr = pd.concat([(d["High"]-d["Low"]), (d["High"]-prev_close).abs(),
                    (d["Low"]-prev_close).abs()], axis=1).max(axis=1)
    atr_pct = tr.ewm(alpha=1/14, adjust=False).mean() / close * 100.0
    baseline = atr_pct.rolling(100, min_periods=60).median()
    current_vol = float(atr_pct.iloc[-1])
    baseline_vol = float(baseline.iloc[-1]) if pd.notna(baseline.iloc[-1]) else float("nan")
    if not math.isfinite(baseline_vol) or baseline_vol <= 0:
        regime = "INSUFFICIENT_HISTORY"
    elif current_vol > baseline_vol * float(volatility_multiplier):
        regime = "HIGH_VOLATILITY"
    elif float(close.iloc[-1]) > float(ema200.iloc[-1]) and float(slope.iloc[-1]) >= float(slope_threshold_pct):
        regime = "BULL"
    elif float(close.iloc[-1]) < float(ema200.iloc[-1]) and float(slope.iloc[-1]) <= -float(slope_threshold_pct):
        regime = "BEAR"
    else:
        regime = "SIDEWAYS"

    side = (signal or {}).get("signal", "WAIT")
    if regime == "BULL":
        strategy, risk_mult = "TREND_FOLLOWING_LONG_BIAS", 1.0
        status = "ALLOW_RESEARCH" if side in ("LONG", "WAIT") else "WAIT_CONFLICT"
        reason = "روند صعودی؛ فقط ستاپ‌های هم‌جهت با روند برای بررسی پژوهشی مناسب‌ترند."
    elif regime == "BEAR":
        strategy, risk_mult = "TREND_FOLLOWING_SHORT_BIAS", 1.0
        status = "ALLOW_RESEARCH" if side in ("SHORT", "WAIT") else "WAIT_CONFLICT"
        reason = "روند نزولی؛ فقط ستاپ‌های هم‌جهت با روند برای بررسی پژوهشی مناسب‌ترند."
    elif regime == "SIDEWAYS":
        strategy, risk_mult = "RANGE_OR_MEAN_REVERSION_RESEARCH", 0.5
        status = "WAIT" if side in ("LONG", "SHORT") else "WAIT"
        reason = "بازار خنثی؛ استراتژی روندی بدون تأیید شکست/بازگشت مناسب فرض نمی‌شود."
    elif regime == "HIGH_VOLATILITY":
        strategy, risk_mult = "REDUCE_RISK_OR_STAND_ASIDE", 0.25
        status = "WAIT"
        reason = "نوسان جاری به‌طور غیرعادی بالاست؛ کاهش ریسک یا عدم معامله ترجیح داده می‌شود."
    else:
        strategy, risk_mult = "NO_TRADE", 0.0
        status = "WAIT"
        reason = "تاریخچه یا داده کافی برای تشخیص قابل اتکا وجود ندارد."
    shift_report = detect_regime_shift(d, slope_lookback, slope_threshold_pct,
                                       volatility_multiplier, confirmation_bars=3)
    return {"regime": regime, "strategy": strategy,
            "risk_multiplier": risk_mult, "signal_status": status,
            "current_atr_pct": current_vol, "baseline_atr_pct": baseline_vol,
            "ema200_slope_pct": float(slope.iloc[-1]) if pd.notna(slope.iloc[-1]) else None,
            "regime_shift": shift_report,
            "reason": reason, "execution": "DISABLED",
            "warning": "راهنمای رژیمی تضمین سود نیست و تا اعتبارسنجی خارج از نمونه نباید خودکار اجرا شود."}

def compare_market_matrix(frames: dict[str, pd.DataFrame],
                          initial_capital: float = 10000.0,
                          risk_pct: float = 1.0, rr: float = 2.0,
                          atr_mult: float = 1.5, fee_rate: float = 0.0006,
                          slippage: float = 0.0003, leverage: float = 1.0) -> pd.DataFrame:
    """Compare independently fetched symbol/timeframe datasets with identical rules.

    Each row is a separate backtest with its own starting capital. Results are
    not a combined portfolio and do not model cross-market correlation,
    simultaneous capital allocation, or differing instrument contract specs.
    Failed datasets are retained as rows so a partial batch is auditable.
    """
    from .engine import latest_signal
    from .quality import inspect_ohlcv
    if not isinstance(frames, dict) or not frames:
        raise ValueError("Provide at least one labeled market dataset")
    rows = []
    for label, frame in frames.items():
        base = {"Market / timeframe": str(label)}
        try:
            quality = inspect_ohlcv(frame)
            if not quality["valid"]:
                raise ValueError("; ".join(quality["errors"]))
            metrics, trades, _ = backtest(
                frame, initial_capital, risk_pct, rr, atr_mult,
                fee_rate, slippage, leverage
            )
            signal = latest_signal(frame, rr, atr_mult)
            rows.append({**base,
                "Status": "OK", "Candles": int(quality["rows"]),
                "Last candle": str(quality["last_timestamp"]),
                "Signal": signal["signal"], "Return %": float(metrics["Return %"]),
                "Max drawdown %": float(metrics["Max drawdown %"]),
                "Trades": int(metrics["Trades"]),
                "Win rate %": float(metrics["Win rate %"]),
                "Profit factor": float(metrics["Profit factor"]),
                "Net PnL": float(metrics["Net PnL"]),
                "Warnings": " | ".join(quality["warnings"]),
                "Error": ""})
        except Exception as exc:
            rows.append({**base, "Status": "ERROR", "Candles": 0,
                         "Last candle": "", "Signal": "N/A",
                         "Return %": np.nan, "Max drawdown %": np.nan,
                         "Trades": 0, "Win rate %": np.nan,
                         "Profit factor": np.nan, "Net PnL": np.nan,
                         "Warnings": "", "Error": str(exc)})
    result = pd.DataFrame(rows)
    if "Return %" in result:
        result = result.sort_values("Return %", ascending=False, na_position="last").reset_index(drop=True)
    return result


def walk_forward_strategy_selection(frame: pd.DataFrame, warmup_bars: int = 240,
                                    test_bars: int = 120, step_bars: int | None = None,
                                    initial_capital: float = 10000.0,
                                    risk_pct: float = 1.0, rr: float = 2.0,
                                    atr_mult: float = 1.5, fee_rate: float = 0.0006,
                                    slippage: float = 0.0003, leverage: float = 1.0,
                                    min_train_trades: int = 3,
                                    strategies: tuple[str, ...] = ("trend_following", "mean_reversion")) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select a strategy on each training window, then test it on the next OOS window.

    The selector never uses test-window outcomes. Training score is net return
    minus absolute drawdown; a minimum trade count prevents selecting a strategy
    solely because it did nothing. This is a research comparison, not live
    auto-switching or proof of future profitability.
    """
    from .engine import backtest
    allowed = {"trend_following", "mean_reversion"}
    chosen_strategies = tuple(dict.fromkeys(strategies))
    if not chosen_strategies or any(x not in allowed for x in chosen_strategies):
        raise ValueError("strategies must contain trend_following and/or mean_reversion")
    if isinstance(warmup_bars, bool) or int(warmup_bars) != warmup_bars or warmup_bars < 220:
        raise ValueError("warmup_bars must be an integer >= 220")
    if isinstance(test_bars, bool) or int(test_bars) != test_bars or test_bars < 60:
        raise ValueError("test_bars must be an integer >= 60")
    step = int(test_bars if step_bars is None else step_bars)
    if step < 1 or min_train_trades < 1:
        raise ValueError("step_bars and min_train_trades must be positive")
    if frame is None or len(frame) < warmup_bars + test_bars:
        raise ValueError("Not enough candles for one training and out-of-sample window")

    fold_rows: list[dict] = []
    candidate_rows: list[dict] = []
    start = int(warmup_bars)
    fold_no = 1
    while start + int(test_bars) <= len(frame):
        train = frame.iloc[:start]
        test_end = start + int(test_bars)
        combined = frame.iloc[:test_end]
        train_scores = []
        for strategy in chosen_strategies:
            metrics, trades, _ = backtest(train, initial_capital, risk_pct, rr,
                                          atr_mult, fee_rate, slippage, leverage,
                                          strategy_mode=strategy)
            eligible = int(metrics["Trades"]) >= int(min_train_trades)
            score = float(metrics["Return %"]) - abs(float(metrics["Max drawdown %"]))
            row = {"Fold": fold_no, "Strategy": strategy,
                   "Train trades": int(metrics["Trades"]),
                   "Train return %": float(metrics["Return %"]),
                   "Train max drawdown %": float(metrics["Max drawdown %"]),
                   "Train score": score, "Eligible": eligible}
            candidate_rows.append(row)
            if eligible:
                train_scores.append((score, int(metrics["Trades"]), strategy))
        if train_scores:
            # Deterministic tie-break: more trades, then stable strategy name.
            selected = sorted(train_scores, key=lambda x: (-x[0], -x[1], x[2]))[0][2]
            oos_metrics, oos_trades, _ = backtest(
                combined, initial_capital, risk_pct, rr, atr_mult,
                fee_rate, slippage, leverage, start_index=start,
                strategy_mode=selected)
            last_known_regime = str(classify_market_regime(train).iloc[-1])
            fold_rows.append({"Fold": fold_no, "Selected strategy": selected,
                              "Training regime at selection": last_known_regime,
                              "Train end": str(train.index[-1]),
                              "Test start": str(frame.index[start]),
                              "Test end": str(frame.index[test_end - 1]),
                              "OOS trades": int(oos_metrics["Trades"]),
                              "OOS return %": float(oos_metrics["Return %"]),
                              "OOS max drawdown %": float(oos_metrics["Max drawdown %"]),
                              "OOS profit factor": float(oos_metrics["Profit factor"]),
                              "OOS net PnL": float(oos_metrics["Net PnL"])})
        else:
            fold_rows.append({"Fold": fold_no, "Selected strategy": "NO_TRADE",
                              "Training regime at selection": str(classify_market_regime(train).iloc[-1]),
                              "Train end": str(train.index[-1]),
                              "Test start": str(frame.index[start]),
                              "Test end": str(frame.index[test_end - 1]),
                              "OOS trades": 0, "OOS return %": 0.0,
                              "OOS max drawdown %": 0.0, "OOS profit factor": 0.0,
                              "OOS net PnL": 0.0})
        fold_no += 1
        start += step

    folds = pd.DataFrame(fold_rows)
    candidates = pd.DataFrame(candidate_rows)
    traded = folds[folds["Selected strategy"] != "NO_TRADE"]
    summary = {"Folds": int(len(folds)),
               "Active selection folds": int(len(traded)),
               "No-trade folds": int((folds["Selected strategy"] == "NO_TRADE").sum()),
               "Total OOS trades": int(folds["OOS trades"].sum()),
               "Positive OOS folds %": float((traded["OOS return %"] > 0).mean() * 100) if len(traded) else 0.0,
               "Median OOS return %": float(traded["OOS return %"].median()) if len(traded) else 0.0,
               "Worst OOS return %": float(traded["OOS return %"].min()) if len(traded) else 0.0,
               "Strategy selection": "Training-only per fold; test outcomes are not used for selection",
               "Warning": "Repeatedly changing rules after inspecting OOS results invalidates the holdout evidence. Results are historical research, not a forecast."}
    return folds, candidates, summary


def _binomial_sign_pvalue(wins: int, losses: int) -> float:
    """One-sided exact sign-test p-value for positive trade outcomes.

    Zero-PnL trades are omitted. Assumes independent, identically distributed
    win/loss signs under the null; market dependence can violate this assumption.
    """
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(int(wins), n + 1)) / (2 ** n)
    return float(min(1.0, max(0.0, tail)))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni family-wise adjusted p-values, in original order."""
    p = [float(x) for x in p_values]
    if any(not math.isfinite(x) or x < 0 or x > 1 for x in p):
        raise ValueError("p-values must be finite and between 0 and 1")
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def compare_strategy_universe(datasets: dict[str, pd.DataFrame],
                              strategies: tuple[str, ...] = ("trend_following", "mean_reversion"),
                              initial_capital: float = 10000.0,
                              risk_pct: float = 1.0, rr: float = 2.0,
                              atr_mult: float = 1.5, fee_rate: float = 0.0006,
                              slippage: float = 0.0003, leverage: float = 1.0,
                              min_trades_for_inference: int = 20,
                              family_alpha: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """Compare fixed strategies across named symbol/timeframe datasets.

    Each dataset/strategy pair is an independent single-market backtest. The
    exact sign-test p-value is adjusted across the complete tested family using
    Holm-Bonferroni. Statistical inference is withheld below the trade threshold.
    This is exploratory: sign-test IID assumptions do not model serial or
    cross-market dependence, and no strategy is automatically selected/live-run.
    Dataset keys should identify both instrument and timeframe where relevant.
    """
    from .engine import backtest
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets must be a non-empty mapping")
    allowed = {"trend_following", "mean_reversion"}
    chosen = tuple(dict.fromkeys(strategies))
    if not chosen or any(s not in allowed for s in chosen):
        raise ValueError("Unknown strategy in strategy universe")
    if len(datasets) * len(chosen) > 100:
        raise ValueError("At most 100 dataset/strategy combinations are allowed")
    if isinstance(min_trades_for_inference, bool) or int(min_trades_for_inference) != min_trades_for_inference or min_trades_for_inference < 5:
        raise ValueError("min_trades_for_inference must be an integer >= 5")
    if not math.isfinite(float(family_alpha)) or not 0 < family_alpha < 1:
        raise ValueError("family_alpha must be between 0 and 1")

    rows: list[dict] = []
    raw_p: list[float] = []
    for dataset_name, frame in datasets.items():
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("Dataset names must be non-empty strings")
        for strategy in chosen:
            metrics, trades, _ = backtest(
                frame, initial_capital, risk_pct, rr, atr_mult,
                fee_rate, slippage, leverage, strategy_mode=strategy)
            pnl = (pd.to_numeric(trades["net_pnl"], errors="coerce").dropna().to_numpy(dtype=float)
                   if not trades.empty and "net_pnl" in trades else np.array([], dtype=float))
            if not np.isfinite(pnl).all():
                raise ValueError("Non-finite trade PnL encountered")
            wins = int(np.sum(pnl > 0)); losses = int(np.sum(pnl < 0))
            count = wins + losses
            inferential = count >= int(min_trades_for_inference)
            pval = _binomial_sign_pvalue(wins, losses) if inferential else 1.0
            raw_p.append(pval)
            rows.append({
                "Dataset (symbol | timeframe)": dataset_name,
                "Strategy": strategy,
                "Trades": int(len(pnl)),
                "Wins": wins,
                "Losses": losses,
                "Net PnL": float(pnl.sum()) if len(pnl) else 0.0,
                "Expectancy": float(pnl.mean()) if len(pnl) else 0.0,
                "Return %": float(metrics["Return %"]),
                "Max drawdown %": float(metrics["Max drawdown %"]),
                "Profit factor": float(metrics["Profit factor"]),
                "Sign-test p (one-sided)": pval,
                "Inference eligible": bool(inferential),
            })
    adjusted = holm_adjust(raw_p)
    for row, adj in zip(rows, adjusted):
        row["Holm adjusted p"] = float(adj)
        row["Family-wise flag"] = bool(row["Inference eligible"] and adj < family_alpha)
    report = pd.DataFrame(rows).sort_values(
        ["Holm adjusted p", "Expectancy", "Max drawdown %"],
        ascending=[True, False, False]).reset_index(drop=True)
    summary = {
        "Tested combinations": int(len(report)),
        "Datasets": int(len(datasets)),
        "Strategies": list(chosen),
        "Inference-eligible combinations": int(report["Inference eligible"].sum()),
        "Holm family-wise flags": int(report["Family-wise flag"].sum()),
        "Family alpha": float(family_alpha),
        "Correction": "Holm-Bonferroni family-wise error control",
        "Test": "One-sided exact binomial sign test on net trade outcomes",
        "Caveat": "Sign-test inference assumes independent trade signs. Serial dependence, overlapping trades, cross-market correlation and repeated research iterations can invalidate nominal p-values. This is not proof of edge or a forecast.",
        "Selection": "No automatic best-strategy selection or live execution",
    }
    return report, summary
