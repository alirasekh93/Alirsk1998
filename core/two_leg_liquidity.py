"""Research implementation of the two-leg + liquidity-sweep setup.

The source video describes a first leg, second leg, liquidity and candle
confirmation. Exact discretionary annotations are not fully machine-readable,
so every numerical threshold is explicit/configurable and this module is
research-only. It never places orders.
"""
from __future__ import annotations

import math
import pandas as pd


def _pivots(frame: pd.DataFrame, left: int, right: int):
    highs, lows = [], []
    for i in range(left, len(frame) - right):
        h = float(frame.High.iloc[i]); l = float(frame.Low.iloc[i])
        if h >= float(frame.High.iloc[i-left:i+right+1].max()):
            highs.append((i, h))
        if l <= float(frame.Low.iloc[i-left:i+right+1].min()):
            lows.append((i, l))
    return highs, lows


def evaluate_two_leg_liquidity_setup(
    frame: pd.DataFrame, *, pivot_left: int = 2, pivot_right: int = 2,
    min_leg_ratio: float = 0.5, max_leg_ratio: float = 1.8,
    target_r: float = 1.0, max_bars_since_pivot: int = 80,
) -> dict:
    """Evaluate only the latest completed candle; missing evidence => WAIT.

    Bullish: swing high -> swing low (leg 1) -> lower swing high (retracement)
    -> sweep below leg-1 low and close back above it with bullish candle
    confirmation (engulfing or close above previous high). Bearish is mirrored.
    TP1 defaults to 1R as a configurable research baseline, not a video-verified
    numeric rule. No intrabar/live execution is supported.
    """
    required = {"Open", "High", "Low", "Close"}
    if frame is None or len(frame) < max(30, pivot_left + pivot_right + 10):
        return {"status": "WAIT", "side": None, "reason": "تاریخچه کافی برای تشخیص لگ‌ها و پیوت‌ها وجود ندارد.", "execution": "DISABLED"}
    if not required.issubset(frame.columns):
        return {"status": "WAIT", "side": None, "reason": "ستون‌های OHLC کامل نیستند.", "execution": "DISABLED"}
    if pivot_left < 1 or pivot_right < 1 or min_leg_ratio <= 0 or max_leg_ratio < min_leg_ratio or target_r <= 0:
        raise ValueError("Invalid two-leg setup parameters")
    d = frame.copy().sort_index()
    for c in required:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=list(required))
    if len(d) < max(30, pivot_left + pivot_right + 10):
        return {"status": "WAIT", "side": None, "reason": "کندل معتبر کافی نیست.", "execution": "DISABLED"}
    highs, lows = _pivots(d, pivot_left, pivot_right)
    last_i = len(d) - 1
    last = d.iloc[-1]; prev = d.iloc[-2]
    checks = []

    def finish(side, entry, stop, reason, details):
        risk = abs(entry - stop)
        if not all(math.isfinite(x) for x in (entry, stop, risk)) or risk <= 0:
            return {"status": "WAIT", "side": None, "reason": "فاصله ورود و حد ضرر معتبر نیست.", "execution": "DISABLED", "checks": checks}
        target = entry + target_r * risk if side == "LONG" else entry - target_r * risk
        return {"status": "RESEARCH_SIGNAL", "side": side, "entry": entry,
                "stop_loss": stop, "tp1": target, "risk_reward_tp1": target_r,
                "reason": reason, "details": details, "checks": checks,
                "timestamp": str(d.index[-1]), "execution": "DISABLED"}

    # Long pattern: H -> L -> lower H, then a sell-side liquidity sweep.
    for h1 in reversed(highs):
        if h1[0] >= last_i - 2: continue
        h2s = [x for x in highs if h1[0] < x[0] < last_i - 1 and x[1] < h1[1]]
        if not h2s: continue
        h2 = h2s[-1]
        l1s = [x for x in lows if h1[0] < x[0] < h2[0]]
        if not l1s: continue
        l1 = l1s[-1]
        if last_i - h2[0] > max_bars_since_pivot: continue
        leg1 = h1[1] - l1[1]; leg2 = h2[1] - l1[1]
        ratio = leg2 / leg1 if leg1 > 0 else 0
        if not min_leg_ratio <= ratio <= max_leg_ratio: continue
        sweep = float(last.Low) < l1[1] and float(last.Close) > l1[1]
        bullish = float(last.Close) > float(last.Open)
        engulf = bullish and float(last.Close) >= float(prev.High) and float(last.Open) <= float(prev.Close)
        reclaim = bullish and float(last.Close) > float(prev.High)
        checks = [{"check": "1Leg + 2Leg", "passed": True, "detail": f"نسبت اندازه لگ دوم به اول: {ratio:.2f}"},
                  {"check": "Liquidity sweep", "passed": sweep, "detail": f"کف لگ اول: {l1[1]:.8g}"},
                  {"check": "Candle confirmation", "passed": bool(sweep and (engulf or reclaim)), "detail": "کندل صعودی با پوشای صعودی یا بسته‌شدن بالاتر از سقف کندل قبل"}]
        if sweep and bullish and (engulf or reclaim):
            return finish("LONG", float(last.Close), float(last.Low),
                          "دو لگ نزولی، جمع‌آوری نقدینگی زیر کف لگ اول و تأیید کندلی صعودی.",
                          {"leg1_size": leg1, "leg2_size": leg2, "leg_ratio": ratio, "liquidity_level": l1[1], "confirmation": "bullish_engulfing_or_close_above_previous_high"})

    # Short pattern: L -> H -> higher L, then a buy-side liquidity sweep.
    for l1 in reversed(lows):
        if l1[0] >= last_i - 2: continue
        l2s = [x for x in lows if l1[0] < x[0] < last_i - 1 and x[1] > l1[1]]
        if not l2s: continue
        l2 = l2s[-1]
        h1s = [x for x in highs if l1[0] < x[0] < l2[0]]
        if not h1s: continue
        h1 = h1s[-1]
        if last_i - l2[0] > max_bars_since_pivot: continue
        leg1 = h1[1] - l1[1]; leg2 = h1[1] - l2[1]
        ratio = leg2 / leg1 if leg1 > 0 else 0
        if not min_leg_ratio <= ratio <= max_leg_ratio: continue
        sweep = float(last.High) > h1[1] and float(last.Close) < h1[1]
        bearish = float(last.Close) < float(last.Open)
        engulf = bearish and float(last.Close) <= float(prev.Low) and float(last.Open) >= float(prev.Close)
        reclaim = bearish and float(last.Close) < float(prev.Low)
        checks = [{"check": "1Leg + 2Leg", "passed": True, "detail": f"نسبت اندازه لگ دوم به اول: {ratio:.2f}"},
                  {"check": "Liquidity sweep", "passed": sweep, "detail": f"سقف لگ اول: {h1[1]:.8g}"},
                  {"check": "Candle confirmation", "passed": bool(sweep and (engulf or reclaim)), "detail": "کندل نزولی با پوشای نزولی یا بسته‌شدن پایین‌تر از کف کندل قبل"}]
        if sweep and bearish and (engulf or reclaim):
            return finish("SHORT", float(last.Close), float(last.High),
                          "دو لگ صعودی، جمع‌آوری نقدینگی بالای سقف لگ اول و تأیید کندلی نزولی.",
                          {"leg1_size": leg1, "leg2_size": leg2, "leg_ratio": ratio, "liquidity_level": h1[1], "confirmation": "bearish_engulfing_or_close_below_previous_low"})

    return {"status": "WAIT", "side": None,
            "reason": "ترکیب کامل 1Leg + 2Leg + جمع‌آوری نقدینگی + تأیید کندلی در آخرین کندل دیده نشد.",
            "checks": checks, "execution": "DISABLED"}
