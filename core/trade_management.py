"""Deterministic management rules for existing simulated positions; never sends orders."""
from __future__ import annotations
from datetime import datetime, timezone
import math


def _valid_price(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def manage_open_positions(account, marks, atr_by_symbol=None, *, fee_rate=0.0006,
                          break_even_r=1.0, partial_take_r=1.5,
                          partial_fraction=0.5, trailing_atr=2.0,
                          timestamp=None):
    """Update stops and optionally take one partial profit using completed-bar marks.

    Stop changes apply to subsequent bars, avoiding look-ahead within the current OHLC bar.
    """
    atr_by_symbol = atr_by_symbol or {}
    fee_rate = float(fee_rate)
    if not math.isfinite(fee_rate) or not 0 <= fee_rate < 0.05:
        raise ValueError("Invalid fee rate")
    if not 0 < partial_fraction < 1:
        raise ValueError("partial_fraction must be between zero and one")
    if break_even_r <= 0 or partial_take_r <= 0 or trailing_atr <= 0:
        raise ValueError("R thresholds and ATR multiplier must be positive")
    stamp = timestamp or datetime.now(timezone.utc).isoformat()
    changes, partials = [], []
    for p in list(account.positions):
        symbol, side = p["symbol"], p["side"]
        if symbol not in marks:
            continue
        mark = _valid_price(marks[symbol], "Mark")
        entry, old_stop = _valid_price(p["entry"], "Entry"), _valid_price(p["stop"], "Stop")
        initial_risk = abs(entry - float(p.get("initial_stop", old_stop)))
        if initial_risk <= 0:
            initial_risk = abs(entry - old_stop)
        if initial_risk <= 0:
            continue
        signed_move = (mark - entry) if side == "LONG" else (entry - mark)
        r_multiple = signed_move / initial_risk

        if r_multiple >= partial_take_r and not p.get("partial_taken", False):
            qty = float(p["qty"]) * partial_fraction
            if qty > 0 and qty < float(p["qty"]):
                partials.append(account.close_partial_position(
                    p["id"], qty, mark, fee_rate=fee_rate,
                    reason=f"PARTIAL_TAKE_{partial_take_r:g}R", timestamp=stamp))
                p["partial_taken"] = True

        proposed = old_stop
        if r_multiple >= break_even_r:
            if side == "LONG":
                be = entry * (1 + fee_rate) / (1 - fee_rate)
                proposed = max(proposed, be)
            else:
                be = entry * (1 - fee_rate) / (1 + fee_rate)
                proposed = min(proposed, be)

        atr = atr_by_symbol.get(symbol)
        if atr is not None:
            atr = float(atr)
            if math.isfinite(atr) and atr > 0:
                trail = mark - trailing_atr * atr if side == "LONG" else mark + trailing_atr * atr
                proposed = max(proposed, trail) if side == "LONG" else min(proposed, trail)

        # Stops may only tighten and may never cross the current mark into an invalid side.
        if side == "LONG":
            proposed = min(proposed, mark * (1 - 1e-9))
            tightened = proposed > old_stop
        else:
            proposed = max(proposed, mark * (1 + 1e-9))
            tightened = proposed < old_stop
        if tightened:
            p["stop"] = float(proposed)
            changes.append({"event": "STOP_UPDATE", "id": p["id"], "symbol": symbol,
                            "side": side, "old_stop": old_stop, "new_stop": float(proposed),
                            "mark": mark, "r_multiple": r_multiple,
                            "reason": "BREAK_EVEN_AND_OR_ATR_TRAIL", "timestamp": stamp})
            account.history.append(changes[-1].copy())
    return {"stop_updates": changes, "partial_closes": partials,
            "execution": "paper_only_no_exchange_orders"}
