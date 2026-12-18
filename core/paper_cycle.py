"""One explicit, idempotent candle-driven Paper Trading cycle. No live orders."""
from __future__ import annotations
import pandas as pd
from .adaptive_portfolio import build_regime_aware_portfolio, open_allocations_in_paper
from .trade_management import manage_open_positions


def run_paper_cycle(account, frames: dict[str, pd.DataFrame], limits, *,
                    risk_per_trade_pct: float = 0.5, max_leverage: float = 1.0,
                    fee_rate: float = 0.0006, rr: float = 2.0,
                    atr_mult: float = 1.5, confirmation_bars: int = 3, allow_new_entries: bool = True,
                    management_break_even_r: float = 1.0,
                    management_partial_take_r: float = 1.5,
                    management_partial_fraction: float = 0.5,
                    management_trailing_atr: float = 2.0) -> dict:
    """Process each unseen latest bar, then route fresh regime-approved allocations.

    This is intentionally user-triggered per cycle, not a background daemon.
    A symbol is not re-entered on the same cycle in which its position closes.
    """
    if not frames:
        raise ValueError("At least one symbol frame is required")
    last_seen = getattr(account, "last_processed_bar", {})
    closed, processed, closed_symbols = [], [], set()
    for symbol, frame in frames.items():
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        stamp = pd.Timestamp(frame.index[-1])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        stamp_text = stamp.tz_convert("UTC").isoformat()
        if last_seen.get(symbol) == stamp_text:
            continue
        row = frame.iloc[-1]
        exits = account.process_bar(symbol, row["Open"], row["High"], row["Low"],
                                    timestamp=stamp_text, fee_rate=fee_rate)
        if exits:
            closed.extend(exits)
            closed_symbols.add(symbol)
        last_seen[symbol] = stamp_text
        processed.append({"symbol": symbol, "timestamp": stamp_text})
    account.last_processed_bar = last_seen

    # Manage surviving positions at completed-bar close; stop changes apply to the next bar.
    management_marks = {symbol: float(frame["Close"].iloc[-1])
                        for symbol, frame in frames.items() if not frame.empty}
    atr_by_symbol = {}
    for symbol, frame in frames.items():
        if not frame.empty and {"High", "Low", "Close"}.issubset(frame.columns):
            prev_close = frame["Close"].shift(1)
            tr = pd.concat([(frame["High"] - frame["Low"]).abs(),
                            (frame["High"] - prev_close).abs(),
                            (frame["Low"] - prev_close).abs()], axis=1).max(axis=1)
            value = tr.rolling(14, min_periods=14).mean().iloc[-1]
            if pd.notna(value) and float(value) > 0:
                atr_by_symbol[symbol] = float(value)
    management = manage_open_positions(
        account, management_marks, atr_by_symbol,
        fee_rate=fee_rate,
        break_even_r=management_break_even_r,
        partial_take_r=management_partial_take_r,
        partial_fraction=management_partial_fraction,
        trailing_atr=management_trailing_atr,
        timestamp=max((pd.Timestamp(f.index[-1]).isoformat() for f in frames.values()
                       if not f.empty), default=None))

    equity_prices = {symbol: float(frame["Close"].iloc[-1])
                     for symbol, frame in frames.items() if not frame.empty}
    equity = account.mark_to_market(equity_prices) if account.positions else account.cash
    close_prices = pd.DataFrame({s: f["Close"].squeeze() for s, f in frames.items()
                                 if isinstance(f, pd.DataFrame) and not f.empty}).dropna(how="any")
    report = build_regime_aware_portfolio(
        frames, max(equity, 1.0), risk_per_trade_pct, max_leverage, limits,
        rr, atr_mult, close_prices=close_prices,
        confirmation_bars=confirmation_bars)
    eligible = ([x for x in report["allocations"] if x["symbol"] not in closed_symbols]
                if allow_new_entries else [])
    opened = open_allocations_in_paper(
        account, eligible, limits, equity=max(equity, 1.0),
        realized_daily_pnl=account.realized_pnl(), close_prices=close_prices,
        fee_rate=fee_rate)
    return {"processed_bars": processed, "closed": closed, "opened": opened,
            "report": report, "equity": account.mark_to_market(equity_prices)
            if account.positions else account.cash,
            "execution": "paper_only_no_exchange_orders",
            "new_entries_allowed": bool(allow_new_entries)}
