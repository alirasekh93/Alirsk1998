"""Daily, auditable summaries for the local Paper account."""
from __future__ import annotations
from datetime import date, datetime, timezone
import pandas as pd


def daily_paper_report(account, day: date | str | None = None, mark_prices: dict | None = None) -> dict:
    if day is None:
        day = datetime.now(timezone.utc).date()
    elif isinstance(day, str):
        day = date.fromisoformat(day)
    events = [e for e in account.history if str(e.get('timestamp', '')).startswith(day.isoformat())]
    closes = [e for e in events if e.get('event') == 'CLOSE']
    wins = [e for e in closes if float(e.get('net_pnl', 0)) > 0]
    losses = [e for e in closes if float(e.get('net_pnl', 0)) < 0]
    exit_events = [e for e in events if e.get('event') in ('CLOSE', 'PARTIAL_CLOSE')]
    realized = sum(float(e.get('net_pnl', 0)) for e in exit_events)
    fees = sum(float(e.get('fees', 0)) for e in exit_events)
    equity = account.mark_to_market(mark_prices) if account.positions and mark_prices else account.cash
    return {
        'date_utc': day.isoformat(), 'events': len(events), 'opened': sum(e.get('event') == 'OPEN' for e in events),
        'closed': len(closes), 'partial_closes': sum(e.get('event') == 'PARTIAL_CLOSE' for e in events), 'wins': len(wins), 'losses': len(losses),
        'win_rate_pct': (len(wins) / len(closes) * 100) if closes else None,
        'realized_net_pnl': realized, 'fees_on_closed_trades': fees,
        'cash': float(account.cash), 'equity': (float(equity) if (not account.positions or mark_prices) else None),
        'open_positions': len(account.positions),
    }


def history_frame(account) -> pd.DataFrame:
    return pd.DataFrame(account.history)
