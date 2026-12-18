"""Persistent Paper Trading circuit breakers. These controls block entries only;
existing Paper positions continue to be monitored for stop/target exits.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import math


def evaluate_risk_guard(account, *, equity: float, realized_daily_pnl: float,
                        max_daily_loss_pct: float = 3.0,
                        max_drawdown_pct: float = 10.0,
                        max_consecutive_losses: int = 4,
                        emergency_stop_file: str | None = None) -> dict:
    equity = float(equity)
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError('equity must be finite and positive')
    for name, value in [('max_daily_loss_pct', max_daily_loss_pct),
                        ('max_drawdown_pct', max_drawdown_pct)]:
        if not math.isfinite(float(value)) or float(value) <= 0 or float(value) > 100:
            raise ValueError(f'{name} must be in (0, 100]')
    if isinstance(max_consecutive_losses, bool) or int(max_consecutive_losses) < 1:
        raise ValueError('max_consecutive_losses must be at least 1')

    peak = float(getattr(account, 'risk_peak_equity', account.starting_cash))
    if not math.isfinite(peak) or peak <= 0:
        peak = float(account.starting_cash)
    peak = max(peak, equity)
    account.risk_peak_equity = peak
    drawdown_pct = max(0.0, (peak - equity) / peak * 100.0)
    daily_loss_pct = max(0.0, -float(realized_daily_pnl) / equity * 100.0)

    closes = [e for e in account.history if e.get('event') == 'CLOSE']
    streak = 0
    for event in reversed(closes):
        pnl = float(event.get('net_pnl', 0.0))
        if pnl < 0:
            streak += 1
        elif pnl > 0:
            break
        else:
            break

    manual_stop = bool(emergency_stop_file and Path(emergency_stop_file).exists())
    reasons = []
    if daily_loss_pct >= float(max_daily_loss_pct):
        reasons.append('daily_loss_limit_reached')
    if drawdown_pct >= float(max_drawdown_pct):
        reasons.append('maximum_drawdown_reached')
    if streak >= int(max_consecutive_losses):
        reasons.append('consecutive_loss_limit_reached')
    if manual_stop:
        reasons.append('emergency_stop_file_present')
    return {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'allow_new_entries': not reasons,
        'reasons': reasons,
        'equity': equity,
        'peak_equity': peak,
        'drawdown_pct': drawdown_pct,
        'daily_realized_loss_pct': daily_loss_pct,
        'consecutive_losses': streak,
        'manual_stop_active': manual_stop,
        'existing_positions_still_managed': True,
    }
