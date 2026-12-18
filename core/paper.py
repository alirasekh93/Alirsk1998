"""Local paper account with timestamped fills and conservative OHLC stop/target handling.

No exchange orders, private API keys, or persistent external storage are used.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone, date
import math


def _utc_timestamp(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if not isinstance(value, datetime):
        raise ValueError('Timestamp must be a datetime or ISO-8601 string')
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class PaperAccount:
    starting_cash: float = 10000.0
    cash: float = 10000.0
    positions: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.starting_cash = float(self.starting_cash)
        self.cash = float(self.cash)
        if not math.isfinite(self.starting_cash) or self.starting_cash <= 0:
            raise ValueError('Starting cash must be finite and positive')
        if self.cash == 10000.0 and self.starting_cash != 10000.0:
            self.cash = self.starting_cash
        if not math.isfinite(self.cash) or self.cash < 0:
            raise ValueError('Cash must be finite and non-negative')

    def mark_to_market(self, prices):
        unreal = 0.0
        for p in self.positions:
            if p['symbol'] not in prices:
                raise ValueError(f"Missing mark price for {p['symbol']}")
            px = float(prices[p['symbol']])
            if not math.isfinite(px) or px <= 0:
                raise ValueError('Mark prices must be finite and positive')
            direction = 1 if p['side'] == 'LONG' else -1
            unreal += (px - p['entry']) * p['qty'] * direction
        return self.cash + unreal

    def realized_pnl(self, day=None):
        """Net realized PnL for a UTC date; defaults to today's UTC date."""
        day = day or datetime.now(timezone.utc).date()
        if isinstance(day, str):
            day = date.fromisoformat(day)
        total = 0.0
        for event in self.history:
            if event.get('event') not in ('CLOSE', 'PARTIAL_CLOSE') or 'net_pnl' not in event:
                continue
            stamp = _utc_timestamp(event.get('timestamp'))
            if stamp.date() == day:
                total += float(event['net_pnl'])
        return total

    def open_position(self, symbol, side, entry, qty, stop, target,
                      fee_rate=0.0006, timestamp=None):
        if not str(symbol).strip() or side not in ('LONG', 'SHORT'):
            raise ValueError('Invalid paper position identity or side')
        entry, qty, stop, target, fee_rate = map(float, (entry, qty, stop, target, fee_rate))
        values = (entry, qty, stop, target, fee_rate)
        if not all(math.isfinite(x) for x in values):
            raise ValueError('Position values must be finite')
        if min(entry, qty, stop, target) <= 0 or not 0 <= fee_rate < 0.05:
            raise ValueError('Invalid price, quantity, or fee')
        if (side == 'LONG' and not stop < entry < target) or (side == 'SHORT' and not target < entry < stop):
            raise ValueError('Stop and target must be on the correct sides of entry')
        fee = entry * qty * fee_rate
        if fee > self.cash:
            raise ValueError('Insufficient cash for entry fee')
        stamp = _utc_timestamp(timestamp).isoformat()
        position = {'id': max([x.get('id', 0) for x in self.history] + [0]) + 1,
                    'symbol': str(symbol).strip(), 'side': side,
                    'entry': entry, 'qty': qty, 'stop': stop,
                    'target': target, 'entry_fee': fee, 'opened_at': stamp}
        self.cash -= fee
        self.positions.append(position)
        self.history.append({'event': 'OPEN', **position, 'timestamp': stamp})
        return position

    def close_position(self, position_id, exit_price, fee_rate=0.0006,
                       reason='MANUAL', timestamp=None):
        exit_price, fee_rate = float(exit_price), float(fee_rate)
        if not math.isfinite(exit_price) or exit_price <= 0 or not math.isfinite(fee_rate) or not 0 <= fee_rate < 0.05:
            raise ValueError('Invalid exit price or fee')
        match = next((p for p in self.positions if p['id'] == position_id), None)
        if match is None:
            raise ValueError('Paper position not found')
        stamp = _utc_timestamp(timestamp).isoformat()
        direction = 1 if match['side'] == 'LONG' else -1
        gross = (exit_price - match['entry']) * match['qty'] * direction
        exit_fee = exit_price * match['qty'] * fee_rate
        net = gross - match['entry_fee'] - exit_fee
        self.cash += gross - exit_fee
        self.positions.remove(match)
        record = {'event': 'CLOSE', 'id': match['id'], 'symbol': match['symbol'],
                  'side': match['side'], 'entry': match['entry'], 'exit': exit_price,
                  'qty': match['qty'], 'gross_pnl': gross,
                  'fees': match['entry_fee'] + exit_fee, 'net_pnl': net,
                  'reason': reason, 'opened_at': match['opened_at'], 'timestamp': stamp}
        self.history.append(record)
        return record


    def close_partial_position(self, position_id, qty, exit_price, fee_rate=0.0006,
                               reason='PARTIAL', timestamp=None):
        """Close part of a simulated position while preserving the remaining position."""
        qty, exit_price, fee_rate = float(qty), float(exit_price), float(fee_rate)
        if not all(math.isfinite(x) for x in (qty, exit_price, fee_rate)):
            raise ValueError('Partial close values must be finite')
        match = next((p for p in self.positions if p['id'] == position_id), None)
        if match is None:
            raise ValueError('Paper position not found')
        if qty <= 0 or qty >= float(match['qty']) or exit_price <= 0 or not 0 <= fee_rate < 0.05:
            raise ValueError('Partial quantity must be positive and smaller than open quantity')
        stamp = _utc_timestamp(timestamp).isoformat()
        original_qty = float(match['qty'])
        entry_fee_alloc = float(match['entry_fee']) * qty / original_qty
        direction = 1 if match['side'] == 'LONG' else -1
        gross = (exit_price - float(match['entry'])) * qty * direction
        exit_fee = exit_price * qty * fee_rate
        net = gross - entry_fee_alloc - exit_fee
        self.cash += gross - exit_fee
        match['qty'] = original_qty - qty
        match['entry_fee'] = float(match['entry_fee']) - entry_fee_alloc
        record = {'event': 'PARTIAL_CLOSE', 'id': match['id'], 'symbol': match['symbol'],
                  'side': match['side'], 'entry': match['entry'], 'exit': exit_price,
                  'qty': qty, 'remaining_qty': match['qty'], 'gross_pnl': gross,
                  'fees': entry_fee_alloc + exit_fee, 'net_pnl': net,
                  'reason': reason, 'opened_at': match['opened_at'], 'timestamp': stamp}
        self.history.append(record)
        return record

    def process_bar(self, symbol, open_price, high, low, timestamp=None, fee_rate=0.0006):
        """Apply one OHLC bar to matching positions; if stop and target both hit,
        assume stop first. Gaps through stops fill at the worse opening price.
        """
        op, hi, lo = map(float, (open_price, high, low))
        if not all(math.isfinite(x) and x > 0 for x in (op, hi, lo)) or hi < max(op, lo) or lo > min(op, hi):
            raise ValueError('Invalid OHLC bar')
        stamp = _utc_timestamp(timestamp)
        closed = []
        for p in list(self.positions):
            if p['symbol'] != symbol:
                continue
            if p['side'] == 'LONG':
                if op <= p['stop']:
                    exit_price, reason = op, 'STOP_GAP'
                elif lo <= p['stop'] and hi >= p['target']:
                    exit_price, reason = p['stop'], 'STOP_BOTH_HIT'
                elif lo <= p['stop']:
                    exit_price, reason = p['stop'], 'STOP'
                elif op >= p['target']:
                    exit_price, reason = p['target'], 'TARGET_GAP_CAPPED'
                elif hi >= p['target']:
                    exit_price, reason = p['target'], 'TARGET'
                else:
                    continue
            else:
                if op >= p['stop']:
                    exit_price, reason = op, 'STOP_GAP'
                elif hi >= p['stop'] and lo <= p['target']:
                    exit_price, reason = p['stop'], 'STOP_BOTH_HIT'
                elif hi >= p['stop']:
                    exit_price, reason = p['stop'], 'STOP'
                elif op <= p['target']:
                    exit_price, reason = p['target'], 'TARGET_GAP_CAPPED'
                elif lo <= p['target']:
                    exit_price, reason = p['target'], 'TARGET'
                else:
                    continue
            closed.append(self.close_position(p['id'], exit_price, fee_rate, reason, stamp))
        return closed
