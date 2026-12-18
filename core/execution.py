"""Local paper execution gateway with idempotent order intents.

This module deliberately has no exchange credentials, network client, or live-order path.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import math


@dataclass(frozen=True)
class OrderIntent:
    symbol: str
    side: str
    quantity: float
    order_type: str = "MARKET"
    limit_price: float | None = None
    client_order_id: str = ""

    def validate(self):
        if not self.symbol.strip() or self.side not in ("BUY", "SELL"):
            raise ValueError("Invalid order symbol or side")
        if not math.isfinite(float(self.quantity)) or self.quantity <= 0:
            raise ValueError("Order quantity must be finite and positive")
        if self.order_type not in ("MARKET", "LIMIT"):
            raise ValueError("Only MARKET and LIMIT paper orders are supported")
        if self.order_type == "LIMIT" and (self.limit_price is None or
            not math.isfinite(float(self.limit_price)) or self.limit_price <= 0):
            raise ValueError("Limit orders require a positive finite limit price")


class PaperExecutionGateway:
    """Deterministic local fill simulator; it never submits exchange orders."""
    def __init__(self, account, fee_rate=0.0006, slippage_bps=2.0):
        self.account = account
        self.fee_rate = float(fee_rate)
        self.slippage_bps = float(slippage_bps)
        if not 0 <= self.fee_rate < 0.05 or not 0 <= self.slippage_bps <= 500:
            raise ValueError("Invalid paper execution costs")
        if not hasattr(account, "order_ledger"):
            account.order_ledger = {}

    def submit(self, intent: OrderIntent, mark_price: float):
        intent.validate()
        mark = float(mark_price)
        if not math.isfinite(mark) or mark <= 0:
            raise ValueError("Mark price must be finite and positive")
        payload = asdict(intent)
        stable = intent.client_order_id or hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
        if stable in self.account.order_ledger:
            return dict(self.account.order_ledger[stable])
        slip = self.slippage_bps / 10000
        fill = mark * (1 + slip if intent.side == "BUY" else 1 - slip)
        if intent.order_type == "LIMIT":
            # Conservative: fill only if market has crossed the limit.
            crossed = (intent.side == "BUY" and mark <= float(intent.limit_price)) or (
                intent.side == "SELL" and mark >= float(intent.limit_price))
            if not crossed:
                result = {"client_order_id": stable, "status": "OPEN",
                          "execution": "paper_only_no_exchange_orders"}
                self.account.order_ledger[stable] = result
                return dict(result)
            fill = float(intent.limit_price)
        result = {"client_order_id": stable, "status": "FILLED",
                  "symbol": intent.symbol, "side": intent.side,
                  "quantity": float(intent.quantity), "average_fill_price": fill,
                  "fee_estimate": fill * float(intent.quantity) * self.fee_rate,
                  "filled_at": datetime.now(timezone.utc).isoformat(),
                  "execution": "paper_only_no_exchange_orders"}
        self.account.order_ledger[stable] = result
        self.account.history.append({"event": "PAPER_ORDER", **result})
        return dict(result)
