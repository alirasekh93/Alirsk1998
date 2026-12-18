"""Generic public CCXT market metadata and funding history; no private API calls."""
from __future__ import annotations
import math
from decimal import Decimal, ROUND_DOWN
from typing import Any
from .data import _public_exchange, resolve_market_symbol


def _positive_finite(name: str, value: float, allow_zero: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
    return value


def quantize_down(value: float, step: float) -> float:
    value = _positive_finite("value", value); step = _positive_finite("step", step)
    units = (Decimal(str(value)) / Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN)
    return float(units * Decimal(str(step)))


def validate_order_constraints(quantity: float, price: float, *, amount_step: float | None = None,
                                price_tick: float | None = None, min_amount: float = 0.0,
                                max_amount: float | None = None, min_cost: float = 0.0,
                                max_cost: float | None = None) -> dict:
    q = _positive_finite("quantity", quantity); p = _positive_finite("price", price)
    if amount_step is not None: q = quantize_down(q, amount_step)
    if price_tick is not None: p = quantize_down(p, price_tick)
    min_amount = _positive_finite("min_amount", min_amount, allow_zero=True)
    min_cost = _positive_finite("min_cost", min_cost, allow_zero=True)
    if max_amount is not None: max_amount = _positive_finite("max_amount", max_amount)
    if max_cost is not None: max_cost = _positive_finite("max_cost", max_cost)
    cost = q * p; reasons = []
    if q <= 0 or q < min_amount: reasons.append("quantity_below_minimum")
    if max_amount is not None and q > max_amount: reasons.append("quantity_above_maximum")
    if cost < min_cost: reasons.append("notional_below_minimum")
    if max_cost is not None and cost > max_cost: reasons.append("notional_above_maximum")
    return {"valid": not reasons, "quantity": q, "price": p, "notional": cost, "reasons": reasons}


def fetch_funding_history(exchange_id: str, symbol: str, since: int | None = None,
                          limit: int = 1000, market_type: str = "future", client=None) -> list[dict[str, Any]]:
    if not isinstance(symbol, str) or not symbol.strip(): raise ValueError("A CCXT market symbol is required")
    if isinstance(limit, bool) or int(limit) != limit or not 1 <= int(limit) <= 5000:
        raise ValueError("limit must be an integer from 1 to 5000")
    exchange = client or _public_exchange(exchange_id, market_type)
    market_symbol = resolve_market_symbol(exchange, symbol.strip(), market_type)
    market = exchange.market(market_symbol)
    if not (market.get("swap") or market.get("future")):
        raise ValueError("Funding history is available for derivative markets only")
    events = {}; remaining = int(limit); cursor = since; calls = 0
    try:
        while remaining > 0 and calls < 10:
            batch_limit = min(1000, remaining)
            batch = exchange.fetch_funding_rate_history(market_symbol, since=cursor, limit=batch_limit)
            if not batch: break
            for item in batch:
                ts = item.get("timestamp"); rate = item.get("fundingRate")
                if ts is None or rate is None: continue
                info = item.get("info") or {}; mark = item.get("markPrice", info.get("markPrice"))
                events[int(ts)] = {"timestamp": int(ts), "funding_rate": float(rate),
                                   "mark_price": float(mark) if mark not in (None, "") else None,
                                   "symbol": market_symbol, "exchange": exchange_id}
            calls += 1; remaining -= len(batch)
            newest = max(int(x.get("timestamp") or 0) for x in batch)
            if len(batch) < batch_limit or cursor is None or newest <= cursor: break
            cursor = newest + 1
        return [events[k] for k in sorted(events)]
    except Exception as exc:
        raise RuntimeError(f"دریافت تاریخچه فاندینگ از {exchange_id} ناموفق بود: {exc}") from exc


def fetch_contract_specs(exchange_id: str, symbol: str, market_type: str = "future", client=None) -> dict[str, Any]:
    exchange = client or _public_exchange(exchange_id, market_type)
    market_symbol = resolve_market_symbol(exchange, symbol, market_type)
    market = exchange.market(market_symbol)
    if not (market.get("swap") or market.get("future")):
        raise ValueError("Only derivative contract specifications are supported")
    limits = market.get("limits") or {}; amount = limits.get("amount") or {}; cost = limits.get("cost") or {}
    precision = market.get("precision") or {}
    return {"exchange": exchange_id, "symbol": market_symbol, "base": market.get("base"),
            "quote": market.get("quote"), "settle": market.get("settle"),
            "contract_size": market.get("contractSize"), "linear": market.get("linear"),
            "inverse": market.get("inverse"), "amount_precision": precision.get("amount"),
            "price_precision": precision.get("price"), "min_amount": amount.get("min"),
            "max_amount": amount.get("max"), "min_notional": cost.get("min"),
            "max_notional": cost.get("max"), "maker_fee": market.get("maker"),
            "taker_fee": market.get("taker"),
            "maintenance_margin_tiers": None,
            "maintenance_margin_note": "اطلاعات پلکانی مارجین از این متادیتای عمومی CCXT تضمین نمی‌شود؛ باید از مستندات رسمی همان بازار جداگانه اعتبارسنجی شود."}
