"""Educational isolated-margin estimates using explicitly supplied contract tiers.

This module is deliberately separate from the paper execution engine. It does not
claim to reproduce any exchange's liquidation engine or maintenance-margin rules.
"""
from __future__ import annotations
import math


def _positive(value, name, *, allow_zero=False):
    value = float(value)
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
    return value


def select_maintenance_tier(notional: float, tiers: list[dict]) -> dict:
    """Select the first tier whose max_notional covers notional.

    Each tier: {max_notional, maintenance_margin_rate, maintenance_amount?}.
    Tiers must be ascending, non-overlapping upper bounds; final bound may be None.
    """
    notional = _positive(notional, "notional")
    if not isinstance(tiers, list) or not tiers:
        raise ValueError("At least one maintenance tier is required")
    previous = 0.0
    normalized = []
    for raw in tiers:
        if not isinstance(raw, dict):
            raise ValueError("Each maintenance tier must be an object")
        rate = _positive(raw.get("maintenance_margin_rate"), "maintenance_margin_rate", allow_zero=True)
        if rate >= 1:
            raise ValueError("maintenance_margin_rate must be below 1")
        cap = raw.get("max_notional")
        cap = None if cap is None else _positive(cap, "max_notional")
        amount = _positive(raw.get("maintenance_amount", 0), "maintenance_amount", allow_zero=True)
        if cap is not None and cap <= previous:
            raise ValueError("Tier max_notional values must be strictly increasing")
        normalized.append({"max_notional": cap, "maintenance_margin_rate": rate,
                           "maintenance_amount": amount})
        if cap is not None:
            previous = cap
        elif raw is not tiers[-1]:
            raise ValueError("Only the final tier may have an unlimited cap")
    for tier in normalized:
        if tier["max_notional"] is None or notional <= tier["max_notional"]:
            return dict(tier)
    raise ValueError("Position notional exceeds the highest maintenance tier")


def estimate_tiered_isolated_liquidation(entry: float, side: str, qty: float,
                                          leverage: float, tiers: list[dict],
                                          *, close_fee_rate: float = 0.0006,
                                          funding_paid: float = 0.0) -> dict:
    """Estimate liquidation for a linear, quote-settled isolated position.

    Uses the tier selected by entry notional as an approximation. funding_paid is
    positive when paid by the trader and negative when received. Fees and funding
    are reserves in the equation; exchange-specific formulas can differ.
    """
    entry = _positive(entry, "entry")
    qty = _positive(qty, "qty")
    leverage = _positive(leverage, "leverage")
    if side not in ("LONG", "SHORT"):
        raise ValueError("side must be LONG or SHORT")
    if leverage < 1 or leverage > 125:
        raise ValueError("leverage must be between 1 and 125")
    fee = _positive(close_fee_rate, "close_fee_rate", allow_zero=True)
    if fee >= 0.05:
        raise ValueError("close_fee_rate must be below 5%")
    funding_paid = float(funding_paid)
    if not math.isfinite(funding_paid):
        raise ValueError("funding_paid must be finite")
    notional = entry * qty
    tier = select_maintenance_tier(notional, tiers)
    mmr = tier["maintenance_margin_rate"]
    maint_amount = tier["maintenance_amount"]
    isolated_margin = notional / leverage
    if side == "LONG":
        numerator = notional - isolated_margin + funding_paid + maint_amount
        denominator = qty * (1 - mmr - fee)
    else:
        numerator = notional + isolated_margin - funding_paid - maint_amount
        denominator = qty * (1 + mmr + fee)
    if numerator <= 0 or denominator <= 0:
        raise ValueError("Inputs leave no positive liquidation-price solution")
    price = numerator / denominator
    if side == "LONG" and price >= entry:
        raise ValueError("Estimated LONG liquidation price is not below entry")
    if side == "SHORT" and price <= entry:
        raise ValueError("Estimated SHORT liquidation price is not above entry")
    return {"estimated_liquidation_price": price, "side": side,
            "entry_notional": notional, "isolated_margin": isolated_margin,
            "maintenance_margin_rate": mmr, "maintenance_amount": maint_amount,
            "close_fee_rate": fee, "funding_paid": funding_paid,
            "tier_selection_basis": "entry_notional_approximation",
            "model": "linear_quote_settled_isolated_educational_estimate",
            "exchange_verified": False}
