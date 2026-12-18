import pytest
from core.futures_margin import select_maintenance_tier, estimate_tiered_isolated_liquidation

TIERS = [
    {"max_notional": 10_000, "maintenance_margin_rate": 0.004, "maintenance_amount": 0},
    {"max_notional": 50_000, "maintenance_margin_rate": 0.01, "maintenance_amount": 60},
    {"max_notional": None, "maintenance_margin_rate": 0.025, "maintenance_amount": 810},
]


def test_tier_selection_uses_first_covering_notional():
    assert select_maintenance_tier(10_000, TIERS)["maintenance_margin_rate"] == 0.004
    assert select_maintenance_tier(10_001, TIERS)["maintenance_margin_rate"] == 0.01
    assert select_maintenance_tier(100_000, TIERS)["maintenance_amount"] == 810


def test_tiered_liquidation_accounts_for_fees_and_funding_both_sides():
    long = estimate_tiered_isolated_liquidation(100, "LONG", 2, 10, TIERS)
    short = estimate_tiered_isolated_liquidation(100, "SHORT", 2, 10, TIERS)
    assert 0 < long["estimated_liquidation_price"] < 100
    assert short["estimated_liquidation_price"] > 100
    assert long["exchange_verified"] is False
    paid = estimate_tiered_isolated_liquidation(100, "LONG", 2, 10, TIERS, funding_paid=5)
    received = estimate_tiered_isolated_liquidation(100, "LONG", 2, 10, TIERS, funding_paid=-5)
    assert paid["estimated_liquidation_price"] > long["estimated_liquidation_price"]
    assert received["estimated_liquidation_price"] < long["estimated_liquidation_price"]


def test_higher_maintenance_tier_moves_liquidation_closer():
    low = estimate_tiered_isolated_liquidation(100, "LONG", 50, 10, TIERS)
    high = estimate_tiered_isolated_liquidation(100, "LONG", 600, 10, TIERS)
    assert high["estimated_liquidation_price"] > low["estimated_liquidation_price"]


@pytest.mark.parametrize("bad", [[], [{"max_notional": 100, "maintenance_margin_rate": 1.1}],
                                   [{"max_notional": 100, "maintenance_margin_rate": .01},
                                    {"max_notional": 90, "maintenance_margin_rate": .02}]])
def test_invalid_tiers_rejected(bad):
    with pytest.raises(ValueError):
        select_maintenance_tier(50, bad)


def test_rejects_invalid_side_and_funding():
    with pytest.raises(ValueError):
        estimate_tiered_isolated_liquidation(100, "BUY", 1, 5, TIERS)
    with pytest.raises(ValueError):
        estimate_tiered_isolated_liquidation(100, "LONG", 1, 5, TIERS, funding_paid=float("nan"))
