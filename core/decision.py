"""Transparent multi-check signal gate. It never places orders."""
from __future__ import annotations


def evaluate_signal(signal: dict, *, quality: dict | None = None,
                    mtf: dict | None = None, volume_ratio: float | None = None,
                    max_atr_pct: float = 5.0) -> dict:
    """Return a conservative decision and auditable checks.

    CONFIRMED means the configured research filters agree, not that a trade is
    profitable or safe. Missing required evidence results in WAIT/REVIEW.
    """
    side = signal.get("signal", "WAIT")
    checks: list[dict] = []

    def add(name: str, passed: bool | None, detail: str):
        checks.append({"check": name, "passed": passed, "detail": detail})

    if side not in ("LONG", "SHORT"):
        add("Primary setup", False, "شرایط اولیه ورود برقرار نیست؛ انتظار")
        return {"decision": "WAIT", "score": 0, "checks": checks,
                "reasons": ["سیگنال اولیه جهت‌دار نیست."], "execution": "DISABLED"}

    add("Primary setup", True, f"سیگنال پایه {side}")

    quality_ok = bool(quality and quality.get("valid", False))
    quality_warnings = (quality or {}).get("warnings", [])
    severe_markers = ("قدیمی است", "تکراری", "جا افتاده", "ترتیب زمانی")
    quality_clean = quality_ok and not any(any(m in w for m in severe_markers) for w in quality_warnings)
    add("Data quality", quality_clean,
        "داده معتبر و بدون هشدار بحرانی" if quality_clean else
        "گزارش کیفیت داده موجود نیست، نامعتبر است یا هشدار مهم دارد")

    mtf_side = (mtf or {}).get("consensus")
    mtf_ok = mtf_side == side
    add("Multi-timeframe", mtf_ok,
        f"اجماع تایم‌فریم‌ها: {mtf_side or 'نامشخص'}؛ جهت لازم: {side}")

    rsi = float(signal.get("rsi", 50))
    rsi_ok = 50 < rsi <= 70 if side == "LONG" else 30 <= rsi < 50
    add("Momentum", rsi_ok, f"RSI={rsi:.1f}")

    atr, entry = float(signal.get("atr", 0)), float(signal.get("entry", 0))
    atr_pct = (atr / entry * 100) if entry > 0 else float("inf")
    volatility_ok = 0 < atr_pct <= max_atr_pct
    add("Volatility", volatility_ok, f"ATR/price={atr_pct:.2f}% (حداکثر {max_atr_pct:.1f}%)")

    if volume_ratio is None:
        volume_ok = None
        add("Volume", None, "داده حجم کافی نیست؛ این فیلتر قابل ارزیابی نبود")
    else:
        volume_ok = volume_ratio >= 0.8
        add("Volume", volume_ok, f"حجم نسبت به میانگین ۲۰ کندل: {volume_ratio:.2f}x")

    hard_passes = sum(c["passed"] is True for c in checks)
    hard_failures = [c["check"] for c in checks if c["passed"] is False]
    unknowns = [c["check"] for c in checks if c["passed"] is None]
    decision = "CONFIRMED" if not hard_failures and not unknowns else "WAIT"
    reasons = []
    if hard_failures:
        reasons.append("فیلترهای ردشده: " + "، ".join(hard_failures))
    if unknowns:
        reasons.append("فیلترهای فاقد داده: " + "، ".join(unknowns))
    if decision == "CONFIRMED":
        reasons.append("تمام فیلترهای اجباری هم‌جهت‌اند؛ این تأیید پژوهشی تضمین سود نیست.")
    return {"decision": decision, "score": round(hard_passes / len(checks) * 100),
            "checks": checks, "reasons": reasons, "execution": "DISABLED"}
