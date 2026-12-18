"""Exchange-independent OHLCV ingestion and cross-source quality checks.

CSV is deliberately supported as a first-class source: analysis/backtests do not
require an exchange account or a live exchange connection.
"""
from __future__ import annotations
import io
from typing import Mapping
import numpy as np
import pandas as pd

REQUIRED = ("Open", "High", "Low", "Close", "Volume")
ALIASES = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
           "timestamp": "timestamp", "time": "timestamp", "date": "timestamp", "datetime": "timestamp"}


def normalize_ohlcv_frame(frame: pd.DataFrame, *, timestamp_col: str | None = None) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("فایل داده خالی است یا قالب آن معتبر نیست.")
    df = frame.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rename = {c: ALIASES[c.strip().lower()] for c in df.columns if c.strip().lower() in ALIASES}
    df = df.rename(columns=rename)
    if timestamp_col:
        if timestamp_col not in df.columns:
            raise ValueError(f"ستون زمان {timestamp_col} پیدا نشد.")
        df = df.rename(columns={timestamp_col: "timestamp"})
    if "timestamp" in df.columns:
        raw = df.pop("timestamp")
        if pd.api.types.is_numeric_dtype(raw):
            vals = pd.to_numeric(raw, errors="coerce")
            median = vals.dropna().abs().median() if vals.notna().any() else 0
            unit = "ms" if median > 1e11 else "s"
            idx = pd.to_datetime(vals, unit=unit, utc=True, errors="coerce")
        else:
            idx = pd.to_datetime(raw, utc=True, errors="coerce")
        df.index = pd.DatetimeIndex(idx, name="timestamp")
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("ستون timestamp یا تاریخ باید وجود داشته باشد.")
    else:
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df.index.name = "timestamp"
    df.columns = [str(c).strip().title() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("ستون‌های ضروری موجود نیستند: " + ", ".join(missing))
    df = df.loc[:, list(REQUIRED)]
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[~df.index.isna()].sort_index()
    if df.index.has_duplicates:
        raise ValueError("timestamp تکراری وجود دارد؛ ابتدا داده را اصلاح کن.")
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError("مقادیر خالی یا غیرعددی در OHLCV وجود دارد.")
    if not np.isfinite(df[list(REQUIRED)].to_numpy(dtype=float)).all():
        raise ValueError("مقادیر نامتناهی در OHLCV وجود دارد.")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any() or (df["Volume"] < 0).any():
        raise ValueError("قیمت‌ها باید مثبت و حجم نباید منفی باشد.")
    invalid = (df.High < df[["Open", "Close", "Low"]].max(axis=1)) | (df.Low > df[["Open", "Close", "High"]].min(axis=1))
    if invalid.any():
        raise ValueError(f"ساختار OHLC نامعتبر است؛ تعداد ردیف‌های معیوب: {int(invalid.sum())}")
    return df


def load_ohlcv_csv(source) -> pd.DataFrame:
    """Load from uploaded bytes, file-like object, or filesystem path."""
    try:
        if isinstance(source, (bytes, bytearray)):
            raw = io.BytesIO(source)
        else:
            raw = source
        frame = pd.read_csv(raw)
    except Exception as exc:
        raise ValueError(f"خواندن CSV ناموفق بود: {exc}") from exc
    return normalize_ohlcv_frame(frame)


def compare_ohlcv_sources(sources: Mapping[str, pd.DataFrame], *, price_tolerance_pct: float = 0.5) -> dict:
    """Compare source coverage/freshness and aligned close-price dispersion.

    Does not blend prices: exchange-specific candles must remain identifiable.
    """
    if not sources:
        raise ValueError("حداقل یک منبع داده لازم است.")
    if not np.isfinite(price_tolerance_pct) or price_tolerance_pct < 0:
        raise ValueError("آستانه اختلاف قیمت نامعتبر است.")
    normalized = {str(k): normalize_ohlcv_frame(v) for k, v in sources.items()}
    stats = {}
    for name, df in normalized.items():
        stats[name] = {"rows": len(df), "first_timestamp": df.index.min().isoformat(),
                       "last_timestamp": df.index.max().isoformat(), "last_close": float(df.Close.iloc[-1])}
    if len(normalized) < 2:
        return {"sources": stats, "aligned_rows": 0, "max_close_spread_pct": None,
                "within_tolerance": None, "warning": "برای مقایسه اختلاف قیمت حداقل دو منبع لازم است."}
    closes = pd.concat({k: v.Close.rename(k) for k, v in normalized.items()}, axis=1, join="inner").dropna()
    spread = ((closes.max(axis=1) - closes.min(axis=1)) / closes.mean(axis=1) * 100) if not closes.empty else pd.Series(dtype=float)
    maximum = float(spread.max()) if not spread.empty else None
    return {"sources": stats, "aligned_rows": len(closes), "max_close_spread_pct": maximum,
            "within_tolerance": bool(maximum is not None and maximum <= price_tolerance_pct),
            "tolerance_pct": float(price_tolerance_pct),
            "warning": None if not closes.empty else "بین منابع، timestamp مشترک کافی وجود ندارد."}
