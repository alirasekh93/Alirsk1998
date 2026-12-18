"""Market-data quality checks. Warnings are explicit; no silent candle repair."""
from __future__ import annotations
from datetime import timedelta
import math
import pandas as pd

_TIMEFRAME = {
    '1m': '1min', '3m': '3min', '5m': '5min', '15m': '15min',
    '30m': '30min', '1h': '1h', '2h': '2h', '4h': '4h',
    '6h': '6h', '8h': '8h', '12h': '12h', '1d': '1D', '1w': '7D'
}


def inspect_ohlcv(frame: pd.DataFrame, timeframe: str | None = None,
                  max_age: str | timedelta | None = None, now=None) -> dict:
    """Return quality findings without changing the supplied data.

    `max_age` is optional because exchange candles may still be forming. The
    caller should choose a threshold appropriate to the market/session.
    """
    errors, warnings = [], []
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return {'valid': False, 'errors': ['داده کندل خالی است.'], 'warnings': [],
                'rows': 0, 'duplicate_timestamps': 0, 'missing_candles': None,
                'last_timestamp': None, 'age_seconds': None}
    d = frame.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.columns = [str(c).strip().title() for c in d.columns]
    required = ['Open', 'High', 'Low', 'Close']
    missing = [c for c in required if c not in d.columns]
    if missing:
        return {'valid': False, 'errors': [f'ستون‌های ضروری موجود نیستند: {missing}'],
                'warnings': [], 'rows': len(d), 'duplicate_timestamps': 0,
                'missing_candles': None, 'last_timestamp': None, 'age_seconds': None}
    try:
        idx = pd.to_datetime(d.index, utc=True, errors='coerce')
        if idx.isna().any():
            errors.append('یک یا چند timestamp نامعتبر است.')
        valid_idx = idx[~idx.isna()]
        duplicates = int(valid_idx.duplicated().sum())
        if duplicates:
            warnings.append(f'{duplicates} timestamp تکراری وجود دارد؛ پیش از تحلیل باید بررسی شود.')
        if not valid_idx.is_monotonic_increasing:
            warnings.append('ترتیب زمانی کندل‌ها صعودی نیست.')
        d.index = idx
    except Exception:
        errors.append('اندیس زمانی قابل تبدیل به تاریخ نیست.')
        duplicates = 0
    for col in required + (['Volume'] if 'Volume' in d else []):
        d[col] = pd.to_numeric(d[col], errors='coerce')
        if d[col].isna().any():
            errors.append(f'مقادیر خالی یا غیرعددی در ستون {col} وجود دارد.')
        if not d[col].dropna().map(math.isfinite).all():
            errors.append(f'مقدار نامتناهی در ستون {col} وجود دارد.')
    numeric = d[required].apply(pd.to_numeric, errors='coerce')
    if (numeric <= 0).any().any():
        errors.append('قیمت‌های OHLC باید مثبت باشند.')
    bad_range = (numeric['High'] < numeric[['Open', 'Close', 'Low']].max(axis=1)) | (numeric['Low'] > numeric[['Open', 'Close', 'High']].min(axis=1))
    if bad_range.any():
        errors.append(f'{int(bad_range.sum())} کندل دارای سقف/کف ناسازگار است.')
    if 'Volume' in d and (pd.to_numeric(d['Volume'], errors='coerce').dropna() < 0).any():
        errors.append('حجم معاملات نمی‌تواند منفی باشد.')
    missing_candles = None
    valid_times = pd.DatetimeIndex(d.index.dropna()).sort_values().drop_duplicates()
    expected = _TIMEFRAME.get(str(timeframe)) if timeframe else None
    if len(valid_times) >= 3:
        diffs = pd.Series(valid_times[1:] - valid_times[:-1])
        base = pd.Timedelta(expected) if expected else diffs.median()
        if base > pd.Timedelta(0):
            gaps = diffs[diffs > base * 1.5]
            if len(gaps):
                missing_candles = int(sum(max(0, round(gap / base) - 1) for gap in gaps))
                warnings.append(f'حدود {missing_candles} کندل احتمالا در فاصله‌های زمانی جا افتاده است.')
    last_ts, age_seconds = None, None
    if len(valid_times):
        last = valid_times[-1]
        last_ts = last.isoformat()
        current = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
        if current.tzinfo is None:
            current = current.tz_localize('UTC')
        else:
            current = current.tz_convert('UTC')
        age_seconds = max(0.0, (current - last).total_seconds())
        if max_age is not None and age_seconds > pd.Timedelta(max_age).total_seconds():
            warnings.append(f'آخرین کندل قدیمی است: {age_seconds / 60:.1f} دقیقه قبل.')
    return {'valid': not errors, 'errors': errors, 'warnings': warnings,
            'rows': len(d), 'duplicate_timestamps': duplicates,
            'missing_candles': missing_candles, 'last_timestamp': last_ts,
            'age_seconds': age_seconds}
