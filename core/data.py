"""Public market data adapters. No private keys or order endpoints are used."""
import pandas as pd

SUPPORTED_PUBLIC_EXCHANGES = {
    "kraken": "Kraken",
    "coinbase": "Coinbase Exchange",
    "kucoin": "KuCoin",
    "okx": "OKX",
    "gateio": "Gate.io",
    "bitget": "Bitget",
    "bybit": "Bybit",
    "toobit": "Toobit",
}


def _public_exchange(exchange_id: str, market_type: str = "spot"):
    if exchange_id not in SUPPORTED_PUBLIC_EXCHANGES:
        raise ValueError("ارائه‌دهنده انتخاب‌شده پشتیبانی نمی‌شود یا در فهرست مجاز برنامه نیست.")
    try:
        import ccxt
        exchange_class = getattr(ccxt, exchange_id)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"اتصال عمومی {exchange_id} در نسخه فعلی CCXT در دسترس نیست.") from exc
    default_type = "swap" if market_type in ("future", "futures", "swap") else "spot"
    return exchange_class({"enableRateLimit": True, "options": {"defaultType": default_type}})


def resolve_market_symbol(exchange, symbol: str, market_type: str = "spot") -> str:
    markets = exchange.load_markets()
    if symbol in markets:
        market = markets[symbol]
        if market_type in ("future", "futures", "swap") and not (market.get("swap") or market.get("future")):
            candidate = symbol if ":" in symbol else symbol + ":" + (market.get("settle") or market.get("quote") or "USDT")
            if candidate in markets:
                return candidate
        return symbol
    if market_type in ("future", "futures", "swap") and ":" not in symbol:
        candidates = [s for s, m in markets.items() if m.get("base") == symbol.split("/")[0]
                      and m.get("quote") == symbol.split("/")[-1]
                      and (m.get("swap") or m.get("future"))]
    else:
        candidates = []
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"نماد {symbol} در بازار {market_type} ارائه‌دهنده انتخاب‌شده پیدا نشد.")


def fetch_crypto(symbol='BTC/USDT', timeframe='1h', limit=500, market_type='spot', exchange_id='kraken'):
    exchange = _public_exchange(exchange_id, market_type)
    market_symbol = resolve_market_symbol(exchange, symbol, market_type)
    rows = exchange.fetch_ohlcv(market_symbol, timeframe=timeframe, limit=limit)
    if not rows:
        raise ValueError(f'{exchange_id} returned no candles for {market_symbol}')
    return pd.DataFrame(rows, columns=['timestamp','Open','High','Low','Close','Volume']).assign(
        timestamp=lambda x: pd.to_datetime(x.timestamp, unit='ms', utc=True)).set_index('timestamp')


def fetch_forex_yahoo(symbol='EURUSD=X', interval='1h', period='730d'):
    import yfinance as yf
    df=yf.download(symbol,period=period,interval=interval,progress=False,auto_adjust=False)
    if df is None or df.empty: raise ValueError('Yahoo Finance returned no forex candles')
    if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
    df.columns=[str(c).title() for c in df.columns]
    return df
