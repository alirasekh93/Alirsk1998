"""Market discovery and multi-symbol signal scanning (public market data only)."""
from __future__ import annotations

import math
import re
from .engine import latest_signal


_LEVERAGED_SUFFIX = re.compile(r"(UP|DOWN|BULL|BEAR)(USDT|USD)$", re.IGNORECASE)


def discover_crypto_symbols(market_type: str = "spot", quote: str = "USDT",
                            min_quote_volume: float = 5_000_000,
                            top_n: int = 40, exchange=None, exchange_id: str = "kraken") -> list[dict]:
    """Discover liquid active symbols using public CCXT market metadata/tickers.

    `market_type` accepts spot or future(s). The volume threshold is quote
    currency turnover over the exchange's reported 24h ticker window.
    """
    if market_type not in ("spot", "future", "futures"):
        raise ValueError("market_type must be spot or future(s)")
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("quote must be a non-empty string")
    if not math.isfinite(float(min_quote_volume)) or min_quote_volume < 0:
        raise ValueError("min_quote_volume must be finite and non-negative")
    if isinstance(top_n, bool) or int(top_n) != top_n or top_n < 1:
        raise ValueError("top_n must be a positive integer")

    if exchange is None:
        from .data import _public_exchange
        exchange = _public_exchange(exchange_id, market_type)
    markets = exchange.load_markets()
    is_future = market_type in ("future", "futures")
    candidates = []
    for symbol, market in markets.items():
        if not market.get("active", True) or market.get("quote") != quote:
            continue
        if is_future:
            eligible = bool(market.get("swap") or market.get("future"))
        else:
            eligible = bool(market.get("spot"))
        if not eligible or market.get("base") == quote:
            continue
        # Avoid leveraged tokens and unusual contracts in the broad scanner.
        if _LEVERAGED_SUFFIX.search(str(market.get("base", "")) + quote):
            continue
        candidates.append(symbol)
    if not candidates:
        return []

    tickers = exchange.fetch_tickers(candidates)
    ranked = []
    for symbol in candidates:
        ticker = tickers.get(symbol) or {}
        raw_volume = ticker.get("quoteVolume")
        try:
            volume = float(raw_volume)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(volume) or volume < float(min_quote_volume):
            continue
        ranked.append({"symbol": symbol, "quote_volume_24h": volume})
    ranked.sort(key=lambda item: item["quote_volume_24h"], reverse=True)
    return ranked[:int(top_n)]


def scan_crypto(symbols=None, timeframe="1h", market_type="spot", limit=300,
                min_quote_volume=5_000_000, top_n=40, timeframes=None, exchange_id="kraken"):
    """Fetch and rank symbols using a primary setup plus optional MTF consensus.

    The score is a transparent research-ranking heuristic, not a probability
    of profit. Per-symbol/timeframe errors are isolated and surfaced.
    """
    from .data import fetch_crypto
    discovery = []
    if not symbols:
        discovery = discover_crypto_symbols(market_type, min_quote_volume=min_quote_volume,
                                            top_n=top_n, exchange_id=exchange_id)
        symbols = [item["symbol"] for item in discovery]
    volume_by_symbol = {item["symbol"]: item["quote_volume_24h"] for item in discovery}
    requested_tfs = list(dict.fromkeys(timeframes or [timeframe]))
    if not requested_tfs or timeframe not in requested_tfs:
        requested_tfs.insert(0, timeframe)
    allowed = {"1m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w"}
    invalid = [tf for tf in requested_tfs if tf not in allowed]
    if invalid:
        raise ValueError(f"Unsupported timeframe(s): {invalid}")

    rows = []
    for symbol in symbols:
        tf_results = {}
        errors = []
        for tf in requested_tfs:
            try:
                df = fetch_crypto(symbol, tf, limit, market_type, exchange_id=exchange_id)
                tf_results[tf] = latest_signal(df)
            except Exception as exc:
                errors.append(f"{tf}: {str(exc)[:100]}")
        primary = tf_results.get(timeframe)
        if primary is None:
            rows.append({"symbol": symbol, "signal": "ERROR", "status": "; ".join(errors)[:180],
                         "quote_volume_24h": volume_by_symbol.get(symbol),
                         "mtf_consensus": "UNKNOWN", "mtf_coverage": f"0/{len(requested_tfs)}",
                         "rank_score": 0.0})
            continue
        directional = [x["signal"] for x in tf_results.values() if x["signal"] in ("LONG", "SHORT")]
        long_n, short_n = directional.count("LONG"), directional.count("SHORT")
        if long_n > short_n and long_n > 0:
            consensus = "LONG"
        elif short_n > long_n and short_n > 0:
            consensus = "SHORT"
        elif long_n == short_n and long_n > 0:
            consensus = "MIXED"
        else:
            consensus = "NEUTRAL"
        same_side = sum(1 for x in tf_results.values() if x["signal"] == primary["signal"])
        agreement = same_side / len(requested_tfs)
        coverage = len(tf_results) / len(requested_tfs)
        # Deterministic score: direction present, MTF agreement, RSI location,
        # and data coverage. No claim that this is a calibrated win probability.
        score = 0.0
        if primary["signal"] in ("LONG", "SHORT"):
            score = 45.0 * agreement + 35.0 * coverage + 20.0
            if consensus != primary["signal"]:
                score -= 25.0
        score = round(max(0.0, min(100.0, score)), 1)
        status = "OK" if not errors else "PARTIAL: " + "; ".join(errors)[:150]
        rows.append({
            "symbol": symbol, "signal": primary["signal"], "close": primary["entry"],
            "rsi": primary["rsi"], "atr": primary["atr"], "ema20": primary["ema20"],
            "ema50": primary["ema50"], "reason": primary["reason"], "status": status,
            "quote_volume_24h": volume_by_symbol.get(symbol),
            "mtf_consensus": consensus,
            "mtf_agreement_pct": round(agreement * 100, 1),
            "mtf_coverage": f"{len(tf_results)}/{len(requested_tfs)}",
            "timeframe_signals": " | ".join(f"{tf}:{sig['signal']}" for tf, sig in tf_results.items()),
            "rank_score": score,
        })
    rank = {"LONG": 0, "SHORT": 1, "WAIT": 2, "ERROR": 3}
    return sorted(rows, key=lambda x: (rank.get(x.get("signal"), 4),
                                       -float(x.get("rank_score", 0)),
                                       -float(x.get("quote_volume_24h") or 0)))
