"""Deterministic, candle-based analysis and backtesting core.
No live order execution is implemented in this project.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import pandas as pd
from .quality import inspect_ohlcv

REQUIRED = ("Open", "High", "Low", "Close")

def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty: raise ValueError("No market candles received")
    quality = inspect_ohlcv(frame)
    if not quality["valid"]:
        raise ValueError("Invalid market data: " + "; ".join(quality["errors"]))
    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip().title() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df]
    if missing: raise ValueError(f"Missing OHLC columns: {missing}")
    if "Volume" not in df: df["Volume"] = 0.0
    for c in (*REQUIRED, "Volume"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=list(REQUIRED))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 60: raise ValueError("At least 60 valid candles are required")
    if (df[list(REQUIRED)] <= 0).any().any(): raise ValueError("OHLC prices must be positive")
    return df

def indicators(frame: pd.DataFrame) -> pd.DataFrame:
    d = normalize_ohlcv(frame)
    c, h, l = d.Close, d.High, d.Low
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff(); gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean(); loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100/(1+rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
    d["RSI14"] = rsi.fillna(50)
    prev = c.shift(1)
    tr = pd.concat([(h-l), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolSMA20"] = d.Volume.rolling(20).mean()
    d["Return"] = c.pct_change()
    return d.dropna(subset=["EMA50", "ATR14"])

def latest_signal(frame: pd.DataFrame, rr: float=2.0, atr_mult: float=1.5) -> dict[str, Any]:
    if rr <= 0 or atr_mult <= 0: raise ValueError("RR and ATR multiplier must be positive")
    d = indicators(frame); r = d.iloc[-1]
    trend_up = r.EMA20 > r.EMA50; trend_dn = r.EMA20 < r.EMA50
    long_ok = trend_up and 52 <= r.RSI14 <= 70 and r.Close >= r.EMA20
    short_ok = trend_dn and 30 <= r.RSI14 <= 48 and r.Close <= r.EMA20
    side = "LONG" if long_ok else "SHORT" if short_ok else "WAIT"
    entry = float(r.Close); dist = float(r.ATR14 * atr_mult)
    stop = entry-dist if side == "LONG" else entry+dist if side == "SHORT" else None
    target = entry+dist*rr if side == "LONG" else entry-dist*rr if side == "SHORT" else None
    reasons = [f"EMA20 {'above' if trend_up else 'below' if trend_dn else 'near'} EMA50", f"RSI14={r.RSI14:.1f}"]
    if side == "WAIT": reasons.append("Trend/momentum conditions are not aligned")
    return {"signal":side,"entry":entry,"stop":stop,"target":target,"rr":rr,"atr":float(r.ATR14),"rsi":float(r.RSI14),"ema20":float(r.EMA20),"ema50":float(r.EMA50),"timestamp":str(d.index[-1]),"reason":"; ".join(reasons)}

@dataclass
class RiskPlan:
    side: str
    entry: float
    stop: float
    target: float
    quantity: float
    risk_cash: float
    notional: float
    leverage: float

def position_size(equity: float, entry: float, stop: float, risk_pct: float=1.0, leverage: float=1.0, max_notional_pct: float=100.0) -> RiskPlan:
    if not all(math.isfinite(float(x)) for x in (equity, entry, stop, risk_pct, leverage, max_notional_pct)):
        raise ValueError("Sizing inputs must be finite")
    if equity <= 0 or entry <= 0 or stop <= 0: raise ValueError("Equity and prices must be positive")
    if not 0 < risk_pct <= 5: raise ValueError("Risk per trade must be between 0 and 5 percent")
    if not 0 < leverage <= 20: raise ValueError("Leverage must be between 1 and 20")
    if max_notional_pct <= 0: raise ValueError("Maximum notional percentage must be positive")
    distance = abs(entry-stop)
    if distance <= 0: raise ValueError("Stop must differ from entry")
    risk_cash = equity*risk_pct/100
    qty = risk_cash/distance
    cap = equity*max_notional_pct/100*leverage/entry
    qty = min(qty, cap)
    return RiskPlan("LONG" if stop < entry else "SHORT", entry, stop, entry+2*distance if stop<entry else entry-2*distance, qty, qty*distance, qty*entry, leverage)

def backtest(frame: pd.DataFrame, initial_capital: float=10000, risk_pct: float=1.0, rr: float=2.0, atr_mult: float=1.5, fee_rate: float=0.0006, slippage: float=0.0003, leverage: float=1.0, start_index: int=1, strategy_mode: str="trend_following") -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    numeric_inputs = (initial_capital, risk_pct, rr, atr_mult, fee_rate, slippage, leverage)
    if strategy_mode not in ("trend_following", "mean_reversion"):
        raise ValueError("strategy_mode must be trend_following or mean_reversion")
    if not all(math.isfinite(float(x)) for x in numeric_inputs): raise ValueError("Backtest inputs must be finite")
    if initial_capital <= 0: raise ValueError("Initial capital must be positive")
    if not 0 < risk_pct <= 5: raise ValueError("Risk per trade must be between 0 and 5 percent")
    if rr <= 0 or atr_mult <= 0: raise ValueError("RR and ATR multiplier must be positive")
    if not 1 <= leverage <= 20: raise ValueError("Backtest leverage must be between 1 and 20")
    if not 0 <= fee_rate < .05 or not 0 <= slippage < .05: raise ValueError("Fee/slippage out of range")
    d = indicators(frame)
    # Bollinger bands are trailing-only; they do not use future candles.
    d["BB_MID"] = d["Close"].rolling(20, min_periods=20).mean()
    d["BB_STD"] = d["Close"].rolling(20, min_periods=20).std(ddof=0)
    d["BB_UPPER"] = d["BB_MID"] + 2.0 * d["BB_STD"]
    d["BB_LOWER"] = d["BB_MID"] - 2.0 * d["BB_STD"]
    if isinstance(start_index, bool) or int(start_index) != start_index or not 1 <= int(start_index) < len(d):
        raise ValueError("start_index must be an integer from 1 to the final candle index")
    # Indicators use all candles before start_index as warmup, but no position
    # may be opened and no equity is recorded until the requested test window.
    cash = float(initial_capital); equity_rows=[]; trades=[]; active=None
    for i in range(int(start_index), len(d)):
        prev, bar = d.iloc[i-1], d.iloc[i]
        ts = d.index[i]
        if active:
            side=active['side']; stop=active['stop']; target=active['target']
            stop_hit = bar.Low <= stop if side=='LONG' else bar.High >= stop
            target_hit = bar.High >= target if side=='LONG' else bar.Low <= target
            exit_price=None; reason=None
            if stop_hit: exit_price = min(float(bar.Open),stop) if side=='LONG' else max(float(bar.Open),stop); reason='STOP'
            elif target_hit: exit_price=target; reason='TARGET'
            if exit_price is not None:
                exit_price *= (1-slippage) if side=='LONG' else (1+slippage)
                gross=(exit_price-active['entry'])*active['qty']*(1 if side=='LONG' else -1)
                exit_fee=abs(exit_price*active['qty'])*fee_rate
                net=gross-active['entry_fee']-exit_fee
                cash += gross-exit_fee
                trades.append({**active,'exit_time':str(ts),'exit':exit_price,'gross_pnl':gross,'fees':active['entry_fee']+exit_fee,'net_pnl':net,'result':reason})
                active=None
        # No same-bar re-entry after an exit; signals use previous completed candle and fill at current open.
        if active is None and not (trades and trades[-1].get('exit_time')==str(ts)):
            if strategy_mode == "trend_following":
                long_sig=prev.EMA20>prev.EMA50 and 52<=prev.RSI14<=70 and prev.Close>=prev.EMA20
                short_sig=prev.EMA20<prev.EMA50 and 30<=prev.RSI14<=48 and prev.Close<=prev.EMA20
            else:
                # Conservative mean-reversion entry: fade a 2-sigma excursion
                # only with an RSI extreme; all inputs are from the prior close.
                long_sig=(pd.notna(prev.BB_LOWER) and prev.Close < prev.BB_LOWER and prev.RSI14 <= 30)
                short_sig=(pd.notna(prev.BB_UPPER) and prev.Close > prev.BB_UPPER and prev.RSI14 >= 70)
            side='LONG' if long_sig else 'SHORT' if short_sig else None
            if side:
                raw=float(bar.Open); entry=raw*(1+slippage if side=='LONG' else 1-slippage)
                dist=float(prev.ATR14*atr_mult); stop=entry-dist if side=='LONG' else entry+dist
                target=entry+dist*rr if side=='LONG' else entry-dist*rr
                plan=position_size(max(cash,0.0),entry,stop,risk_pct,leverage)
                qty=plan.quantity
                if qty>0:
                    entry_fee=abs(entry*qty)*fee_rate
                    cash-=entry_fee
                    active={'side':side,'entry_time':str(ts),'entry':entry,'stop':stop,'target':target,'qty':qty,'entry_fee':entry_fee}
        unreal=0.0
        if active:
            px=float(bar.Close); unreal=(px-active['entry'])*active['qty']*(1 if active['side']=='LONG' else -1)
        eq=cash+unreal
        equity_rows.append({'time':ts,'cash':cash,'unrealized':unreal,'equity':eq})
    if active:
        bar=d.iloc[-1]; px=float(bar.Close)*(1-slippage if active['side']=='LONG' else 1+slippage)
        gross=(px-active['entry'])*active['qty']*(1 if active['side']=='LONG' else -1); fee=abs(px*active['qty'])*fee_rate
        net=gross-active['entry_fee']-fee; cash+=gross-fee
        trades.append({**active,'exit_time':str(d.index[-1]),'exit':px,'gross_pnl':gross,'fees':active['entry_fee']+fee,'net_pnl':net,'result':'END_OF_DATA'})
    eqdf=pd.DataFrame(equity_rows)
    if not eqdf.empty:
        eqdf['peak']=eqdf.equity.cummax(); eqdf['drawdown_pct']=(eqdf.equity/eqdf.peak-1)*100
    tdf=pd.DataFrame(trades); wins=tdf[tdf.net_pnl>0] if not tdf.empty else tdf
    losses=tdf[tdf.net_pnl<0] if not tdf.empty else tdf
    gp=float(wins.net_pnl.sum()) if len(wins) else 0.; gl=abs(float(losses.net_pnl.sum())) if len(losses) else 0.
    metrics={'Initial capital':initial_capital,'Final equity':cash,'Net PnL':cash-initial_capital,'Return %':(cash/initial_capital-1)*100,'Trades':len(tdf),'Win rate %':(len(wins)/len(tdf)*100) if len(tdf) else 0.,'Profit factor':gp/gl if gl else (math.inf if gp else 0.),'Max drawdown %':float(eqdf.drawdown_pct.min()) if len(eqdf) else 0.}
    return metrics,tdf,eqdf


def estimate_isolated_liquidation_price(entry: float, side: str, leverage: float,
                                        maintenance_margin_rate: float = 0.005) -> float:
    """Simplified isolated-margin liquidation estimate; excludes exchange tiers/fees.

    This is an educational approximation, not an exchange liquidation calculator.
    """
    if entry <= 0 or not math.isfinite(entry):
        raise ValueError("Entry must be a finite positive price")
    if side not in ("LONG", "SHORT"):
        raise ValueError("Side must be LONG or SHORT")
    if not 1 <= leverage <= 125:
        raise ValueError("Leverage must be between 1 and 125")
    if not 0 <= maintenance_margin_rate < 1:
        raise ValueError("Maintenance margin rate must be in [0, 1)")
    fraction = (1.0 / leverage) - maintenance_margin_rate
    if fraction <= 0:
        raise ValueError("Leverage and maintenance margin leave no liquidation buffer")
    return entry * (1.0 - fraction if side == "LONG" else 1.0 + fraction)


def estimate_funding_payment(notional: float, funding_rate: float, side: str) -> float:
    """Funding cash flow for one funding interval; positive means paid by trader."""
    if notional < 0 or not math.isfinite(notional):
        raise ValueError("Notional must be finite and non-negative")
    if not math.isfinite(funding_rate) or abs(funding_rate) > 0.05:
        raise ValueError("Funding rate must be a decimal within +/-5% per interval")
    if side not in ("LONG", "SHORT"):
        raise ValueError("Side must be LONG or SHORT")
    # Positive funding: longs pay shorts. Negative funding: shorts pay longs.
    return notional * funding_rate * (1 if side == "LONG" else -1)


def multi_timeframe_analysis(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Summarize independently supplied completed-candle frames by timeframe."""
    if not frames:
        raise ValueError("At least one timeframe frame is required")
    rows = {}
    for timeframe, frame in frames.items():
        sig = latest_signal(frame)
        rows[str(timeframe)] = {
            "signal": sig["signal"], "close": sig["entry"],
            "rsi": sig["rsi"], "ema20": sig["ema20"],
            "ema50": sig["ema50"], "timestamp": sig["timestamp"],
        }
    directional = [v["signal"] for v in rows.values() if v["signal"] in ("LONG", "SHORT")]
    if len(directional) != len(rows) or not directional:
        consensus = "MIXED"
    elif all(x == "LONG" for x in directional):
        consensus = "LONG"
    elif all(x == "SHORT" for x in directional):
        consensus = "SHORT"
    else:
        consensus = "MIXED"
    return {"timeframes": rows, "consensus": consensus,
            "agreement": (len(directional) / len(rows)) if rows else 0.0}


def portfolio_backtest(frames: dict[str, pd.DataFrame], initial_capital: float = 10000.0,
                       risk_pct: float = 1.0, max_positions: int = 4,
                       max_total_risk_pct: float = 3.0,
                       max_gross_exposure_pct: float = 200.0,
                       rr: float = 2.0, atr_mult: float = 1.5,
                       fee_rate: float = 0.0006, slippage: float = 0.0003,
                       leverage: float = 1.0,
                       funding_events: dict[str, list[dict]] | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Event-driven multi-symbol portfolio backtest with shared equity/cash.

    Signals are formed on the previous completed candle and filled at the next
    candle open. Stops take precedence if stop and target are both touched in a
    candle. One position per symbol; portfolio risk and gross exposure are
    checked before each entry. Optional funding_events are settled at their
    exact timestamps only while a position was already open at the previous
    candle boundary. Each event requires timestamp (ms), funding_rate and
    mark_price from the exchange. This is a funding-aware cashflow model, not
    an exchange margin/liquidation engine. All symbols need common timestamps.
    """
    if not isinstance(frames, dict) or not frames:
        raise ValueError("frames must be a non-empty symbol-to-OHLCV mapping")
    vals = (initial_capital, risk_pct, max_total_risk_pct, max_gross_exposure_pct,
            rr, atr_mult, fee_rate, slippage, leverage)
    if not all(math.isfinite(float(x)) for x in vals):
        raise ValueError("Portfolio backtest inputs must be finite")
    if initial_capital <= 0 or not 0 < risk_pct <= 5 or not 0 < max_total_risk_pct <= 25:
        raise ValueError("Invalid capital or risk limits")
    if isinstance(max_positions, bool) or int(max_positions) != max_positions or max_positions < 1:
        raise ValueError("max_positions must be a positive integer")
    if max_gross_exposure_pct <= 0 or rr <= 0 or atr_mult <= 0:
        raise ValueError("Exposure, RR and ATR multiplier must be positive")
    if not 1 <= leverage <= 20 or not 0 <= fee_rate < .05 or not 0 <= slippage < .05:
        raise ValueError("Leverage, fee or slippage out of range")

    prepared = {}
    for symbol, frame in frames.items():
        key = str(symbol).strip()
        if not key or key in prepared:
            raise ValueError("Symbols must be non-empty and unique")
        d = indicators(frame)
        if not d.index.is_unique or not d.index.is_monotonic_increasing:
            raise ValueError(f"Timestamps for {key} must be unique and increasing")
        prepared[key] = d
    # Use the intersection: portfolio equity is marked only when every included
    # market has a candle, avoiding stale-price marks on asynchronous feeds.
    common = None
    for d in prepared.values():
        common = d.index if common is None else common.intersection(d.index)
    common = common.sort_values()
    if len(common) < 2:
        raise ValueError("Symbols need at least two common indicator-ready candles")

    # Validate and normalize historical funding events once. Missing mark prices
    # are rejected rather than silently substituting candle close prices.
    funding_by_symbol: dict[str, list[dict]] = {}
    for symbol, events in (funding_events or {}).items():
        if symbol not in prepared:
            raise ValueError(f"Funding events supplied for unknown symbol: {symbol}")
        normalized = []
        for event in events:
            try:
                ts_ms = int(event["timestamp"])
                rate = float(event["funding_rate"])
                mark = float(event["mark_price"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Each funding event requires timestamp(ms), funding_rate and mark_price") from exc
            if ts_ms < 0 or not math.isfinite(rate) or abs(rate) > .05 or not math.isfinite(mark) or mark <= 0:
                raise ValueError("Invalid funding event values")
            normalized.append({"timestamp": pd.to_datetime(ts_ms, unit="ms", utc=True),
                               "funding_rate": rate, "mark_price": mark})
        funding_by_symbol[symbol] = sorted(normalized, key=lambda x: x["timestamp"])

    cash = float(initial_capital)
    active: dict[str, dict] = {}
    trades: list[dict] = []
    equity_rows: list[dict] = []
    funding_event_count = 0
    for i in range(1, len(common)):
        ts_prev, ts = common[i-1], common[i]
        # Settle funding at its timestamp for positions that were already open
        # at the previous candle boundary. New entries at this bar cannot pay it.
        for symbol, pos in list(active.items()):
            for event in funding_by_symbol.get(symbol, []):
                if ts_prev < event["timestamp"] <= ts:
                    payment = estimate_funding_payment(
                        event["mark_price"] * pos["qty"], event["funding_rate"], pos["side"])
                    cash -= payment
                    pos["funding_cost"] = pos.get("funding_cost", 0.0) + payment
                    funding_event_count += 1
        # First process exits, using only this bar's OHLC.
        for symbol in list(active):
            pos = active[symbol]; bar = prepared[symbol].loc[ts]
            side = pos['side']
            stop_hit = float(bar.Low) <= pos['stop'] if side == 'LONG' else float(bar.High) >= pos['stop']
            target_hit = float(bar.High) >= pos['target'] if side == 'LONG' else float(bar.Low) <= pos['target']
            exit_px = None; reason = None
            if stop_hit:
                exit_px = min(float(bar.Open), pos['stop']) if side == 'LONG' else max(float(bar.Open), pos['stop'])
                reason = 'STOP'
            elif target_hit:
                exit_px = pos['target']; reason = 'TARGET'
            if exit_px is not None:
                exit_px *= (1-slippage) if side == 'LONG' else (1+slippage)
                gross = (exit_px-pos['entry'])*pos['qty']*(1 if side == 'LONG' else -1)
                exit_fee = abs(exit_px*pos['qty'])*fee_rate
                cash += gross-exit_fee
                trades.append({**pos, 'symbol':symbol, 'exit_time':str(ts), 'exit':exit_px,
                               'gross_pnl':gross, 'fees':pos['entry_fee']+exit_fee,
                               'net_pnl':gross-pos['entry_fee']-exit_fee-pos.get('funding_cost',0.0),
                               'funding_cost':pos.get('funding_cost',0.0), 'result':reason})
                del active[symbol]

        # Equity and current portfolio constraints are based on close marks at t-1.
        marks = {sym: float(prepared[sym].loc[ts_prev].Close) for sym in prepared}
        unreal_prev = sum((marks[s]-p['entry'])*p['qty']*(1 if p['side']=='LONG' else -1) for s,p in active.items())
        equity = max(cash + unreal_prev, 0.0)
        open_risk = sum(p['risk_cash'] for p in active.values())
        gross_exposure = sum(p['entry']*p['qty'] for p in active.values())
        # Deterministic symbol ordering makes repeated runs reproducible.
        candidates = []
        for symbol, d in prepared.items():
            if symbol in active:
                continue
            prev = d.loc[ts_prev]
            long_sig = prev.EMA20 > prev.EMA50 and 52 <= prev.RSI14 <= 70 and prev.Close >= prev.EMA20
            short_sig = prev.EMA20 < prev.EMA50 and 30 <= prev.RSI14 <= 48 and prev.Close <= prev.EMA20
            if long_sig or short_sig:
                candidates.append((symbol, 'LONG' if long_sig else 'SHORT'))
        for symbol, side in candidates:
            if len(active) >= int(max_positions) or equity <= 0:
                break
            bar = prepared[symbol].loc[ts]; prev = prepared[symbol].loc[ts_prev]
            raw = float(bar.Open)
            entry = raw*(1+slippage if side == 'LONG' else 1-slippage)
            dist = float(prev.ATR14*atr_mult)
            if not math.isfinite(dist) or dist <= 0:
                continue
            stop = entry-dist if side == 'LONG' else entry+dist
            target = entry+dist*rr if side == 'LONG' else entry-dist*rr
            risk_budget = min(equity*risk_pct/100, equity*max_total_risk_pct/100-open_risk)
            exposure_budget = equity*max_gross_exposure_pct/100*leverage-gross_exposure
            if risk_budget <= 0 or exposure_budget <= 0:
                continue
            qty = min(risk_budget/dist, exposure_budget/entry)
            if qty <= 0:
                continue
            entry_fee = entry*qty*fee_rate
            # Do not allow fees to drive the shared cash ledger below zero.
            if cash-entry_fee < 0:
                qty = cash/(entry*fee_rate) if fee_rate > 0 else qty
                if qty <= 0: continue
                entry_fee = entry*qty*fee_rate
            risk_cash = qty*dist
            cash -= entry_fee
            pos = {'side':side, 'entry_time':str(ts), 'entry':entry, 'stop':stop,
                   'target':target, 'qty':qty, 'entry_fee':entry_fee,
                   'risk_cash':risk_cash, 'notional':entry*qty, 'funding_cost':0.0}
            active[symbol] = pos
            open_risk += risk_cash
            gross_exposure += entry*qty

        marks_now = {sym: float(prepared[sym].loc[ts].Close) for sym in prepared}
        unreal = sum((marks_now[s]-p['entry'])*p['qty']*(1 if p['side']=='LONG' else -1) for s,p in active.items())
        equity_now = cash+unreal
        equity_rows.append({'time':ts, 'cash':cash, 'unrealized':unreal,
                            'equity':equity_now, 'open_positions':len(active),
                            'open_risk':sum(p['risk_cash'] for p in active.values()),
                            'gross_exposure':sum(p['entry']*p['qty'] for p in active.values())})

    # Liquidate remaining positions at the final common close, charging exit costs.
    final_ts = common[-1]
    for symbol, pos in list(active.items()):
        px = float(prepared[symbol].loc[final_ts].Close)*(1-slippage if pos['side']=='LONG' else 1+slippage)
        gross = (px-pos['entry'])*pos['qty']*(1 if pos['side']=='LONG' else -1)
        fee = abs(px*pos['qty'])*fee_rate
        cash += gross-fee
        trades.append({**pos, 'symbol':symbol, 'exit_time':str(final_ts), 'exit':px,
                       'gross_pnl':gross, 'fees':pos['entry_fee']+fee,
                       'net_pnl':gross-pos['entry_fee']-fee-pos.get('funding_cost',0.0),
                       'funding_cost':pos.get('funding_cost',0.0), 'result':'END_OF_DATA'})
    eqdf = pd.DataFrame(equity_rows)
    if not eqdf.empty:
        eqdf['peak'] = eqdf.equity.cummax()
        eqdf['drawdown_pct'] = (eqdf.equity/eqdf.peak-1)*100
    tdf = pd.DataFrame(trades)
    wins = tdf[tdf.net_pnl > 0] if not tdf.empty else tdf
    losses = tdf[tdf.net_pnl < 0] if not tdf.empty else tdf
    gp = float(wins.net_pnl.sum()) if len(wins) else 0.0
    gl = abs(float(losses.net_pnl.sum())) if len(losses) else 0.0
    metrics = {'Initial capital':initial_capital, 'Final equity':cash,
               'Net PnL':cash-initial_capital, 'Return %':(cash/initial_capital-1)*100,
               'Trades':len(tdf), 'Symbols':len(prepared),
               'Win rate %':len(wins)/len(tdf)*100 if len(tdf) else 0.0,
               'Profit factor':gp/gl if gl else (math.inf if gp else 0.0),
               'Max drawdown %':float(eqdf.drawdown_pct.min()) if len(eqdf) else 0.0,
               'Fees paid':float(tdf.fees.sum()) if len(tdf) else 0.0,
               'Funding cost':float(tdf.funding_cost.sum()) if len(tdf) and 'funding_cost' in tdf else 0.0,
               'Funding events applied':funding_event_count,
               'Max concurrent positions':int(eqdf.open_positions.max()) if len(eqdf) else 0}
    return metrics, tdf, eqdf


def futures_position_cashflows(notional: float, side: str, funding_rates,
                               taker_fee_rate: float = 0.0005,
                               close_fee_rate: float | None = None) -> dict:
    """Aggregate funding and estimated round-trip fees for supplied funding events.

    funding_rates is an iterable of decimal rates, one per actual funding event.
    Positive returned funding_cost means a cost to the position.
    """
    if not math.isfinite(float(notional)) or notional <= 0:
        raise ValueError("Notional must be finite and positive")
    if side not in ("LONG", "SHORT"):
        raise ValueError("Side must be LONG or SHORT")
    close_fee_rate = taker_fee_rate if close_fee_rate is None else close_fee_rate
    for name, rate in (("taker_fee_rate", taker_fee_rate), ("close_fee_rate", close_fee_rate)):
        if not math.isfinite(float(rate)) or not 0 <= rate < .05:
            raise ValueError(f"{name} must be between 0 and 5%")
    rates = [float(x) for x in funding_rates]
    if any(not math.isfinite(x) or abs(x) > .05 for x in rates):
        raise ValueError("Funding rates must be finite decimals within +/-5% per event")
    funding_cost = sum(estimate_funding_payment(notional, rate, side) for rate in rates)
    return {"funding_events": len(rates), "funding_cost": funding_cost,
            "entry_fee_estimate": notional * taker_fee_rate,
            "exit_fee_estimate": notional * close_fee_rate,
            "total_cost_estimate": funding_cost + notional * (taker_fee_rate + close_fee_rate)}
