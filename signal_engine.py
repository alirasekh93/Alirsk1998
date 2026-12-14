import numpy as np
import pandas as pd

def indicators(df):
    d = df.copy().sort_index()
    for c in ["Open", "High", "Low", "Close"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    delta = d["Close"].diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    prev = d["Close"].shift()
    tr = pd.concat([(d["High"]-d["Low"]), (d["High"]-prev).abs(),
                    (d["Low"]-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    d["VolumeSMA20"] = d["Volume"].rolling(20).mean() if "Volume" in d else np.nan
    return d.dropna(subset=["EMA50", "RSI", "ATR"])

def signal_for_latest(df, rr=2.0, atr_mult=1.5):
    d = indicators(df)
    if len(d) < 60:
        raise ValueError("حداقل ۶۰ کندل معتبر لازم است.")
    r = d.iloc[-1]
    side, reason = "WAIT", "شرایط استراتژی هم‌زمان برقرار نیست."
    if r.EMA20 > r.EMA50 and r.Close > r.EMA20 and 50 <= r.RSI <= 68:
        side, reason = "LONG", "روند صعودی EMA و مومنتوم RSI تأیید شده است."
    elif r.EMA20 < r.EMA50 and r.Close < r.EMA20 and 32 <= r.RSI <= 50:
        side, reason = "SHORT", "روند نزولی EMA و مومنتوم RSI تأیید شده است."
    entry = float(r.Close)
    if side == "LONG":
        stop = entry - atr_mult * float(r.ATR)
        target = entry + rr * (entry-stop)
    elif side == "SHORT":
        stop = entry + atr_mult * float(r.ATR)
        target = entry - rr * (stop-entry)
    else:
        stop = target = None
    return {"signal":side, "entry":entry, "stop":stop, "target":target,
            "rsi":float(r.RSI), "ema20":float(r.EMA20), "ema50":float(r.EMA50),
            "atr":float(r.ATR), "reason":reason, "timestamp":str(d.index[-1])}

def backtest(df, fee_pct=0.0006, slippage_pct=0.0003, rr=2.0,
             atr_mult=1.5, risk_pct=1.0):
    """
    Conservative bar-based simulation:
    signal is calculated at bar close; entry at next bar open.
    If stop and target both touch in one candle, stop is assumed first.
    Position sizing risks risk_pct of current equity at stop distance.
    """
    d = indicators(df).copy()
    if len(d) < 100:
        raise ValueError("برای بک‌تست حداقل ۱۰۰ کندل معتبر پیشنهاد می‌شود.")
    equity, peak = 10000.0, 10000.0
    trades, curve = [], []
    position = None
    for i in range(1, len(d)):
        prev, bar = d.iloc[i-1], d.iloc[i]
        ts = d.index[i]
        # Exit an open position using this bar's OHLC.
        if position:
            side = position["side"]
            stop_hit = bar.Low <= position["stop"] if side == "LONG" else bar.High >= position["stop"]
            target_hit = bar.High >= position["target"] if side == "LONG" else bar.Low <= position["target"]
            exit_price, reason = None, None
            if stop_hit:
                exit_price, reason = position["stop"], "STOP"
            elif target_hit:
                exit_price, reason = position["target"], "TARGET"
            if exit_price is not None:
                exit_price *= (1 - slippage_pct) if side == "LONG" else (1 + slippage_pct)
                gross = (exit_price-position["entry"])*position["qty"]*(1 if side=="LONG" else -1)
                fees = (position["entry"]+exit_price)*position["qty"]*fee_pct
                pnl = gross-fees
                equity += pnl
                trades.append({"Entry time":position["time"],"Exit time":str(ts),"Side":side,
                               "Entry":position["entry"],"Exit":exit_price,"Stop":position["stop"],
                               "Target":position["target"],"Qty":position["qty"],"PnL":pnl,
                               "Return %":100*pnl/position["equity_at_entry"],"Exit reason":reason})
                position = None
        # Generate signal from previous completed candle; enter at current open.
        if position is None:
            side = None
            if prev.EMA20 > prev.EMA50 and prev.Close > prev.EMA20 and 50 <= prev.RSI <= 68:
                side = "LONG"
            elif prev.EMA20 < prev.EMA50 and prev.Close < prev.EMA20 and 32 <= prev.RSI <= 50:
                side = "SHORT"
            if side:
                entry = float(bar.Open)
                entry *= (1 + slippage_pct) if side=="LONG" else (1 - slippage_pct)
                dist = atr_mult * float(prev.ATR)
                stop = entry-dist if side=="LONG" else entry+dist
                target = entry+rr*dist if side=="LONG" else entry-rr*dist
                risk_cash = equity*risk_pct/100
                qty = risk_cash/dist if dist > 0 else 0
                entry_fee = entry*qty*fee_pct
                equity -= entry_fee
                position = {"side":side,"entry":entry,"stop":stop,"target":target,
                            "qty":qty,"time":str(ts),"equity_at_entry":equity}
        peak = max(peak, equity)
        curve.append({"time":ts,"equity":equity,"drawdown_pct":(equity/peak-1)*100})
    # Mark any still-open position at final close, clearly labelled.
    if position:
        last = d.iloc[-1]
        exit_price = float(last.Close)
        exit_price *= (1-slippage_pct) if position["side"]=="LONG" else (1+slippage_pct)
        gross = (exit_price-position["entry"])*position["qty"]*(1 if position["side"]=="LONG" else -1)
        fees = exit_price*position["qty"]*fee_pct
        pnl = gross-fees
        equity += pnl
        trades.append({"Entry time":position["time"],"Exit time":str(d.index[-1]),"Side":position["side"],
                       "Entry":position["entry"],"Exit":exit_price,"Stop":position["stop"],
                       "Target":position["target"],"Qty":position["qty"],"PnL":pnl,
                       "Return %":100*pnl/position["equity_at_entry"],"Exit reason":"END"})
    t = pd.DataFrame(trades)
    c = pd.DataFrame(curve)
    if len(t):
        wins = t[t.PnL > 0]
        losses = t[t.PnL <= 0]
        gross_profit = wins.PnL.sum()
        gross_loss = abs(losses.PnL.sum())
        metrics = {
            "تعداد معاملات":len(t),
            "درصد برد":100*len(wins)/len(t),
            "سود خالص":float(t.PnL.sum()),
            "Profit Factor":float(gross_profit/gross_loss) if gross_loss else float("inf"),
            "میانگین سود/زیان":float(t.PnL.mean()),
            "حداکثر افت سرمایه (%)":float(c.drawdown_pct.min()) if len(c) else 0,
            "سرمایه پایانی":float(equity)
        }
    else:
        metrics = {"تعداد معاملات":0,"درصد برد":0,"سود خالص":0,
                   "Profit Factor":0,"میانگین سود/زیان":0,
                   "حداکثر افت سرمایه (%)":0,"سرمایه پایانی":float(equity)}
    return metrics, t, c
