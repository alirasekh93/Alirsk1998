import os
import pandas as pd
import ccxt
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from signal_engine import signal_for_latest

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED = {"BTC/USDT","ETH/USDT","BNB/USDT","SOL/USDT","XRP/USDT","ADA/USDT","DOGE/USDT"}

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("دستیار معاملاتی آزمایشی آماده است.\nدستور: /scan BTC/USDT")

async def scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("مثال: /scan BTC/USDT"); return
    symbol = context.args[0].upper()
    if symbol not in ALLOWED:
        await update.message.reply_text("نماد پشتیبانی نمی‌شود."); return
    try:
        ex = ccxt.binance({"enableRateLimit":True})
        rows = ex.fetch_ohlcv(symbol, timeframe="15m", limit=500)
        df = pd.DataFrame(rows,columns=["timestamp","Open","High","Low","Close","Volume"])
        df["timestamp"] = pd.to_datetime(df.timestamp,unit="ms",utc=True)
        r = signal_for_latest(df.set_index("timestamp"))
        msg = f"{symbol} | 15m\nوضعیت: {r['signal']}\nقیمت: {r['entry']:.6g}\nRSI: {r['rsi']:.1f}"
        if r["stop"] is not None: msg += f"\nحد ضرر: {r['stop']:.6g}\nهدف: {r['target']:.6g}"
        msg += "\nاین فقط تحلیل آزمایشی است؛ معامله‌ای اجرا نمی‌شود."
        await update.message.reply_text(msg)
    except Exception as e: await update.message.reply_text(f"خطا: {e}")

def main():
    if not TOKEN: raise RuntimeError("متغیر TELEGRAM_BOT_TOKEN تنظیم نشده است.")
    app=Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start",start))
    app.add_handler(CommandHandler("scan",scan))
    app.run_polling()

if __name__=="__main__": main()
