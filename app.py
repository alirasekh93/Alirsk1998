import streamlit as st
import pandas as pd
import ccxt
import yfinance as yf
from signal_engine import indicators, signal_for_latest, backtest

st.set_page_config(page_title="AI Trading Assistant v2", page_icon="📊", layout="wide")
st.title("📊 دستیار معاملاتی هوشمند | نسخه ۲")
st.caption("تحلیل و بک‌تست آموزشی؛ اجرای سفارش واقعی غیرفعال است.")
st.warning("هشدار ریسک: این نرم‌افزار توصیه مالی نیست. بک‌تست تضمین‌کننده آینده نیست. فعلاً از حساب دمو استفاده کنید و کلید خصوصی صرافی وارد نکنید.")

with st.sidebar:
    st.header("تنظیمات بازار")
    market = st.selectbox("بازار", ["کریپتو", "فارکس"])
    if market == "کریپتو":
        symbol = st.selectbox("نماد", ["BTC/USDT","ETH/USDT","BNB/USDT","SOL/USDT","XRP/USDT","ADA/USDT","DOGE/USDT"])
        tf = st.selectbox("تایم‌فریم", ["5m","15m","1h","4h","1d"], index=1)
    else:
        symbol = st.selectbox("جفت‌ارز", ["EUR/USD","GBP/USD","USD/JPY","AUD/USD","USD/CAD","USD/CHF"])
        tf = st.selectbox("تایم‌فریم", ["1h","1d"])
    rr = st.slider("نسبت سود به ریسک هدف", 1.0, 4.0, 2.0, 0.5)
    atr_mult = st.slider("ضریب ATR حد ضرر", 1.0, 3.0, 1.5, 0.25)
    risk_pct = st.slider("ریسک فرضی هر معامله (%)", 0.25, 2.0, 1.0, 0.25)
    fee = st.number_input("کارمزد هر سمت (%)", 0.0, 1.0, 0.06, 0.01) / 100
    slip = st.number_input("لغزش قیمت هر سمت (%)", 0.0, 1.0, 0.03, 0.01) / 100

@st.cache_data(ttl=60)
def get_crypto(symbol, tf):
    ex = ccxt.binance({"enableRateLimit":True})
    rows = ex.fetch_ohlcv(symbol, timeframe=tf, limit=1000)
    df = pd.DataFrame(rows, columns=["timestamp","Open","High","Low","Close","Volume"])
    df["timestamp"] = pd.to_datetime(df.timestamp, unit="ms", utc=True)
    return df.set_index("timestamp")

@st.cache_data(ttl=300)
def get_forex(symbol, tf):
    ticker = symbol.replace("/","") + "=X"
    interval = "1h" if tf=="1h" else "1d"
    period = "730d" if tf=="1h" else "10y"
    raw = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    if raw.empty: raise ValueError("منبع رایگان فارکس داده‌ای برنگرداند؛ بعداً دوباره امتحان کنید.")
    if isinstance(raw.columns, pd.MultiIndex): raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(x).title() for x in raw.columns]
    return raw[["Open","High","Low","Close"]].dropna()

def load_data():
    return get_crypto(symbol,tf) if market=="کریپتو" else get_forex(symbol,tf)

tab1, tab2, tab3 = st.tabs(["سیگنال بازار","بک‌تست استراتژی","راهنما و محدودیت‌ها"])
with tab1:
    if st.button("دریافت داده و تولید سیگنال", type="primary"):
        try:
            df = load_data()
            sig = signal_for_latest(df, rr, atr_mult)
            col1,col2,col3 = st.columns(3)
            col1.metric("وضعیت", sig["signal"])
            col2.metric("قیمت/ورود مرجع", f'{sig["entry"]:.6g}')
            col3.metric("RSI", f'{sig["rsi"]:.1f}')
            if sig["signal"] != "WAIT":
                x,y = st.columns(2)
                x.metric("حد ضرر تخمینی", f'{sig["stop"]:.6g}')
                y.metric("هدف تخمینی", f'{sig["target"]:.6g}')
            st.write("**دلیل:**", sig["reason"])
            st.caption(f'آخرین کندل داده‌شده: {sig["timestamp"]} | EMA20={sig["ema20"]:.6g} | EMA50={sig["ema50"]:.6g} | ATR={sig["atr"]:.6g}')
            ind = indicators(df)
            st.line_chart(ind[["Close","EMA20","EMA50"]])
            st.dataframe(ind.tail(15), use_container_width=True)
        except Exception as e: st.error(f"خطا: {e}")
    else:
        st.info("برای دریافت آخرین داده و تحلیل، دکمه را بزنید.")
with tab2:
    st.write("بک‌تست با ورود در بازشدن کندل بعدی، کارمزد و لغزش قیمت فرضی.")
    st.caption("اگر حد ضرر و هدف در یک کندل لمس شوند، فرض محافظه‌کارانه این است که حد ضرر زودتر اجرا شده است.")
    if st.button("اجرای بک‌تست", type="primary"):
        try:
            df = load_data()
            metrics,trades,equity = backtest(df, fee, slip, rr, atr_mult, risk_pct)
            st.subheader("نتایج")
            cols = st.columns(4)
            for i,(k,v) in enumerate(metrics.items()):
                val = f"{v:,.2f}" if isinstance(v,(float,int)) else str(v)
                cols[i%4].metric(k,val)
            if len(equity):
                st.subheader("منحنی سرمایه")
                st.line_chart(equity.set_index("time")[["equity"]])
                st.line_chart(equity.set_index("time")[["drawdown_pct"]])
            if len(trades):
                st.subheader("فهرست معاملات")
                st.dataframe(trades, use_container_width=True)
                st.download_button("دانلود معاملات CSV", trades.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="backtest_trades.csv", mime="text/csv")
            else: st.info("در بازه داده‌شده معامله‌ای مطابق قوانین پیدا نشد.")
        except Exception as e: st.error(f"خطا در بک‌تست: {e}")
with tab3:
    st.markdown("""
### منطق نسخه ۲
- روند: EMA20 در مقایسه با EMA50
- فیلتر مومنتوم: RSI(14)
- فاصله حد ضرر: ضریب ATR(14)
- حد سود: نسبت سود به ریسک انتخابی
- حجم فرضی: بر اساس درصد ریسک انتخابی از سرمایه فرضی ۱۰٬۰۰۰ واحدی

### محدودیت‌ها
- داده کریپتو از کندل‌های عمومی Binance از طریق CCXT دریافت می‌شود.
- داده فارکس از Yahoo Finance و کتابخانه yfinance است؛ منبع رسمی اجرای معاملات نیست و ممکن است تأخیر/کمبود داده داشته باشد.
- این بک‌تست ساده است؛ funding فیوچرز، swap، spread واقعی، شکاف قیمت، نقدشوندگی و محدودیت‌های بروکر را کامل مدل نمی‌کند.
- نتایج به نماد، بازه داده، کارمزد و پارامترها حساس‌اند. از بهینه‌سازی افراطی روی گذشته پرهیز کنید.
- سیگنال‌ها خودکار اجرا نمی‌شوند. کلید API خصوصی لازم نیست و نباید وارد شود.
- قبل از استفاده واقعی، داده را بررسی، استراتژی را خارج از نمونه آزمایش و چند هفته در دمو ارزیابی کنید.
""")
