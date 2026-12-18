import streamlit as st
import pandas as pd
from core.data import fetch_crypto,fetch_forex_yahoo,SUPPORTED_PUBLIC_EXCHANGES
from core.independent_data import load_ohlcv_csv, compare_ohlcv_sources
from core.engine import latest_signal,backtest,position_size,multi_timeframe_analysis,portfolio_backtest
from core.agents import analyze
from core.paper import PaperAccount
from core.paper_store import load_paper_account, save_paper_account
from core.paper_cycle import run_paper_cycle
from core.paper_reporting import daily_paper_report
from core.performance import performance_diagnostics
from core.scanner import scan_crypto
from core.news import fetch_headlines
from core.quality import inspect_ohlcv
from core.exchange import fetch_funding_history, fetch_contract_specs
from core.futures_margin import estimate_tiered_isolated_liquidation
from core.two_leg_liquidity import evaluate_two_leg_liquidity_setup
from core.validation import (walk_forward_validation, monte_carlo_trades,
                              trade_risk_metrics, optimize_train_then_test,
                              parameter_sensitivity, regime_performance,
                              classify_market_regime, adaptive_regime_guidance, adaptive_strategy_decision, detect_regime_shift, compare_market_matrix, walk_forward_strategy_selection, overfit_diagnostics, compare_strategy_universe)
st.set_page_config(page_title='AI Trading Assistant',page_icon='📈',layout='wide')
st.title('دستیار هوشمند تحلیل و تمرین معامله‌گری')
st.warning('نسخه پژوهشی است؛ سفارش واقعی و کلید خصوصی وجود ندارد. بایننس به‌دلیل محدودیت ایران پشتیبانی پیش‌فرض نیست. فقط ارائه‌دهنده‌ای را انتخاب کن که استفاده از خدماتش برای محل اقامتت طبق شرایط رسمی مجاز باشد؛ این فهرست تضمین دسترسی یا مجازبودن نیست.')
with st.sidebar:
    market=st.selectbox('بازار',['Crypto Spot','Crypto Futures (data only)','Forex'])
    provider_id = st.selectbox('منبع داده عمومی کریپتو', [''] + list(SUPPORTED_PUBLIC_EXCHANGES), format_func=lambda x: 'انتخاب ارائه‌دهنده' if not x else SUPPORTED_PUBLIC_EXCHANGES[x], disabled=market=='Forex')
    st.caption('انتخاب منبع فقط برای داده عمومی است؛ پیش از استفاده، محدودیت‌های جغرافیایی و شرایط رسمی همان ارائه‌دهنده را بررسی کن. هیچ راهکار دورزدن محدودیت در برنامه وجود ندارد.')
    if provider_id == 'toobit':
        st.info('Toobit برای داده عمومی قابل انتخاب است. طبق FAQ رسمی، API sandbox/testnet خارجی اختصاصی ندارد؛ رابط Futures Demo داخل وب‌سایت/اپ با Paper Trading محلی این برنامه یکی نیست. این نسخه هیچ سفارش API (حتی دمو) ارسال نمی‌کند.')
    symbol=st.selectbox('نماد',['BTC/USDT','ETH/USDT','SOL/USDT','BNB/USDT','XRP/USDT'] if market!='Forex' else ['EUR/USD','GBP/USD','USD/JPY','AUD/USD'])
    tf=st.selectbox('تایم‌فریم',['15m','1h','4h','1d'],index=1)
    rr=st.slider('Risk/Reward',1.0,4.0,2.0,.25); atr=st.slider('ATR stop multiplier',.75,3.0,1.5,.25)
    risk=st.slider('ریسک هر معامله (%)',.25,2.0,1.0,.25)
    capital=st.number_input('سرمایه فرضی',min_value=100.0,value=10000.0,step=500.0)
    leverage=st.slider('اهرم فرضی (فقط برای محاسبه ریسک)',1,20,3) if 'Futures' in market else 1

st.subheader('ورود داده مستقل از صرافی')
uploaded_csv = st.file_uploader('فایل CSV کندل‌ها (timestamp, Open, High, Low, Close, Volume)', type=['csv'])
st.caption('فایل CSV می‌تواند داده تاریخی باشد؛ زمان‌ها به UTC تبدیل می‌شوند و داده‌های تکراری، ناقص یا دارای OHLC نامعتبر رد می‌شوند.')
with st.expander('مقایسه دو منبع داده با فایل CSV'):
    compare_csv_a = st.file_uploader('فایل منبع اول', type=['csv'], key='compare_a')
    compare_csv_b = st.file_uploader('فایل منبع دوم', type=['csv'], key='compare_b')
    compare_tolerance = st.number_input('حداکثر اختلاف مجاز قیمت بسته‌شدن (%)', min_value=0.0, max_value=10.0, value=0.5, step=0.1)
    if st.button('مقایسه منابع CSV'):
        try:
            if not compare_csv_a or not compare_csv_b:
                raise ValueError('هر دو فایل مقایسه باید بارگذاری شوند.')
            comparison = compare_ohlcv_sources({'منبع اول': load_ohlcv_csv(compare_csv_a.getvalue()), 'منبع دوم': load_ohlcv_csv(compare_csv_b.getvalue())}, price_tolerance_pct=compare_tolerance)
            st.write(comparison)
            if comparison['within_tolerance'] is False: st.warning('اختلاف قیمت منابع از آستانه تعیین‌شده بیشتر است؛ داده‌ها را بدون بررسی با هم ترکیب نکن.')
        except Exception as exc:
            st.error(str(exc))
@st.cache_data(ttl=120)
def load(m,s,t,provider=''):
    if m.startswith('Crypto'):
        if not provider:
            raise ValueError('ابتدا یک ارائه‌دهنده داده را انتخاب کن و شرایط جغرافیایی آن را بررسی کن.')
        return fetch_crypto(s,t,500,'future' if 'Futures' in m else 'spot',exchange_id=provider)
    return fetch_forex_yahoo(s.replace('/','')+'=X','1h' if t in ('15m','1h') else '1d','730d')
if st.button('دریافت داده و تحلیل',type='primary'):
    try:
        with st.spinner('در حال آماده‌سازی داده‌ها...'):
            if uploaded_csv is not None:
                df = load_ohlcv_csv(uploaded_csv.getvalue())
                st.info('منبع داده: فایل CSV مستقل از صرافی')
            else:
                df=load(market,symbol,tf,provider_id)
        freshness_limit = {'15m': '45min', '1h': '3h', '4h': '10h', '1d': '3d'}.get(tf) if market.startswith('Crypto') else None
        quality = inspect_ohlcv(df, timeframe=tf if market.startswith('Crypto') else None, max_age=freshness_limit)
        st.subheader('کنترل کیفیت داده')
        st.write({'تعداد کندل': quality['rows'], 'آخرین کندل UTC': quality['last_timestamp'],
                  'کندل‌های احتمالا جامانده': quality['missing_candles'],
                  'timestamp تکراری': quality['duplicate_timestamps']})
        for warning in quality['warnings']: st.warning(warning)
        if not quality['valid']:
            raise ValueError('داده بازار از کنترل کیفیت عبور نکرد: ' + '; '.join(quality['errors']))
        sig=latest_signal(df,rr,atr)
        mtf = None
        a,b,c=st.columns(3); a.metric('سیگنال اولیه (پیشنهادی)',sig['signal']); b.metric('قیمت مرجع',f"{sig['entry']:.6g}"); c.metric('RSI',f"{sig['rsi']:.1f}")
        st.write('**توضیح:**',sig['reason'])
        if sig['signal']!='WAIT':
            st.write({'حدضرر':sig['stop'],'هدف':sig['target']})
            plan=position_size(capital,sig['entry'],sig['stop'],risk,leverage)
            st.caption('این صرفاً محاسبه اندازه موقعیت فرضی است؛ تا عبور از ارزیابی چندفیلتره، سیگنال مجوز معامله محسوب نمی‌شود.')
            st.write({'حجم فرضی':plan.quantity,'ارزش اسمی فرضی':plan.notional,'ریسک نقدی تقریبی':plan.risk_cash})
            if 'Futures' in market:
                with st.expander('برآورد پیشرفته مارجین ایزوله (آموزشی)'):
                    st.warning('نرخ مارجین نگهداری و مبلغ نگهداری را باید از مشخصات رسمی همان قرارداد Toobit/ارائه‌دهنده وارد کنی. مقدارهای پیش‌فرض صرفاً نمونه‌اند و قیمت لیکوییدیشن رسمی نیستند.')
                    mmr_pct = st.number_input('نرخ مارجین نگهداری فرضی (%)', min_value=0.0, max_value=50.0, value=0.5, step=0.1, key='tiered_mmr')
                    maintenance_amount = st.number_input('مبلغ نگهداری فرضی (واحد ارز تسویه)', min_value=0.0, value=0.0, step=1.0, key='tiered_maintenance_amount')
                    close_fee_pct = st.number_input('کارمزد بستن فرضی (%)', min_value=0.0, max_value=5.0, value=0.06, step=0.01, key='tiered_close_fee')
                    funding_paid = st.number_input('فاندینگ تجمعی پرداخت‌شده (+) / دریافت‌شده (-)', value=0.0, step=0.1, key='tiered_funding_paid')
                    try:
                        liq = estimate_tiered_isolated_liquidation(
                            sig['entry'], sig['signal'], plan.quantity, leverage,
                            [{'max_notional': None, 'maintenance_margin_rate': mmr_pct / 100,
                              'maintenance_amount': maintenance_amount}],
                            close_fee_rate=close_fee_pct / 100, funding_paid=funding_paid)
                        st.metric('قیمت لیکوییدیشن تخمینی', f"{liq['estimated_liquidation_price']:.8g}")
                        st.caption('مدل خطیِ تسویه‌شونده با ارز مظنه؛ یک سطح مارجین، بر مبنای ارزش اسمی ورود. جدول پلکانی، funding آینده، cross margin، mark-price rules و فرمول اختصاصی صرافی در این تخمین پوشش داده نمی‌شود.')
                    except ValueError as margin_error:
                        st.error(f'برآورد انجام نشد: {margin_error}')
        if market.startswith('Crypto'):
            try:
                higher = {tf: df}
                for higher_tf in (['4h','1d'] if tf in ('15m','1h') else ['1d']):
                    higher[higher_tf] = load(market,symbol,higher_tf,provider_id)
                mtf=multi_timeframe_analysis(higher)
                st.subheader('هم‌جهتی تایم‌فریم‌ها')
                st.write({'اجماع':mtf['consensus'],'میزان توافق':f"{mtf['agreement']:.0%}"})
                st.dataframe(pd.DataFrame(mtf['timeframes']).T,use_container_width=True)
            except Exception as mtf_error:
                st.info(f'تحلیل چندتایم‌فریمی کامل نشد: {mtf_error}')
        team=analyze(df,symbol,quality=quality,mtf=mtf)
        st.subheader('ارزیابی چندفیلتره سیگنال')
        review=team['review']
        st.metric('نتیجه ارزیابی', review['decision'], f"امتیاز فیلترها: {review['score']}/100")
        st.dataframe(pd.DataFrame(review['checks']), use_container_width=True)
        for reason in review['reasons']: st.warning(reason)
        st.subheader('گزارش نقش‌های تحلیلی (قواعد شفاف، نه مدل زبانی)')
        for role,msg in team['agents'].items(): st.write(f'**{role}:** {msg}')
        st.line_chart(df[['Close']].tail(250))
        st.session_state['last_df']=df
        st.session_state.pop('last_trades', None)
    except Exception as e: st.error(str(e))
st.divider(); st.subheader('اسکنر چندنمادی کریپتو')
auto_discover = st.checkbox('کشف خودکار نمادهای فعال و نقدشونده بازار', value=True)
scan_symbols = st.multiselect('نمادهای اسکن دستی', ['BTC/USDT','ETH/USDT','SOL/USDT','BNB/USDT','XRP/USDT','ADA/USDT','DOGE/USDT'], default=['BTC/USDT','ETH/USDT','SOL/USDT'])
scan_min_volume = st.number_input('حداقل گردش معاملات ۲۴ساعته (USDT)', min_value=0, value=5000000, step=1000000)
scan_top_n = st.slider('حداکثر تعداد نمادهای کشف‌شده', min_value=5, max_value=100, value=40, step=5)
scan_mtf_tfs = st.multiselect('تایم‌فریم‌های تأییدکننده اسکن', ['15m','1h','4h','1d'], default=['1h','4h','1d'], key='scan_mtf_tfs')
if st.button('اجرای اسکن بازار'):
    try:
        selected_symbols = None if auto_discover else scan_symbols
        if not auto_discover and not scan_symbols:
            st.error('حداقل یک نماد انتخاب کن یا کشف خودکار را فعال نگه دار.')
        else:
            with st.spinner('در حال کشف بازار و اسکن سیگنال‌ها...'):
                results=scan_crypto(selected_symbols, tf, 'future' if 'Futures' in market else 'spot',
                                    min_quote_volume=scan_min_volume, top_n=scan_top_n,
                                    timeframes=scan_mtf_tfs or [tf], exchange_id=provider_id)
            st.session_state['last_scan_results'] = results
            st.caption(f'تعداد نمادهای بررسی‌شده: {len(results)} | امتیاز رتبه‌بندی یک معیار پژوهشی است، نه احتمال سود؛ پوشش تایم‌فریم ناقص با وضعیت PARTIAL مشخص می‌شود.')
            st.dataframe(pd.DataFrame(results),use_container_width=True)
    except Exception as e: st.error(str(e))

st.divider(); st.subheader('تخصیص سرمایه مشترک بین سیگنال‌های اسکن‌شده')
st.caption('سیگنال‌های LONG/SHORT اسکن اخیر را بر اساس امتیاز رتبه‌بندی می‌کند و با سقف ریسک کل، تعداد پوزیشن و اکسپوژر، حجم پیشنهادی می‌سازد؛ هیچ سفارشی اجرا نمی‌شود.')
if 'last_scan_results' not in st.session_state:
    st.info('ابتدا اسکن بازار را اجرا کن تا نامزدهای تخصیص سرمایه ایجاد شوند.')
else:
    allocation_risk = st.slider('ریسک هدف هر موقعیت در تخصیص (%)', 0.25, 2.0, 0.75, 0.25, key='allocation_risk')
    allocation_leverage = st.slider('اهرم فرضی تخصیص', 1, 10, 1, key='allocation_leverage')
    if st.button('محاسبه تخصیص سرمایه مشترک'):
        allocation_candidates = []
        for row in st.session_state['last_scan_results']:
            side = row.get('signal')
            if side not in ('LONG', 'SHORT') or row.get('status', '').startswith('PARTIAL'):
                continue
            entry = float(row['close']); distance = float(row['atr']) * atr
            if distance <= 0: continue
            allocation_candidates.append({'symbol': row['symbol'], 'side': side,
                'entry': entry, 'stop': entry-distance if side == 'LONG' else entry+distance,
                'score': float(row.get('rank_score', 0.0))})
        try:
            allocation = allocate_portfolio_candidates(
                capital, allocation_candidates,
                limits=PortfolioLimits(max_positions=int(max_positions),
                    max_total_risk_pct=float(max_total_risk),
                    max_gross_exposure_pct=float(max_gross),
                    max_symbol_exposure_pct=100.0,
                    max_daily_loss_pct=float(max_daily_loss),
                    max_directional_correlation=float(max_corr)),
                risk_per_trade_pct=float(allocation_risk),
                max_leverage=float(allocation_leverage))
            st.write('**موقعیت‌های پذیرفته‌شده**')
            st.dataframe(pd.DataFrame(allocation['allocations']), use_container_width=True)
            st.write('**نامزدهای ردشده**')
            st.dataframe(pd.DataFrame(allocation['rejected']), use_container_width=True)
            st.json({'ریسک باز کل (%)': allocation['portfolio']['total_open_risk_pct'],
                     'اکسپوژر ناخالص (%)': allocation['portfolio']['gross_exposure_pct'],
                     'تعداد موقعیت پذیرفته‌شده': len(allocation['allocations'])})
            st.download_button('دانلود گزارش تخصیص CSV',
                pd.DataFrame(allocation['allocations']).to_csv(index=False).encode('utf-8-sig'),
                'shared_capital_allocation.csv')
        except Exception as allocation_error:
            st.error(str(allocation_error))
st.divider(); st.subheader('بک‌تست پرتفوی چندنمادی با سرمایه مشترک')
st.caption('این موتور معاملات چند نماد را روی خط زمانی مشترک شبیه‌سازی می‌کند؛ موجودی و ریسک بین نمادها مشترک است. در حالت فیوچرز می‌توان تاریخچه واقعی فاندینگ را نیز دریافت و در جریان نقدی معاملات اعمال کرد. این مدل هنوز مارجین پلکانی و قیمت لیکوییدیشن اختصاصی صرافی را شبیه‌سازی نمی‌کند.')
if market.startswith('Crypto'):
    portfolio_symbols = st.multiselect('نمادهای پرتفوی', ['BTC/USDT','ETH/USDT','SOL/USDT','BNB/USDT','XRP/USDT','ADA/USDT','DOGE/USDT'], default=['BTC/USDT','ETH/USDT','SOL/USDT'], key='portfolio_bt_symbols')
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1: portfolio_risk = st.number_input('ریسک هر موقعیت (%)', .1, 5.0, 1.0, .1, key='portfolio_bt_risk')
    with pcol2: portfolio_risk_cap = st.number_input('سقف ریسک باز کل (%)', .25, 25.0, 3.0, .25, key='portfolio_bt_risk_cap')
    with pcol3: portfolio_exposure = st.number_input('سقف اکسپوژر ناخالص (%)', 10.0, 1000.0, 200.0, 10.0, key='portfolio_bt_exposure')
    portfolio_max_positions = st.number_input('حداکثر معاملات هم‌زمان', 1, 20, 3, key='portfolio_bt_maxpos')
    use_historical_funding = st.checkbox('دریافت و اعمال تاریخچه فاندینگ از منبع انتخاب‌شده (فقط فیوچرز)', value=True, disabled=not market.startswith('Crypto Futures'), key='portfolio_use_funding')
    if st.button('اجرای بک‌تست پرتفوی مشترک'):
        if len(portfolio_symbols) < 2:
            st.error('برای بک‌تست پرتفوی حداقل دو نماد انتخاب کن.')
        else:
            try:
                with st.spinner('دریافت داده‌های هم‌زمان و اجرای شبیه‌سازی پرتفوی...'):
                    portfolio_frames = {sym: load(market, sym, tf, provider_id) for sym in portfolio_symbols}
                    funding_data = {}
                    contract_specs = []
                    if market.startswith('Crypto Futures') and use_historical_funding:
                        for sym, frame in portfolio_frames.items():
                            since_ms = int(pd.Timestamp(frame.index.min()).timestamp() * 1000)
                            funding_symbol = sym
                            funding_data[sym] = fetch_funding_history(provider_id, funding_symbol, since=since_ms, limit=1000)
                            contract_specs.append(fetch_contract_specs(provider_id, funding_symbol))
                    pm, pt, pe = portfolio_backtest(
                        portfolio_frames, initial_capital=capital, risk_pct=portfolio_risk,
                        max_positions=int(portfolio_max_positions),
                        max_total_risk_pct=portfolio_risk_cap,
                        max_gross_exposure_pct=portfolio_exposure,
                        rr=rr, atr_mult=atr, fee_rate=.0006, slippage=.0003,
                        leverage=leverage, funding_events=funding_data)
                st.session_state['last_portfolio_trades'] = pt
                st.session_state['last_portfolio_equity'] = pe
                st.subheader('نتایج پرتفوی')
                st.json(pm)
                if contract_specs:
                    st.write('**مشخصات قراردادهای دریافت‌شده از منبع انتخاب‌شده**')
                    st.dataframe(pd.DataFrame(contract_specs), use_container_width=True)
                st.line_chart(pe.set_index('time')[['equity']])
                st.write('**معاملات بسته‌شده**'); st.dataframe(pt, use_container_width=True)
                st.download_button('دانلود معاملات پرتفوی CSV', pt.to_csv(index=False).encode('utf-8-sig'), 'portfolio_backtest_trades.csv')
                st.download_button('دانلود منحنی سرمایه CSV', pe.to_csv(index=False).encode('utf-8-sig'), 'portfolio_backtest_equity.csv')
            except Exception as portfolio_error:
                st.error(f'بک‌تست پرتفوی اجرا نشد: {portfolio_error}')
else:
    st.info('بک‌تست پرتفوی چندنمادی فعلاً برای داده‌های کریپتو فعال است.')

st.divider(); st.subheader('مقایسه هم‌زمان نمادها و تایم‌فریم‌ها')
st.caption('هر ترکیب نماد/تایم‌فریم بک‌تست مستقلی با سرمایه فرضی یکسان دارد؛ نتایج، پرتفوی مشترک یا سود قابل تحقق هم‌زمان نیستند.')
if market.startswith('Crypto'):
    matrix_symbols = st.multiselect('نمادهای مقایسه', ['BTC/USDT','ETH/USDT','SOL/USDT','BNB/USDT','XRP/USDT','ADA/USDT','DOGE/USDT'], default=['BTC/USDT','ETH/USDT','SOL/USDT'], key='matrix_symbols')
    matrix_tfs = st.multiselect('تایم‌فریم‌های مقایسه', ['15m','1h','4h','1d'], default=['1h','4h','1d'], key='matrix_tfs')
    if st.button('اجرای مقایسه چندنمادی / چندتایم‌فریمی'):
        if not matrix_symbols or not matrix_tfs:
            st.error('حداقل یک نماد و یک تایم‌فریم انتخاب کن.')
        elif len(matrix_symbols) * len(matrix_tfs) > 12:
            st.error('برای کنترل زمان و تعداد درخواست‌ها، حداکثر ۱۲ ترکیب در هر اجرا مجاز است.')
        else:
            datasets = {}
            fetch_errors = []
            with st.spinner('در حال دریافت و ارزیابی داده‌های بازار...'):
                for matrix_symbol in matrix_symbols:
                    for matrix_tf in matrix_tfs:
                        label = f'{matrix_symbol} | {matrix_tf}'
                        try:
                            datasets[label] = load(market, matrix_symbol, matrix_tf, provider_id)
                        except Exception as fetch_error:
                            fetch_errors.append({'Market / timeframe': label, 'Error': str(fetch_error)})
            if datasets:
                matrix_report = compare_market_matrix(
                    datasets, initial_capital=capital, risk_pct=risk,
                    rr=rr, atr_mult=atr, fee_rate=0.0006,
                    slippage=0.0003, leverage=leverage)
                st.dataframe(matrix_report, use_container_width=True)
                st.download_button('دانلود مقایسه CSV', matrix_report.to_csv(index=False).encode('utf-8-sig'), 'market_matrix_comparison.csv')
            if fetch_errors:
                st.warning('برخی بازارها داده ندادند؛ خطاها در زیر آمده‌اند.')
                st.dataframe(pd.DataFrame(fetch_errors), use_container_width=True)
else:
    st.info('مقایسه ماتریسی در این نسخه برای بازار کریپتو فعال است؛ منبع فارکس فعلی محدودیت تایم‌فریم و کیفیت تاریخی دارد.')

st.divider(); st.subheader('آزمایش خانواده استراتژی‌ها و اصلاح آزمون‌های متعدد')
st.caption('هر استراتژی روی هر مجموعه نماد/تایم‌فریم جداگانه بک‌تست می‌شود. آزمون علامت دقیق و اصلاح Holm فقط غربال آماری اکتشافی‌اند؛ وابستگی زمانی معاملات و هم‌بستگی بازارها می‌تواند اعتبار p-value را کاهش دهد.')
if market.startswith('Crypto'):
    universe_strategies = st.multiselect('استراتژی‌های مقایسه', ['trend_following', 'mean_reversion'], default=['trend_following', 'mean_reversion'], key='universe_strategies')
    universe_min_trades = st.number_input('حداقل معاملات برای آزمون آماری', 5, 200, 20, key='universe_min_trades')
    if st.button('اجرای آزمایش خانواده استراتژی‌ها'):
        if not matrix_symbols or not matrix_tfs or not universe_strategies:
            st.error('نماد، تایم‌فریم و حداقل یک استراتژی انتخاب کن.')
        elif len(matrix_symbols) * len(matrix_tfs) * len(universe_strategies) > 100:
            st.error('حداکثر ۱۰۰ ترکیب استراتژی/نماد/تایم‌فریم مجاز است.')
        else:
            universe_data = {}
            universe_errors = []
            with st.spinner('دریافت داده و اجرای بک‌تست‌های مستقل...'):
                for sym in matrix_symbols:
                    for timeframe in matrix_tfs:
                        label = f'{sym} | {timeframe}'
                        try:
                            universe_data[label] = load(market, sym, timeframe, provider_id)
                        except Exception as exc:
                            universe_errors.append({'Dataset': label, 'Error': str(exc)})
            if universe_data:
                try:
                    universe_report, universe_summary = compare_strategy_universe(
                        universe_data, strategies=tuple(universe_strategies),
                        initial_capital=capital, risk_pct=risk, rr=rr,
                        atr_mult=atr, leverage=leverage,
                        min_trades_for_inference=int(universe_min_trades))
                    st.json(universe_summary)
                    st.dataframe(universe_report, use_container_width=True)
                    st.download_button('دانلود گزارش خانواده استراتژی‌ها CSV',
                        universe_report.to_csv(index=False).encode('utf-8-sig'),
                        'strategy_universe_holm_report.csv')
                except Exception as exc:
                    st.error(f'آزمایش خانواده استراتژی‌ها ناموفق بود: {exc}')
            if universe_errors:
                st.warning('داده برخی مجموعه‌ها دریافت نشد.')
                st.dataframe(pd.DataFrame(universe_errors), use_container_width=True)
else:
    st.info('این آزمایش در حال حاضر برای داده‌های کریپتو فعال است.')

st.divider(); st.subheader('تیترهای خبری و احساسات پایه')
if st.button('دریافت تیترهای RSS'):
    try:
        news=fetch_headlines(); st.dataframe(pd.DataFrame(news),use_container_width=True)
        st.caption('احساسات فقط بر اساس واژگان تیتر است؛ تحلیل معنایی، راستی‌آزمایی خبر یا سیگنال معامله نیست.')
    except Exception as e: st.error(str(e))

if 'last_df' in st.session_state:
    st.divider(); st.subheader('ستاپ دو لگ + نقدینگی + تأیید کندلی (نسخه پژوهشی)')
    st.caption('این ماژول بر اساس اجزای قابل‌تشخیص در ویدئوی ارسالی ساخته شده است. آستانه‌های عددی، برداشت مهندسی و قابل تنظیم‌اند؛ وین‌ریت ۹۰٪ و سودآوری تأیید نشده‌اند. ابتدا فقط روی داده تاریخی/دمو ارزیابی شود.')
    with st.expander('تنظیمات ستاپ دو لگ', expanded=True):
        tl1, tl2, tl3 = st.columns(3)
        with tl1: tl_min_ratio = st.number_input('حداقل نسبت اندازه لگ دوم به اول', 0.1, 2.0, 0.5, 0.1, key='tl_min_ratio')
        with tl2: tl_max_ratio = st.number_input('حداکثر نسبت اندازه لگ دوم به اول', 0.2, 3.0, 1.8, 0.1, key='tl_max_ratio')
        with tl3: tl_target_r = st.number_input('هدف اول بر حسب R', 0.25, 5.0, 1.0, 0.25, key='tl_target_r')
        if st.button('بررسی ستاپ دو لگ روی آخرین کندل'):
            try:
                tl_result = evaluate_two_leg_liquidity_setup(
                    st.session_state['last_df'], min_leg_ratio=float(tl_min_ratio),
                    max_leg_ratio=float(tl_max_ratio), target_r=float(tl_target_r))
                st.session_state['last_two_leg_result'] = tl_result
            except Exception as tl_error:
                st.error(f'بررسی ستاپ ناموفق بود: {tl_error}')
        if 'last_two_leg_result' in st.session_state:
            tl_result = st.session_state['last_two_leg_result']
            st.metric('وضعیت ستاپ', tl_result.get('side') or 'WAIT', tl_result.get('status', 'WAIT'))
            st.write(tl_result.get('reason', ''))
            if tl_result.get('side'):
                st.write({'ورود پژوهشی': tl_result.get('entry'), 'حد ضرر': tl_result.get('stop_loss'), 'هدف اول (TP1)': tl_result.get('tp1'), 'زمان کندل': tl_result.get('timestamp')})
            if tl_result.get('checks'):
                st.dataframe(pd.DataFrame(tl_result['checks']), use_container_width=True)
            st.warning('این خروجی صرفاً سیگنال پژوهشی است؛ سفارش‌گذاری غیرفعال است. برای تأیید کامل باید بک‌تست تاریخی و آزمون خارج از نمونه مخصوص همین ستاپ اجرا شود.')
    st.divider(); st.subheader('بک‌تست تاریخی')
    fee=st.number_input('کارمزد هر سمت (درصد)',0.0,.5,.06,.01)/100
    slip=st.number_input('لغزش هر سمت (درصد)',0.0,.5,.03,.01)/100
    if st.button('اجرای بک‌تست'):
        try:
            metrics,trades,equity=backtest(st.session_state['last_df'],capital,risk,rr,atr,fee,slip,leverage)
            st.session_state['last_trades'] = trades.copy()
            st.json(metrics)
            st.subheader('معیارهای بازده تعدیل‌شده با ریسک')
            st.json(trade_risk_metrics(trades, capital))
            diagnostics = performance_diagnostics(st.session_state['last_df'], trades, equity, capital, metrics['Final equity'])
            st.subheader('گزارش جامع عملکرد و مقایسه با Buy & Hold')
            st.json(diagnostics['summary'])
            st.caption('Sharpe و Sortino به‌صورت per-bar هستند و سالانه‌سازی نشده‌اند. Buy & Hold معیار ناخالص و صرفاً مقایسه‌ای است؛ هزینه، funding و سود تقسیمی را لحاظ نمی‌کند.')
            st.subheader('عملکرد در رژیم‌های مختلف بازار')
            st.dataframe(diagnostics['regime_performance'], use_container_width=True)
            st.download_button('دانلود گزارش جامع عملکرد JSON', __import__('json').dumps(diagnostics['summary'], ensure_ascii=False, indent=2, default=str).encode('utf-8'), 'performance_diagnostics.json')
            if len(equity): st.line_chart(equity.set_index('time')[['equity']]); st.line_chart(equity.set_index('time')[['drawdown_pct']])
            if len(trades): st.dataframe(trades,use_container_width=True); st.download_button('دانلود معاملات CSV',trades.to_csv(index=False).encode('utf-8-sig'),'trades.csv')
            st.subheader('آزمون متوالی خارج از نمونه با پارامتر ثابت')
            wf1, wf2, wf3 = st.columns(3)
            with wf1: wf_train = st.number_input('تاریخچه اولیه کنارگذاشته‌شده (کندل)', 60, 5000, 180, 20)
            with wf2: wf_test = st.number_input('طول پنجره آزمون (کندل)', 60, 2000, 100, 10)
            with wf3: wf_step = st.number_input('گام حرکت (کندل)', 1, 2000, 100, 10)
            if st.button('اجرای آزمون خارج از نمونه'):
                try:
                    folds, summary = walk_forward_validation(st.session_state['last_df'], int(wf_train), int(wf_test), int(wf_step), capital, risk, rr, atr, fee, slip, leverage)
                    st.json(summary); st.dataframe(folds, use_container_width=True)
                    st.download_button('دانلود گزارش آزمون' , folds.to_csv(index=False).encode('utf-8-sig'), 'walk_forward.csv')
                except Exception as wf_error: st.error(str(wf_error))
            st.subheader('Monte Carlo روی معاملات بسته‌شده')
            mc1, mc2 = st.columns(2)
            with mc1:
                sims = st.select_slider('تعداد شبیه‌سازی', options=[500, 1000, 2000, 5000, 10000], value=2000)
            with mc2:
                mc_method = st.selectbox('روش بازنمونه‌گیری', ['iid', 'block'], format_func=lambda x: 'تصادفی مستقل (IID)' if x == 'iid' else 'بلوک‌های متوالی (Block)')
            mc_block = st.number_input('طول بلوک معاملات (فقط روش Block)', 1, 50, 5)
            if st.button('اجرای Monte Carlo'):
                try:
                    st.json(monte_carlo_trades(trades, capital, int(sims), method=mc_method, block_size=int(mc_block)))
                except Exception as mc_error: st.error(str(mc_error))
            st.subheader('انتخاب پارامتر روی داده آموزشی و آزمون روی داده دست‌نخورده')
            opt_fraction = st.slider('سهم داده آموزشی (%)', 50, 90, 70, 5) / 100
            opt_min_trades = st.number_input('حداقل معاملات در داده آموزشی', 1, 100, 5)
            if st.button('اجرای بهینه‌سازی کنترل‌شده'):
                try:
                    grid, holdout_report = optimize_train_then_test(
                        st.session_state['last_df'], train_fraction=opt_fraction,
                        initial_capital=capital, risk_pct=risk, fee_rate=fee,
                        slippage=slip, leverage=leverage,
                        min_train_trades=int(opt_min_trades))
                    st.json(holdout_report)
                    st.subheader('هشدارهای بیش‌برازش و شکنندگی نتیجه')
                    st.json(holdout_report.get('Overfit diagnostics', {}))
                    st.dataframe(grid, use_container_width=True)
                    st.download_button('دانلود جدول پارامترها', grid.to_csv(index=False).encode('utf-8-sig'), 'parameter_training_grid.csv')
                    st.warning('پارامترها فقط با بخش آموزشی انتخاب شده‌اند. با مشاهده نتیجه آزمون و تغییر مجدد پارامترها، بخش آزمون دیگر دست‌نخورده محسوب نمی‌شود.')
                except Exception as opt_error: st.error(str(opt_error))
            st.subheader('تحلیل حساسیت پارامترها در چند پنجره خارج از نمونه')
            st.caption('تمام ترکیب‌ها روی پنجره‌های زمانی یکسان سنجیده می‌شوند؛ رتبه‌بندی توصیفی است و انتخاب بهترین ردیف پس از بررسی چندین ترکیب می‌تواند بیش‌برازش ایجاد کند.')
            if st.button('اجرای تحلیل حساسیت پارامترها'):
                try:
                    sensitivity = parameter_sensitivity(
                        st.session_state['last_df'], warmup_bars=int(wf_train),
                        test_bars=int(wf_test), step_bars=int(wf_step),
                        initial_capital=capital, risk_pct=risk, fee_rate=fee,
                        slippage=slip, leverage=leverage)
                    st.dataframe(sensitivity, use_container_width=True)
                    st.download_button('دانلود تحلیل حساسیت CSV', sensitivity.to_csv(index=False).encode('utf-8-sig'), 'parameter_sensitivity.csv')
                except Exception as sens_error: st.error(str(sens_error))
            st.subheader('تحلیل عملکرد در رژیم‌های بازار')
            st.caption('رژیم ورود هر معامله از آخرین کندل کامل‌شده پیش از ورود تعیین می‌شود تا قیمت بسته‌شدن کندل ورود باعث نگاه به آینده نشود.')
            regime_lookback = st.number_input('دوره شیب EMA200 (کندل)', 5, 100, 20, 5)
            regime_threshold = st.number_input('حداقل شیب EMA200 برای روند (%)', 0.0, 5.0, 0.5, 0.1)
            if st.button('تحلیل رژیم بازار و معاملات'):
                try:
                    regime_series = classify_market_regime(st.session_state['last_df'], int(regime_lookback), float(regime_threshold))
                    regime_counts = regime_series.value_counts(normalize=True).mul(100).round(2).rename('سهم کندل‌ها (%)').to_frame()
                    st.write('**توزیع رژیم در داده‌ها**'); st.dataframe(regime_counts, use_container_width=True)
                    if 'last_trades' in st.session_state:
                        regime_report = regime_performance(st.session_state['last_df'], st.session_state['last_trades'], int(regime_lookback), float(regime_threshold))
                        st.write('**عملکرد معاملات بک‌تست بر اساس رژیم زمان ورود**'); st.dataframe(regime_report, use_container_width=True)
                        st.download_button('دانلود گزارش رژیم‌ها CSV', regime_report.to_csv(index=False).encode('utf-8-sig'), 'market_regime_performance.csv')
                    else:
                        st.info('ابتدا بک‌تست را اجرا کن تا معاملات بسته‌شده برای تحلیل رژیمی در دسترس باشند.')
                except Exception as regime_error: st.error(str(regime_error))
            st.subheader('موتور تشخیص تغییر رژیم و تطبیق استراتژی')
            st.caption('رژیم تازه فقط پس از چند کندل متوالی تأیید می‌شود. در دوره انتقال، موتور WAIT می‌دهد؛ این بخش پژوهشی است و سفارش یا تغییر خودکار حجم انجام نمی‌دهد.')
            confirm_bars = st.slider('تعداد کندل تأیید تغییر رژیم', 2, 8, 3)
            vol_mult = st.slider('آستانه نوسان غیرعادی نسبت به میانه ATR', 1.2, 3.0, 1.5, 0.1)
            if st.button('اجرای موتور تطبیق استراتژی'):
                try:
                    adaptive = adaptive_strategy_decision(
                        st.session_state['last_df'], latest_signal(st.session_state['last_df'], rr, atr),
                        int(regime_lookback), float(regime_threshold), float(vol_mult), int(confirm_bars))
                    st.json(adaptive)
                    if adaptive['signal_status'] in ('WAIT_TRANSITION', 'WAIT_CONFLICT', 'WAIT'):
                        st.warning('سیگنال فعلاً تأیید نشده است؛ تا تکمیل شرایط، ورود انجام نده.')
                except Exception as adaptive_error: st.error(str(adaptive_error))
            st.subheader('انتخاب تطبیقی استراتژی با Walk-Forward')
            st.caption('در هر پنجره، فقط داده‌های گذشته برای انتخاب بین دنبال‌کننده روند و بازگشت به میانگین استفاده می‌شود؛ سپس استراتژی منتخب روی پنجره بعدی و دست‌نخورده آزموده می‌شود. این بخش سفارش واقعی اجرا نمی‌کند.')
            wf_select_train = st.number_input('تعداد کندل آموزش هر پنجره', 220, 5000, 240, 20, key='adaptive_wf_train')
            wf_select_test = st.number_input('تعداد کندل آزمون خارج از نمونه', 60, 2000, 120, 20, key='adaptive_wf_test')
            wf_select_step = st.number_input('گام حرکت پنجره', 20, 2000, 120, 20, key='adaptive_wf_step')
            wf_min_trades = st.number_input('حداقل معاملات لازم در آموزش', 1, 100, 3, key='adaptive_wf_min_trades')
            if st.button('اجرای انتخاب استراتژی Walk-Forward'):
                try:
                    wf_folds, wf_candidates, wf_summary = walk_forward_strategy_selection(
                        st.session_state['last_df'], int(wf_select_train), int(wf_select_test),
                        int(wf_select_step), capital, risk, rr, atr, fee, slip, leverage,
                        int(wf_min_trades))
                    st.write('**خلاصه آزمون خارج از نمونه**'); st.json(wf_summary)
                    st.write('**استراتژی منتخب و نتیجه هر پنجره آزمون**'); st.dataframe(wf_folds, use_container_width=True)
                    st.download_button('دانلود نتایج Walk-Forward', wf_folds.to_csv(index=False).encode('utf-8-sig'), 'adaptive_strategy_walk_forward.csv')
                    st.write('**عملکرد گزینه‌ها فقط در داده آموزشی**'); st.dataframe(wf_candidates, use_container_width=True)
                    st.download_button('دانلود جدول انتخاب آموزشی', wf_candidates.to_csv(index=False).encode('utf-8-sig'), 'adaptive_strategy_training_selection.csv')
                except Exception as selection_error: st.error(str(selection_error))
        except Exception as e: st.error(str(e))

# Portfolio risk gate + local paper execution (no exchange orders).
from core.risk import PortfolioLimits, assess_portfolio, allocate_portfolio_candidates
from core.adaptive_portfolio import build_regime_aware_portfolio, open_allocations_in_paper
from core.stress import stress_test_portfolio
if 'paper_account' not in st.session_state:
    st.session_state['paper_account'] = load_paper_account('paper_account.json', default_cash=10000.0)
paper = st.session_state['paper_account']
def persist_paper_account():
    save_paper_account(paper, 'paper_account.json')
with st.expander('آزمون فشار پرتفوی Paper (سناریوهای فرضی)'):
    st.caption('فقط پوزیشن‌های باز Paper بررسی می‌شوند؛ هیچ سفارشی ارسال یا پوزیشنی بسته نمی‌شود. Funding و هزینه‌ها بر اساس فرض سناریو هستند.')
    stress_equity = st.number_input('ارزش فعلی تقریبی حساب (شامل PnL شناور)', min_value=0.01, value=float(max(paper.starting_cash, 0.01)), step=100.0)
    stress_hours = st.number_input('مدت نگهداری فرضی برای Funding (ساعت)', min_value=0.0, value=24.0, step=8.0)
    stress_fee = st.number_input('کارمزد تیکر فرضی هر سمت (bps)', min_value=0.0, value=6.0, step=1.0)
    if st.button('اجرای آزمون فشار روی پوزیشن‌های باز Paper'):
        try:
            stress_report = stress_test_portfolio(
                equity=float(stress_equity),
                positions=list(paper.positions), holding_hours=stress_hours,
                taker_fee_bps=stress_fee)
            st.metric('بدترین سناریوی شبیه‌سازی‌شده', stress_report['worst_scenario'],
                      f"زیان/سود تخمینی: {stress_report['worst_estimated_net_pnl']:.2f}")
            st.dataframe(pd.DataFrame(stress_report['scenarios']), use_container_width=True)
            st.download_button('دانلود گزارش آزمون فشار JSON',
                __import__('json').dumps(stress_report, ensure_ascii=False, indent=2),
                'paper_portfolio_stress.json')
            st.warning('این خروجی تخمین سناریویی است، نه پیش‌بینی یا محاسبه رسمی لیکوییدیشن صرافی.')
        except Exception as stress_error:
            st.error(str(stress_error))
st.divider()
st.subheader('مدیریت ریسک پرتفوی و Paper Trading')
st.caption('این بخش فقط معاملات شبیه‌سازی‌شده را ثبت می‌کند و هیچ سفارشی به صرافی ارسال نمی‌کند.')
r1, r2, r3, r4 = st.columns(4)
with r1:
    max_positions = st.number_input('حداکثر پوزیشن هم‌زمان', 1, 20, 5)
with r2:
    max_total_risk = st.number_input('حداکثر ریسک باز کل (%)', .25, 20.0, 3.0, .25)
with r3:
    max_gross = st.number_input('حداکثر اکسپوژر ناخالص (%)', 10.0, 1000.0, 200.0, 10.0)
with r4:
    max_daily_loss = st.number_input('حداکثر زیان روزانه (%)', .25, 20.0, 3.0, .25)
correlation_guard = st.checkbox('جلوگیری از ورود به معاملات بیش‌ازحد هم‌بسته', value=True)
max_corr = st.slider('حداکثر هم‌بستگی جهت‌دار مجاز', 0.50, 1.00, 0.85, 0.05, disabled=not correlation_guard)
limits = PortfolioLimits(max_positions=int(max_positions),
                          max_total_risk_pct=float(max_total_risk),
                          max_gross_exposure_pct=float(max_gross),
                          max_symbol_exposure_pct=100.0,
                          max_daily_loss_pct=float(max_daily_loss),
                          max_directional_correlation=float(max_corr))
daily_realized = paper.realized_pnl()

with st.expander('اسکن تطبیقی چندنمادی و تخصیص سرمایه مشترک', expanded=True):
    st.caption('نمادها با داده عمومی انتخاب‌شده بررسی می‌شوند. فقط LONG در رژیم صعودی و SHORT در رژیم نزولیِ تأییدشده اجازه ورود به مرحله تخصیص دارند؛ وضعیت خنثی، پرنوسان و انتقالی مسدود است.')
    adaptive_symbols_text = st.text_input('نمادها را با کاما جدا کن', value='EUR/USD, GBP/USD' if market == 'Forex' else 'BTC/USDT, ETH/USDT, SOL/USDT')
    adaptive_equity = st.number_input('ارزش مبنای پرتفوی برای تخصیص', min_value=100.0, value=10000.0, step=500.0, key='adaptive_portfolio_equity')
    adaptive_risk = st.slider('ریسک هر تخصیص (%)', 0.1, 1.5, 0.5, 0.1, key='adaptive_portfolio_risk')
    if st.button('اسکن رژیمی و محاسبه تخصیص مشترک'):
        try:
            requested_symbols = list(dict.fromkeys(x.strip() for x in adaptive_symbols_text.split(',') if x.strip()))
            if not requested_symbols:
                raise ValueError('حداقل یک نماد وارد کن.')
            if len(requested_symbols) > 20:
                raise ValueError('در هر اجرا حداکثر ۲۰ نماد مجاز است.')
            if market.startswith('Crypto') and not provider_id:
                raise ValueError('ابتدا منبع داده عمومی را از نوار کناری انتخاب کن.')
            adaptive_frames = {}
            with st.spinner('دریافت و تحلیل کندل‌های نمادها...'):
                for item_symbol in requested_symbols:
                    adaptive_frames[item_symbol] = load(market, item_symbol, tf, provider_id)
            adaptive_close_prices = pd.DataFrame({
                k: v['Close'].squeeze() for k, v in adaptive_frames.items()
            }).dropna(how='any')
            adaptive_report = build_regime_aware_portfolio(
                adaptive_frames, adaptive_equity, adaptive_risk,
                float(leverage), limits, rr, atr,
                close_prices=adaptive_close_prices, confirmation_bars=3)
            st.session_state['adaptive_portfolio_report'] = adaptive_report
            st.write('**وضعیت رژیم و سیگنال هر نماد**')
            st.dataframe(adaptive_report['decisions'], use_container_width=True)
            st.write('**تخصیص‌های پیشنهادی سرمایه مشترک**')
            if adaptive_report['allocations']:
                st.dataframe(pd.DataFrame(adaptive_report['allocations']), use_container_width=True)
            else:
                st.info('هیچ سیگنالی از فیلتر رژیم و محدودیت‌های پرتفوی عبور نکرد.')
            st.json({'portfolio': adaptive_report['portfolio'], 'assumptions': adaptive_report['assumptions']})
        except Exception as adaptive_portfolio_error:
            st.error(str(adaptive_portfolio_error))
    st.divider()
    st.markdown('**چرخه خودکار Paper Trading بر پایه کندل‌های جدید**')
    st.caption('با هر بار فشردن دکمه، کندل عمومی تازه دریافت می‌شود، حدضرر/حدسود پوزیشن‌ها بررسی می‌شود و سیگنال‌های مجاز پس از کنترل ریسک وارد حساب Paper می‌شوند. اجرای پس‌زمینه و سفارش واقعی وجود ندارد؛ کندل تکراری دوباره پردازش نمی‌شود.')
    if st.button('اجرای یک چرخه خودکار Paper Trading'):
        try:
            cycle_symbols = list(dict.fromkeys([x.strip() for x in adaptive_symbols_text.split(',') if x.strip()] + [p['symbol'] for p in paper.positions]))
            if not cycle_symbols or len(cycle_symbols) > 20:
                raise ValueError('تعداد نمادها باید بین ۱ تا ۲۰ باشد.')
            if market.startswith('Crypto') and not provider_id:
                raise ValueError('ابتدا منبع داده عمومی را انتخاب کن.')
            cycle_frames = {item: load(market, item, tf, provider_id) for item in cycle_symbols}
            cycle_result = run_paper_cycle(paper, cycle_frames, limits,
                risk_per_trade_pct=float(adaptive_risk), max_leverage=float(leverage),
                fee_rate=0.0006, rr=float(rr), atr_mult=float(atr), confirmation_bars=3)
            persist_paper_account()
            st.success(f"کندل جدید: {len(cycle_result['processed_bars'])} | بسته‌شده: {len(cycle_result['closed'])} | ورود Paper: {len(cycle_result['opened'])}")
            st.json({'equity': cycle_result['equity'], 'execution': cycle_result['execution']})
            st.rerun()
        except Exception as cycle_error:
            st.error(f'چرخه Paper اجرا نشد: {cycle_error}')

    report_to_route = st.session_state.get('adaptive_portfolio_report')
    if report_to_route and report_to_route.get('allocations'):
        st.warning('ثبت فقط در حساب Paper محلی انجام می‌شود؛ این دکمه هیچ سفارش واقعی یا درخواست خصوصی به صرافی ارسال نمی‌کند.')
        if st.button('ثبت تخصیص‌های تأییدشده در Paper Trading'):
            try:
                opened = open_allocations_in_paper(
                    paper, report_to_route['allocations'], limits,
                    equity=report_to_route['equity'],
                    realized_daily_pnl=paper.realized_pnl(),
                    close_prices=report_to_route.get('close_prices'))
                persist_paper_account()
                st.success(f'{len(opened)} پوزیشن آزمایشی در حساب محلی ثبت شد.')
                if not opened:
                    st.info('هیچ تخصیصی به دلیل محدودیت‌های حساب فعلی ثبت نشد؛ ممکن است نماد از قبل باز باشد یا ظرفیت ریسک کافی نباشد.')
                st.rerun()
            except Exception as route_error:
                st.error(str(route_error))
st.metric('سود/زیان تحقق‌یافته امروز (UTC)', f'{daily_realized:.2f}')
with st.form('paper_open_form'):
    p1, p2, p3 = st.columns(3)
    with p1:
        paper_symbol = st.text_input('نماد', value=symbol if 'symbol' in locals() else 'BTC/USDT')
        paper_side = st.selectbox('جهت', ['LONG', 'SHORT'])
    with p2:
        paper_entry = st.number_input('قیمت ورود', min_value=0.000001, value=100.0, format='%.6f')
        paper_qty = st.number_input('حجم', min_value=0.000001, value=0.01, format='%.6f')
    with p3:
        paper_stop = st.number_input('حد ضرر', min_value=0.000001, value=95.0, format='%.6f')
        paper_target = st.number_input('حد سود', min_value=0.000001, value=110.0, format='%.6f')
    submit_paper = st.form_submit_button('ارزیابی ریسک و ثبت معامله آزمایشی')
if submit_paper:
    proposed = {'symbol': paper_symbol.strip(), 'side': paper_side,
                'entry': paper_entry, 'qty': paper_qty, 'stop': paper_stop}
    try:
        close_prices = None
        if correlation_guard and paper.positions:
            symbols_for_corr = sorted({str(p['symbol']) for p in paper.positions} | {paper_symbol.strip()})
            close_series = {}
            with st.spinner('در حال بررسی هم‌بستگی نمادهای پرتفوی...'):
                for corr_symbol in symbols_for_corr:
                    corr_frame = load(market, corr_symbol, tf, provider_id)
                    close_series[corr_symbol] = corr_frame['Close'].squeeze()
            close_prices = pd.DataFrame(close_series).dropna(how='all')
            if len(close_prices) < 31 or close_prices.isna().all().any():
                raise ValueError('داده کافی برای کنترل هم‌بستگی همه نمادها دریافت نشد؛ معامله ثبت نشد.')
        risk_report = assess_portfolio(max(paper.cash, 1.0), paper.positions,
                                       proposed=proposed, realized_daily_pnl=daily_realized,
                                       limits=limits, close_prices=close_prices)
        if not risk_report['approved']:
            st.error('معامله به دلیل محدودیت‌های ریسک تأیید نشد: ' + '؛ '.join(risk_report['reasons']))
        else:
            opened = paper.open_position(paper_symbol.strip(), paper_side,
                                         paper_entry, paper_qty, paper_stop,
                                         paper_target)
            persist_paper_account()
            st.success(f"معامله آزمایشی با شناسه {opened['id']} ثبت شد.")
            st.json({'ریسک باز کل (%)': risk_report['total_open_risk_pct'],
                     'اکسپوژر ناخالص (%)': risk_report['gross_exposure_pct'],
                     'هشدارهای هم‌بستگی': risk_report['correlation_alerts']})
    except Exception as paper_error:
        st.error(str(paper_error))
if paper.positions:
    st.write('**بررسی خودکار حدضرر/حدسود با کندل**')
    st.caption('برای هر نماد، OHLC یک کندل را وارد کن. اگر حدضرر و حدسود در یک کندل لمس شوند، حدضرر اول فرض می‌شود.')
    with st.form('paper_bar_form'):
        bar_symbol = st.selectbox('نماد کندل', sorted({p['symbol'] for p in paper.positions}))
        b1, b2, b3 = st.columns(3)
        with b1: bar_open = st.number_input('بازشدن کندل', min_value=0.000001, value=100.0, key='bar_open')
        with b2: bar_high = st.number_input('بیشترین قیمت', min_value=0.000001, value=105.0, key='bar_high')
        with b3: bar_low = st.number_input('کمترین قیمت', min_value=0.000001, value=95.0, key='bar_low')
        bar_submit = st.form_submit_button('اعمال کندل به پوزیشن‌ها')
    if bar_submit:
        try:
            exits = paper.process_bar(bar_symbol, bar_open, bar_high, bar_low)
            persist_paper_account()
            if exits:
                st.success(f'{len(exits)} پوزیشن با قواعد حدضرر/حدسود بسته شد.')
                st.dataframe(pd.DataFrame(exits), use_container_width=True)
                st.rerun()
            else:
                st.info('در این کندل هیچ حدضرر یا حدسودی فعال نشد.')
        except Exception as bar_error:
            st.error(str(bar_error))
    st.write('**پوزیشن‌های باز آزمایشی**')
    st.dataframe(pd.DataFrame(paper.positions), use_container_width=True)
    for open_pos in list(paper.positions):
        with st.form(f"paper_close_{open_pos['id']}"):
            close_price = st.number_input(f"قیمت بستن {open_pos['symbol']} — شناسه {open_pos['id']}",
                                          min_value=0.000001, value=float(open_pos['entry']),
                                          format='%.6f', key=f"close_px_{open_pos['id']}")
            close_submit = st.form_submit_button(f"بستن آزمایشی #{open_pos['id']}")
        if close_submit:
            try:
                closed = paper.close_position(open_pos['id'], close_price)
                persist_paper_account()
                st.success(f"بسته شد؛ سود/زیان خالص: {closed['net_pnl']:.4f}")
                st.rerun()
            except Exception as close_error:
                st.error(str(close_error))
report_day = st.date_input('تاریخ گزارش روزانه (UTC)', value=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).date())
daily_report = daily_paper_report(paper, report_day)
st.subheader('گزارش عملکرد روزانه Paper (UTC)')
report_cols = st.columns(4)
report_cols[0].metric('سود/زیان تحقق‌یافته', f"{daily_report['realized_net_pnl']:.2f}")
report_cols[1].metric('معاملات بسته', daily_report['closed'])
report_cols[2].metric('نرخ برد', '—' if daily_report['win_rate_pct'] is None else f"{daily_report['win_rate_pct']:.1f}%")
report_cols[3].metric('پوزیشن باز', daily_report['open_positions'])
st.download_button('دانلود گزارش روزانه JSON', __import__('json').dumps(daily_report, ensure_ascii=False, indent=2), f"paper_daily_{daily_report['date_utc']}.json")

if paper.history:
    st.write('**تاریخچه معاملات آزمایشی**')
    st.dataframe(pd.DataFrame(paper.history), use_container_width=True)
    st.download_button('دانلود تاریخچه Paper به CSV',
                       pd.DataFrame(paper.history).to_csv(index=False).encode('utf-8-sig'),
                       'paper_history.csv')
