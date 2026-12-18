"""Transparent rule-based analyst roles. These are not LLM agents."""
from .engine import indicators, latest_signal
from .decision import evaluate_signal


def analyze(frame, symbol='UNKNOWN', quality=None, mtf=None):
    sig = latest_signal(frame)
    d = indicators(frame)
    last = d.iloc[-1]
    volume_ratio = None
    if last.get('VolSMA20', 0) and last['VolSMA20'] > 0:
        volume_ratio = float(last['Volume'] / last['VolSMA20'])
    review = evaluate_signal(sig, quality=quality, mtf=mtf,
                             volume_ratio=volume_ratio)
    failed = [x['check'] for x in review['checks'] if x['passed'] is False]
    agents = {
        'Chief': f"{review['decision']} — امتیاز فیلترها {review['score']}/100؛ اجرا غیرفعال.",
        'Scout': f"{symbol}: ATR/price={sig['atr']/sig['entry']*100:.2f}%; volume ratio={volume_ratio if volume_ratio is not None else 'ناموجود'}.",
        'Technical': sig['reason'],
        'Risk Manager': 'پیش از هر معامله، اندازه موقعیت، حدضرر و ریسک کل پرتفوی باید جداگانه کنترل شود.',
        'Skeptic': ('فیلترهای مخالف: ' + '، '.join(failed)) if failed else 'مورد ردکننده‌ای در فیلترهای فعلی دیده نشد؛ داده و روش همچنان ممکن است خطا داشته باشند.'
    }
    return {'signal': sig, 'review': review, 'agents': agents,
            'execution': 'DISABLED'}
