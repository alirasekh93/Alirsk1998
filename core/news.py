"""Optional RSS headlines with a transparent keyword sentiment baseline."""
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from urllib.request import Request, urlopen

FEEDS={
 'CoinDesk':'https://www.coindesk.com/arc/outboundfeeds/rss/',
 'Cointelegraph':'https://cointelegraph.com/rss',
}
POS={'surge','gain','rally','bullish','approval','adoption','inflow','record','breakout','growth'}
NEG={'crash','drop','fall','bearish','hack','lawsuit','ban','outflow','liquidation','breach','fraud'}

def headline_sentiment(text):
    words={w.strip('.,:;!?()[]{}\"\'').lower() for w in text.split()}
    p=len(words&POS); n=len(words&NEG)
    score=(p-n)/max(p+n,1)
    label='positive' if score>0 else 'negative' if score<0 else 'neutral'
    return label,score

def fetch_headlines(limit=20, timeout=8):
    items=[]
    for source,url in FEEDS.items():
        try:
            req=Request(url,headers={'User-Agent':'Mozilla/5.0 TradingResearch/1.0'})
            with urlopen(req,timeout=timeout) as response: root=ET.fromstring(response.read())
            for node in root.findall('.//item')[:limit]:
                title=(node.findtext('title') or '').strip(); link=(node.findtext('link') or '').strip(); pub=(node.findtext('pubDate') or '').strip()
                if title:
                    label,score=headline_sentiment(title)
                    items.append({'source':source,'title':title,'link':link,'published':pub,'sentiment':label,'score':score})
        except Exception as exc:
            items.append({'source':source,'title':'Feed unavailable','link':'','published':'','sentiment':'unknown','score':0.0,'error':str(exc)[:160]})
    return items
