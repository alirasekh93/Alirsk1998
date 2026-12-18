"""Optional Telegram notifications for the local Paper Trading runner.

Uses only Telegram's public Bot API via urllib. Credentials are read from
TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables, never config.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class TelegramNotifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 timeout: float = 10.0):
        self.token = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        self.timeout = float(timeout)

    @property
    def configured(self) -> bool:
        return bool(self.token.strip() and self.chat_id.strip())

    def send_message(self, message: str) -> None:
        if not self.configured:
            raise RuntimeError("Telegram is not configured; set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        text = str(message).strip()
        if not text:
            raise ValueError("Telegram message cannot be empty")
        payload = urllib.parse.urlencode({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        request = urllib.request.Request(
            f"https://api.telegram.org/bot{self.token}/sendMessage",
            data=payload, headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Telegram delivery failed: {exc}") from exc
        if not result.get("ok"):
            raise RuntimeError(f"Telegram API rejected message: {str(result)[:300]}")


def format_paper_event(event: dict) -> str:
    kind = event.get("kind")
    if kind == "OPEN":
        return (f"🟢 Paper entry | {event.get('symbol')} {event.get('side')}\n"
                f"Entry: {event.get('entry')} | Qty: {event.get('qty')}\n"
                f"Stop: {event.get('stop')} | Target: {event.get('target')}\n"
                f"Time (UTC): {event.get('timestamp')}")
    if kind == "CLOSE":
        return (f"{'🟩' if float(event.get('net_pnl', 0)) >= 0 else '🟥'} Paper exit | "
                f"{event.get('symbol')} {event.get('side')}\n"
                f"Exit: {event.get('exit')} | Net PnL: {float(event.get('net_pnl', 0)):.4f}\n"
                f"Reason: {event.get('reason')} | Time (UTC): {event.get('timestamp')}")
    if kind == "REGIME":
        return (f"🔄 Regime changed | {event.get('symbol')}\n"
                f"{event.get('previous')} → {event.get('current')}\n"
                f"Time (UTC): {event.get('timestamp')}")
    if kind == "DATA_ERROR":
        return f"⚠️ Market data error | {event.get('symbol')}\n{event.get('message')}"
    if kind == "RECOVERY":
        return f"✅ Paper runner recovered\n{event.get('message')}"
    if kind == "DAILY":
        report = event.get("report", {})
        win_rate = report.get("win_rate_pct")
        win_text = "n/a" if win_rate is None else f"{win_rate:.1f}%"
        equity = report.get("equity")
        equity_text = "n/a" if equity is None else f"{equity:.2f}"
        return (f"📊 Paper daily summary | {report.get('date_utc')} UTC\n"
                f"Opened: {report.get('opened', 0)} | Closed: {report.get('closed', 0)}\n"
                f"Wins: {report.get('wins', 0)} | Losses: {report.get('losses', 0)} | Win rate: {win_text}\n"
                f"Realized net PnL: {report.get('realized_net_pnl', 0):.4f}\n"
                f"Cash: {report.get('cash', 0):.2f} | Equity: {equity_text}\n"
                f"Open positions: {report.get('open_positions', 0)}")
    return str(event.get("message", "Paper Trading notification"))


def enqueue_paper_notifications(account, result: dict, report: dict, day: str) -> int:
    """Add deterministic, persistent events; safe to call again after a restart."""
    pending = list(getattr(account, "notification_outbox", []))
    known = set(getattr(account, "notification_ids", []))

    def add(event_id: str, payload: dict):
        if event_id not in known:
            pending.append({"id": event_id, "payload": payload})
            known.add(event_id)

    for item in result.get("opened", []):
        stamp = item.get("opened_at", "")
        add(f"open:{item.get('id')}:{stamp}", {"kind": "OPEN", **item,
            "timestamp": stamp})
    for item in result.get("closed", []):
        stamp = item.get("timestamp", "")
        add(f"close:{item.get('id')}:{stamp}", {"kind": "CLOSE", **item})

    regimes = dict(getattr(account, "last_notified_regimes", {}))
    decisions = result.get("report", {}).get("decisions")
    if decisions is not None and not decisions.empty:
        for row in decisions.to_dict("records"):
            symbol, current = row.get("symbol"), row.get("regime", "UNKNOWN")
            previous = regimes.get(symbol)
            if previous is not None and previous != current:
                add(f"regime:{symbol}:{previous}:{current}:{day}", {
                    "kind": "REGIME", "symbol": symbol, "previous": previous,
                    "current": current, "timestamp": day})
            regimes[symbol] = current
    account.last_notified_regimes = regimes

    for symbol, message in sorted(result.get("data_errors", {}).items()):
        add(f"data-error:{symbol}:{message}", {
            "kind": "DATA_ERROR", "symbol": symbol, "message": message})

    add(f"daily:{day}", {"kind": "DAILY", "report": report})
    account.notification_outbox = pending
    account.notification_ids = sorted(known)
    return len(pending)


def deliver_pending_notifications(account, notifier: TelegramNotifier, save_callback) -> tuple[int, int]:
    """Deliver in order; remove each item only after API success and persist it.

    Telegram sendMessage has no idempotency key. A process crash after Telegram
    accepts a message but before local persistence can therefore cause one retry.
    """
    if not notifier.configured:
        return 0, len(getattr(account, "notification_outbox", []))
    sent = 0
    pending = list(getattr(account, "notification_outbox", []))
    while pending:
        item = pending[0]
        notifier.send_message(format_paper_event(item.get("payload", {})))
        pending.pop(0)
        account.notification_outbox = pending
        save_callback()
        sent += 1
    return sent, 0
