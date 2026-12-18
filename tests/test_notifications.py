import io
import json

import pandas as pd
import pytest

from core.notifications import (TelegramNotifier, enqueue_paper_notifications,
                                deliver_pending_notifications, format_paper_event)
from core.paper import PaperAccount
from core.paper_store import load_paper_account, save_paper_account


def test_telegram_notifier_posts_form_encoded_message(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"ok":true,"result":{"message_id":1}}'

    def fake_urlopen(request, timeout):
        seen['url'] = request.full_url
        seen['body'] = request.data.decode()
        seen['timeout'] = timeout
        return Response()

    monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
    TelegramNotifier('123:abc', '456').send_message('hello world')
    assert seen['url'].endswith('/bot123:abc/sendMessage')
    assert 'chat_id=456' in seen['body'] and 'text=hello+world' in seen['body']
    assert seen['timeout'] == 10


def test_telegram_notifier_rejects_api_failure(monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"ok":false,"description":"blocked"}'
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match='rejected'):
        TelegramNotifier('token', 'chat').send_message('hello')


def test_telegram_notifier_requires_credentials():
    with pytest.raises(RuntimeError, match='not configured'):
        TelegramNotifier('', '').send_message('hello')


def test_enqueue_is_idempotent_and_includes_daily_and_regime_events():
    account = PaperAccount()
    account.last_notified_regimes = {'BTC/USDT': 'BULL'}
    decisions = pd.DataFrame([{'symbol': 'BTC/USDT', 'regime': 'BEAR'}])
    result = {'opened': [{'id': 1, 'symbol': 'ETH/USDT', 'side': 'LONG', 'entry': 10,
                          'qty': 1, 'stop': 9, 'target': 12,
                          'opened_at': '2026-12-16T00:00:00+00:00'}],
              'closed': [], 'data_errors': {}, 'report': {'decisions': decisions}}
    count = enqueue_paper_notifications(account, result, {'date_utc': '2026-12-16'}, '2026-12-16')
    assert count == 3
    enqueue_paper_notifications(account, result, {'date_utc': '2026-12-16'}, '2026-12-16')
    assert len(account.notification_outbox) == 3
    kinds = {x['payload']['kind'] for x in account.notification_outbox}
    assert kinds == {'OPEN', 'REGIME', 'DAILY'}


def test_outbox_persists_and_delivers_only_after_success(tmp_path):
    account = PaperAccount()
    account.notification_outbox = [{'id': 'e1', 'payload': {'kind': 'DATA_ERROR',
        'symbol': 'BTC/USDT', 'message': 'offline'}}]
    path = tmp_path / 'account.json'
    save_paper_account(account, path)
    restored = load_paper_account(path)
    calls = []

    class Notifier:
        configured = True
        def send_message(self, message): calls.append(message)

    sent, remaining = deliver_pending_notifications(restored, Notifier(),
        lambda: save_paper_account(restored, path))
    assert (sent, remaining) == (1, 0)
    assert 'offline' in calls[0]
    assert load_paper_account(path).notification_outbox == []


def test_failed_delivery_keeps_event_queued():
    account = PaperAccount()
    account.notification_outbox = [{'id': 'e1', 'payload': {'kind': 'DATA_ERROR',
        'symbol': 'X', 'message': 'offline'}}]
    class Broken:
        configured = True
        def send_message(self, message): raise RuntimeError('network down')
    with pytest.raises(RuntimeError):
        deliver_pending_notifications(account, Broken(), lambda: None)
    assert len(account.notification_outbox) == 1


def test_schema_v1_paper_file_remains_readable(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text(json.dumps({'schema_version': 1, 'starting_cash': 1000,
        'cash': 1000, 'positions': [], 'history': [], 'last_processed_bar': {}}))
    account = load_paper_account(path)
    assert account.notification_outbox == []
    assert account.notification_ids == []


def test_event_formatting_is_plain_text():
    message = format_paper_event({'kind': 'CLOSE', 'symbol': 'BTC/USDT', 'side': 'LONG',
        'net_pnl': -2.5, 'exit': 99, 'reason': 'STOP', 'timestamp': 'now'})
    assert 'Paper exit' in message and '-2.5000' in message and 'STOP' in message


def test_runner_rejects_non_boolean_telegram_setting(tmp_path):
    from paper_runner import load_config
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'exchange_id': 'kraken', 'market_type': 'spot',
        'timeframe': '1h', 'symbols': ['BTC/USDT'], 'account_path': 'a.json',
        'report_dir': 'reports', 'telegram_enabled': 'yes'}))
    with pytest.raises(ValueError, match='telegram_enabled'):
        load_config(str(path))


def test_recovery_event_formatting():
    message = format_paper_event({'kind': 'RECOVERY', 'message': 'data source restored'})
    assert 'recovered' in message.lower()
    assert 'data source restored' in message
