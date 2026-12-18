"""Opt-in scheduled Paper Trading runner. Never places exchange orders.

Usage: python paper_runner.py --config paper_runner_config.json
Stop with Ctrl+C. Keep this process running on a trusted computer/server.
"""
from __future__ import annotations
import argparse, copy, json, logging, signal, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from core.data import fetch_crypto
from core.paper_store import load_paper_account, save_paper_account
from core.paper_cycle import run_paper_cycle
from core.paper_reporting import daily_paper_report, history_frame
from core.risk import PortfolioLimits
from core.quality import inspect_ohlcv
from core.notifications import (TelegramNotifier, enqueue_paper_notifications,
                                deliver_pending_notifications)
from core.runner_lock import RunnerLock
from core.risk_guard import evaluate_risk_guard

STOP = False

def _stop(*_):
    global STOP
    STOP = True


def load_config(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        cfg = json.load(f)
    required = ('exchange_id', 'market_type', 'timeframe', 'symbols', 'account_path', 'report_dir')
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError('Missing config keys: ' + ', '.join(missing))
    if cfg['market_type'] not in ('spot', 'future'):
        raise ValueError('market_type must be spot or future')
    if not isinstance(cfg['symbols'], list) or not cfg['symbols'] or len(cfg['symbols']) > 20:
        raise ValueError('symbols must contain 1 to 20 symbols')
    interval = int(cfg.get('poll_seconds', 60))
    if interval < 30 or interval > 86400:
        raise ValueError('poll_seconds must be between 30 and 86400 seconds')
    cfg['poll_seconds'] = interval
    backoff_max = int(cfg.get('failure_backoff_max_seconds', min(interval * 8, 3600)))
    if backoff_max < interval or backoff_max > 86400:
        raise ValueError('failure_backoff_max_seconds must be between poll_seconds and 86400')
    cfg['failure_backoff_max_seconds'] = backoff_max
    telegram_enabled = cfg.get('telegram_enabled', False)
    if not isinstance(telegram_enabled, bool):
        raise ValueError('telegram_enabled must be true or false')
    cfg['telegram_enabled'] = telegram_enabled
    return cfg


def _completed_candles(frame: pd.DataFrame, timeframe: str, now=None) -> pd.DataFrame:
    """Exclude the currently forming candle using UTC timeframe boundaries."""
    units = {'m': 'minutes', 'h': 'hours', 'd': 'days'}
    suffix = timeframe[-1]
    if suffix not in units or not timeframe[:-1].isdigit():
        raise ValueError(f'Unsupported timeframe for scheduled runner: {timeframe}')
    delta = pd.Timedelta(**{units[suffix]: int(timeframe[:-1])})
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize('UTC')
    else:
        now = now.tz_convert('UTC')
    boundary = now.floor(f'{int(timeframe[:-1])}{"min" if suffix == "m" else "h" if suffix == "h" else "D"}')
    return frame.loc[frame.index + delta <= boundary].copy()


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    units = {'m': 'minutes', 'h': 'hours', 'd': 'days', 'w': 'weeks'}
    suffix = timeframe[-1]
    if suffix not in units or not timeframe[:-1].isdigit() or int(timeframe[:-1]) <= 0:
        raise ValueError(f'Unsupported timeframe: {timeframe}')
    return pd.Timedelta(**{units[suffix]: int(timeframe[:-1])})


def run_once(cfg: dict, account, limits: PortfolioLimits) -> dict:
    frames, errors = {}, {}
    for symbol in cfg['symbols']:
        try:
            frames[symbol] = _completed_candles(fetch_crypto(symbol, cfg['timeframe'], int(cfg.get('candle_limit', 500)),
                                          cfg['market_type'], exchange_id=cfg['exchange_id']), cfg['timeframe'])
        except Exception as exc:
            errors[symbol] = str(exc)[:300]
    # Also fetch symbols with existing positions so their stops/targets remain monitored.
    for symbol in sorted({p['symbol'] for p in account.positions} - set(frames)):
        try:
            frames[symbol] = _completed_candles(fetch_crypto(symbol, cfg['timeframe'], int(cfg.get('candle_limit', 500)),
                                          cfg['market_type'], exchange_id=cfg['exchange_id']), cfg['timeframe'])
        except Exception as exc:
            errors[symbol] = str(exc)[:300]
    # Enforce data health before any portfolio decision. Exchange timestamps
    # label candle opens, so allow up to 2.5 bars for the latest completed bar.
    frames = {s: f for s, f in frames.items() if not f.empty}
    max_age = cfg.get('max_candle_age_seconds')
    if max_age is None:
        max_age = _timeframe_delta(cfg['timeframe']).total_seconds() * 2.5
    health = {}
    healthy_frames = {}
    for symbol, frame in frames.items():
        report = inspect_ohlcv(frame, timeframe=cfg['timeframe'],
                              max_age=pd.Timedelta(seconds=float(max_age)))
        # Duplicate, unordered, or stale timestamps are unsafe for stateful candle processing.
        if report['duplicate_timestamps']:
            report['errors'].append('Duplicate timestamps are not accepted by scheduled Paper Trading.')
        if not frame.index.is_monotonic_increasing:
            report['errors'].append('Candle timestamps must be strictly chronological.')
        if report.get('age_seconds') is not None and report['age_seconds'] > float(max_age):
            report['errors'].append(
                f"Latest candle is stale ({report['age_seconds']:.0f}s; limit {float(max_age):.0f}s).")
        if report.get('last_timestamp'):
            last_stamp = pd.Timestamp(report['last_timestamp'])
            if last_stamp > pd.Timestamp.now(tz='UTC') + pd.Timedelta(seconds=60):
                report['errors'].append('Latest candle timestamp is more than 60 seconds in the future.')
        report['valid'] = not report['errors']
        health[symbol] = report
        if report['valid']:
            healthy_frames[symbol] = frame
        else:
            errors[symbol] = '; '.join(report['errors'])[:500]
    frames = healthy_frames
    if not frames:
        if cfg.get('report_dir'):
            try:
                write_health_report(health, errors, cfg)
            except Exception:
                logging.exception('Could not persist failed data-health snapshot')
        raise RuntimeError('No healthy market data available: ' + json.dumps(
            {'fetch_errors': errors, 'health': health}, ensure_ascii=False))
    mark_prices = {s: float(f['Close'].iloc[-1]) for s, f in frames.items() if not f.empty}
    equity_before = account.mark_to_market(mark_prices) if account.positions else account.cash
    risk_guard = evaluate_risk_guard(
        account, equity=equity_before, realized_daily_pnl=account.realized_pnl(),
        max_daily_loss_pct=float(cfg.get('risk_guard_max_daily_loss_pct', limits.max_daily_loss_pct)),
        max_drawdown_pct=float(cfg.get('max_drawdown_pct', 10.0)),
        max_consecutive_losses=int(cfg.get('max_consecutive_losses', 4)),
        emergency_stop_file=cfg.get('emergency_stop_file'))
    result = run_paper_cycle(account, frames, limits,
        risk_per_trade_pct=float(cfg.get('risk_per_trade_pct', .5)),
        max_leverage=float(cfg.get('max_leverage', 1)), fee_rate=float(cfg.get('fee_rate', .0006)),
        rr=float(cfg.get('risk_reward', 2)), atr_mult=float(cfg.get('atr_multiplier', 1.5)),
        confirmation_bars=int(cfg.get('confirmation_bars', 3)),
        allow_new_entries=risk_guard['allow_new_entries'],
        management_break_even_r=float(cfg.get('management_break_even_r', 1.0)),
        management_partial_take_r=float(cfg.get('management_partial_take_r', 1.5)),
        management_partial_fraction=float(cfg.get('management_partial_fraction', 0.5)),
        management_trailing_atr=float(cfg.get('management_trailing_atr', 2.0)))
    result['risk_guard'] = risk_guard
    result['data_errors'] = errors
    result['data_health'] = health
    return result


def write_health_report(health: dict, errors: dict, cfg: dict) -> Path:
    """Atomically persist the latest per-symbol data-health snapshot."""
    report_dir = Path(cfg['report_dir'])
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / 'paper_data_health_latest.json'
    tmp = target.with_suffix('.json.tmp')
    payload = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'overall_status': 'DEGRADED' if errors or any(not x.get('valid') for x in health.values()) else 'HEALTHY',
        'symbols': health,
        'fetch_or_validation_errors': errors,
        'execution_mode': 'paper_only_no_exchange_orders',
    }
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(target)
    return target



def write_risk_report(risk_guard: dict, cfg: dict) -> Path:
    """Atomically persist circuit-breaker status for UI and audit."""
    report_dir = Path(cfg['report_dir'])
    report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / 'paper_risk_guard_latest.json'
    tmp = target.with_suffix('.json.tmp')
    payload = {**risk_guard, 'execution_mode': 'paper_only_no_exchange_orders'}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(target)
    return target


def write_daily_report(account, cfg: dict) -> Path:
    report_dir = Path(cfg['report_dir']); report_dir.mkdir(parents=True, exist_ok=True)
    report = daily_paper_report(account)
    day = report['date_utc']
    json_target = report_dir / f'paper_daily_{day}.json'
    json_tmp = json_target.with_suffix('.json.tmp')
    json_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    json_tmp.replace(json_target)
    history = history_frame(account)
    if not history.empty:
        csv_target = report_dir / f'paper_history_{day}.csv'
        csv_tmp = csv_target.with_suffix('.csv.tmp')
        history.to_csv(csv_tmp, index=False, encoding='utf-8-sig')
        csv_tmp.replace(csv_target)
    return report_dir / f'paper_daily_{day}.json'


def main():
    parser = argparse.ArgumentParser(description='Scheduled local Paper Trading only')
    parser.add_argument('--config', default='paper_runner_config.json')
    args = parser.parse_args()
    cfg = load_config(args.config)
    logging.basicConfig(level=logging.INFO, format='%(asctime)sZ %(levelname)s %(message)s')
    lock_path = cfg.get('lock_path', str(cfg['account_path']) + '.lock')
    try:
        lock = RunnerLock(lock_path)
        lock.acquire()
    except Exception:
        logging.exception('Could not acquire Paper runner lock; refusing duplicate execution')
        raise

    try:
        _run_locked(cfg)
    finally:
        lock.release()


def _restore_account_state(account, snapshot) -> None:
    account.__dict__.clear()
    account.__dict__.update(copy.deepcopy(snapshot.__dict__))


def _run_locked(cfg: dict):
    global STOP
    STOP = False
    account = load_paper_account(cfg['account_path'], float(cfg.get('starting_cash', 10000)))
    limits = PortfolioLimits(**cfg.get('limits', {}))
    notifier = TelegramNotifier()
    telegram_active = cfg.get('telegram_enabled', False) and notifier.configured
    if cfg.get('telegram_enabled', False) and not notifier.configured:
        logging.warning('Telegram alerts enabled but credentials are missing; set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID. Runner will continue without alerts.')
    elif telegram_active:
        logging.info('Telegram notifications enabled; credentials are read from environment only')
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    logging.info('Paper runner started. provider=%s market=%s tf=%s symbols=%s; live orders DISABLED',
                 cfg['exchange_id'], cfg['market_type'], cfg['timeframe'], ','.join(cfg['symbols']))
    failures = 0
    while not STOP:
        started = time.monotonic()
        cycle_ok = False
        account_before_cycle = copy.deepcopy(account)
        try:
            result = run_once(cfg, account, limits)
            save_paper_account(account, cfg['account_path'])
            cycle_ok = True
            if failures:
                logging.info('Market data recovered after %d consecutive failed cycle(s)', failures)
                if telegram_active:
                    fingerprint = f"recovery:{datetime.now(timezone.utc).date().isoformat()}:{failures}"
                    known = set(getattr(account, 'notification_ids', []))
                    if fingerprint not in known:
                        account.notification_outbox = list(getattr(account, 'notification_outbox', [])) + [
                            {'id': fingerprint, 'payload': {'kind': 'RECOVERY', 'message':
                             f'Market data recovered after {failures} failed cycle(s).'}}]
                        account.notification_ids = sorted(known | {fingerprint})
                        save_paper_account(account, cfg['account_path'])
                failures = 0
            logging.info('cycle processed=%d opened=%d closed=%d equity=%.4f data_errors=%d',
                len(result['processed_bars']), len(result['opened']), len(result['closed']),
                result['equity'], len(result['data_errors']))
            if result['data_errors']:
                logging.warning('data errors: %s', json.dumps(result['data_errors'], ensure_ascii=False))
            health_path = write_health_report(result.get('data_health', {}), result['data_errors'], cfg)
            logging.info('data health snapshot updated: %s', health_path)
            risk_path = write_risk_report(result['risk_guard'], cfg)
            logging.info('risk guard snapshot updated: %s', risk_path)
            if telegram_active:
                day = datetime.now(timezone.utc).date().isoformat()
                report = daily_paper_report(account)
                enqueue_paper_notifications(account, result, report, day)
                save_paper_account(account, cfg['account_path'])
                try:
                    sent, remaining = deliver_pending_notifications(
                        account, notifier, lambda: save_paper_account(account, cfg['account_path']))
                    if sent or remaining:
                        logging.info('Telegram notifications sent=%d pending=%d', sent, remaining)
                except Exception:
                    logging.exception('Telegram delivery failed; queued events will be retried later')
        except Exception as exc:
            _restore_account_state(account, account_before_cycle)
            failures += 1
            logging.exception('Paper cycle failed (consecutive failures=%d); account state is retained', failures)
            if telegram_active:
                # One alert per failure streak; a recovery event closes the streak.
                import hashlib
                fingerprint = hashlib.sha256(str(exc).encode('utf-8')).hexdigest()[:16]
                streak_id = f'failure-streak:{fingerprint}:{datetime.now(timezone.utc).date().isoformat()}'
                if streak_id not in getattr(account, 'notification_ids', []):
                    account.notification_ids = list(getattr(account, 'notification_ids', [])) + [streak_id]
                    account.notification_outbox = list(getattr(account, 'notification_outbox', [])) + [
                        {'id': streak_id, 'payload': {'kind': 'DATA_ERROR',
                         'symbol': 'RUNNER', 'message': str(exc)[:500]}}]
                    save_paper_account(account, cfg['account_path'])
                try:
                    deliver_pending_notifications(account, notifier,
                        lambda: save_paper_account(account, cfg['account_path']))
                except Exception:
                    logging.exception('Telegram error alert delivery failed; it remains queued')
        try:
            path = write_daily_report(account, cfg)
            logging.info('daily report snapshot updated: %s', path)
        except Exception:
            logging.exception('daily report generation failed')
        base_wait = cfg['poll_seconds']
        if cycle_ok:
            wait_seconds = base_wait
        else:
            wait_seconds = min(base_wait * (2 ** min(failures - 1, 16)),
                               cfg['failure_backoff_max_seconds'])
        elapsed = time.monotonic() - started
        remaining = max(1, wait_seconds - elapsed)
        if not cycle_ok and wait_seconds > base_wait:
            logging.warning('Retry backoff active: next cycle in approximately %d seconds', remaining)
        deadline = time.monotonic() + remaining
        while not STOP and time.monotonic() < deadline:
            time.sleep(min(1, deadline - time.monotonic()))
    save_paper_account(account, cfg['account_path'])
    logging.info('Paper runner stopped cleanly; final account state saved')

if __name__ == '__main__':
    main()
