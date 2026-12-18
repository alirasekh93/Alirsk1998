"""Crash-safe local persistence for the simulated PaperAccount only."""
from __future__ import annotations
import json
import os
from pathlib import Path
from .paper import PaperAccount


def save_paper_account(account: PaperAccount, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "starting_cash": account.starting_cash,
        "cash": account.cash,
        "positions": account.positions,
        "history": account.history,
        "last_processed_bar": getattr(account, "last_processed_bar", {}),
        "notification_outbox": getattr(account, "notification_outbox", []),
        "notification_ids": getattr(account, "notification_ids", []),
        "last_notified_regimes": getattr(account, "last_notified_regimes", {}),
        "risk_peak_equity": getattr(account, "risk_peak_equity", account.starting_cash),
        "order_ledger": getattr(account, "order_ledger", {}),
    }
    temp = target.with_name(target.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)
    return target


def load_paper_account(path: str | Path, default_cash: float = 10000.0) -> PaperAccount:
    target = Path(path)
    if not target.exists():
        account = PaperAccount(starting_cash=default_cash)
        account.last_processed_bar = {}
        return account
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported Paper account file schema")
    account = PaperAccount(starting_cash=payload["starting_cash"], cash=payload["cash"],
                           positions=payload["positions"], history=payload["history"])
    account.last_processed_bar = dict(payload.get("last_processed_bar", {}))
    account.notification_outbox = list(payload.get("notification_outbox", []))
    account.notification_ids = list(payload.get("notification_ids", []))
    account.last_notified_regimes = dict(payload.get("last_notified_regimes", {}))
    account.risk_peak_equity = float(payload.get("risk_peak_equity", account.starting_cash))
    account.order_ledger = dict(payload.get("order_ledger", {}))
    # Validate restored records before allowing them into the running account.
    ids = [p.get("id") for p in account.positions]
    if len(ids) != len(set(ids)) or any(p.get("side") not in ("LONG", "SHORT") for p in account.positions):
        raise ValueError("Corrupt Paper account positions")
    return account
