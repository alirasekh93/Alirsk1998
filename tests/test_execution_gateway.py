from core.paper import PaperAccount
from core.execution import OrderIntent, PaperExecutionGateway


def test_paper_gateway_idempotent_and_costed():
    account = PaperAccount()
    gateway = PaperExecutionGateway(account, fee_rate=0.001, slippage_bps=10)
    intent = OrderIntent("BTC/USDT", "BUY", 0.2, client_order_id="entry-1")
    first = gateway.submit(intent, 100)
    second = gateway.submit(intent, 100)
    assert first == second
    assert first["status"] == "FILLED"
    assert first["average_fill_price"] == 100.1
    assert len([x for x in account.history if x.get("event") == "PAPER_ORDER"]) == 1


def test_limit_order_waits_until_crossed():
    account = PaperAccount()
    gateway = PaperExecutionGateway(account)
    result = gateway.submit(OrderIntent("BTC/USDT", "BUY", 1, "LIMIT", 90, "limit-1"), 100)
    assert result["status"] == "OPEN"

def test_order_ledger_survives_paper_account_save_load(tmp_path):
    from core.paper_store import save_paper_account, load_paper_account
    account = PaperAccount()
    gateway = PaperExecutionGateway(account)
    gateway.submit(OrderIntent("ETH/USDT", "BUY", 0.1, client_order_id="persist-1"), 2000)
    path = tmp_path / "account.json"
    save_paper_account(account, path)
    restored = load_paper_account(path)
    assert restored.order_ledger["persist-1"]["status"] == "FILLED"
