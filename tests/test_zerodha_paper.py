from datetime import datetime, timedelta

from app.accounts import registry
from app.brokers import MissingCredentials, create_broker
from app.brokers.zerodha import IST, ZerodhaBroker
from tests.conftest import add_user, recv_until, sign_in
from tests.test_zerodha import FakeConnect, FakeKite


def test_paper_uses_its_owners_kite_quotes_for_local_fills(empty_client, monkeypatch):
    class MarketKite(FakeKite):
        price = 800.0
        stale = False

        def orders(self):
            return []

        def quote(self, symbols):
            timestamp = datetime.now(IST) - timedelta(minutes=5 if self.stale else 0)
            return {symbol: {"last_price": self.price, "timestamp": timestamp}
                    for symbol in symbols if symbol == "NSE:SBIN"}

    kite = MarketKite()

    def fake_factory(settings, broker, *args, access_token=None, **kwargs):
        if broker != "zerodha":
            return create_broker(settings, broker, *args, access_token=access_token, **kwargs)
        if not access_token:
            raise MissingCredentials("Kite session required")
        return ZerodhaBroker(api_key="kite", access_token=access_token, kite=kite, connect=FakeConnect())

    monkeypatch.setattr(registry, "create_broker", fake_factory)
    client = empty_client
    alice, paper_id = add_user(client, "alice")
    bob, _ = add_user(client, "bob", paper=False)
    paper = f"/api/accounts/{paper_id}"
    req = {"symbol": "NSE:SBIN-EQ", "side": "BUY", "quantity": 2}

    def login(headers):
        account = client.post("/api/accounts", headers=headers, json={
            "broker": "zerodha", "label": "Kite", "credentials": {"api_key": "kite", "api_secret": "secret"},
        })
        assert account.status_code == 201
        account_id = account.json()["id"]
        token = client.post(f"/api/accounts/{account_id}/access-token",
                            headers=headers, json={"access_token": "test-token"})
        assert token.status_code == 200
        return account_id

    login(bob)
    assert client.post(f"{paper}/orders", headers=alice, json=req).status_code == 503
    kite_id = login(alice)
    assert sign_in(client, username="alice").status_code == 303
    with client.websocket_connect(f"{paper}/ws/tickers") as ticks:
        recv_until(ticks, "welcome")
        ticks.send_json({"action": "subscribe", "symbols": [req["symbol"], "NSE:"]})
        assert recv_until(ticks, "tick")["ltp"] == 800.0
    order = client.post(f"{paper}/orders", headers=alice, json=req)
    assert order.status_code == 201
    assert order.json()["filled_price"] == 800.0

    limit = client.post(f"{paper}/orders", headers=alice,
                        json=req | {"order_type": "LIMIT", "limit_price": 790.0})
    assert limit.json()["status"] == "OPEN"
    with client.websocket_connect(f"{paper}/ws/orders") as orders:
        recv_until(orders, "welcome")
        kite.price = 785.0
        filled = recv_until(orders, "order_update")["order"]
        assert filled["id"] == limit.json()["id"]
        assert filled["filled_price"] == 785.0
    assert client.get(f"{paper}/positions", headers=alice).json()[0]["quantity"] == 4
    assert kite.placed == []
    funds = client.get(f"{paper}/funds", headers=alice).json()
    assert client.post(f"{paper}/reconnect", headers=alice).status_code == 200
    assert client.get(f"{paper}/positions", headers=alice).json()[0]["quantity"] == 4
    assert client.get(f"{paper}/funds", headers=alice).json() == funds

    kite.stale = True
    # Restart just this fake Kite session to clear its snapshot cache.
    kite_runtime = client.app.state.accounts.get(kite_id)
    client.portal.call(kite_runtime.service.restart)
    refused = client.post(f"{paper}/orders", headers=alice, json=req)
    assert refused.status_code == 422
    assert "No current Zerodha price" in refused.json()["detail"]
