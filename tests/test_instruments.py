from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import Instrument, OptionContract
from app.brokers.fyers import parse_nse_instruments, parse_symbol_specs
from app.strategies.instruments import search_instruments
from tests.conftest import AUTH


FYERS_ROWS = """101,INFOSYS LIMITED,0,1,0.05,INE009A01021,x,2026-10-23,,NSE:INFY-EQ,10,10,1594,INFY
102,NIFTY50-INDEX,10,0,0.05,,x,2026-10-23,,NSE:NIFTY50-INDEX,10,10,26000,NIFTY
103,NIFTY ETF,9,1,0.05,INF,x,2026-10-23,,NSE:NIFTYBEES-EQ,10,10,10576,NIFTYBEES
"""


def test_fyers_nse_master_keeps_stocks_and_indexes_with_exact_symbols():
    got = parse_nse_instruments(FYERS_ROWS)
    assert [(item.symbol, item.ticker, item.kind) for item in got] == [
        ("NSE:NIFTY50-INDEX", "NIFTY", "index"),
        ("NSE:INFY-EQ", "INFY", "stock"),
    ]


def test_fyers_master_tick_and_lot_sizes():
    fo = "201,NIFTY 23 Nov 26 FUT,11,65,0.1,,x,2026-10-23,1795428600,NSE:NIFTY26NOVFUT,10,11,61471,NIFTY\n"
    assert parse_symbol_specs(FYERS_ROWS + fo) == {
        "NSE:INFY-EQ": (0.05, 1), "NSE:NIFTY50-INDEX": (0.05, 1), "NSE:NIFTYBEES-EQ": (0.05, 1),
        "NSE:NIFTY26NOVFUT": (0.1, 65),
    }


def test_instrument_search_ranks_ticker_before_company_name():
    items = [
        Instrument("NSE:ABC-EQ", "ABC", "ALPHA BETA COMPANY", "stock"),
        Instrument("NSE:ALPHA-EQ", "ALPHA", "ALPHA LIMITED", "stock"),
    ]
    assert [item.ticker for item in search_instruments(items, "alp", 10)] == ["ALPHA", "ABC"]


def test_instrument_search_endpoint_uses_account_broker(client, monkeypatch):
    broker = client.app.state.accounts.get(1).service.broker

    async def instruments(_exchange="NSE"):
        return [
            Instrument("NSE:NIFTY50-INDEX", "NIFTY", "NIFTY50-INDEX", "index"),
            Instrument("NSE:INFY-EQ", "INFY", "INFOSYS LIMITED", "stock"),
        ]

    monkeypatch.setattr(broker, "get_instruments", instruments)
    response = client.get("/api/strategies/instruments/search?account_id=1&q=inf", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == [{
        "symbol": "NSE:INFY-EQ", "ticker": "INFY", "name": "INFOSYS LIMITED", "kind": "stock",
    }]


def test_instrument_search_requires_owned_account(client):
    response = client.get("/api/strategies/instruments/search?account_id=999&q=inf", headers=AUTH)
    assert response.status_code == 404


@pytest.mark.parametrize("prefix", ["NSE", "NFO"])
def test_instrument_search_suggests_listed_options(client, monkeypatch, prefix):
    broker = client.app.state.accounts.get(1).service.broker
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    expiry = today + timedelta(days=7)
    call = f"{prefix}:NIFTY26DEC26000CE"
    put = f"{prefix}:NIFTY26DEC26000PE"
    future = f"{prefix}:NIFTY26DECFUT"

    async def instruments(_exchange):
        return [Instrument("NSE:NIFTY50-INDEX", "NIFTY", "NIFTY50-INDEX", "index")]

    async def catalogue():
        return {"NIFTY": [
            OptionContract(f"{prefix}:NIFTY26NOV26000CE", "CE", 26000, today - timedelta(days=1), 65),
            OptionContract(put, "PE", 26000, expiry, 65),
            OptionContract(call, "CE", 26000, expiry, 65),
        ]}

    monkeypatch.setattr(broker, "get_instruments", instruments)
    monkeypatch.setattr(broker, "get_option_catalogue", catalogue)

    async def futures():
        return [Instrument(future, "NIFTY", "NIFTY Futures 29 Dec 2026", "future")]

    monkeypatch.setattr(broker, "get_future_instruments", futures)

    def search(query, include_options=True, include_futures=False):
        response = client.get("/api/strategies/instruments/search", params={
            "account_id": 1, "q": query, "include_options": include_options, "include_futures": include_futures,
        }, headers=AUTH)
        assert response.status_code == 200
        return response.json()

    assert [item["symbol"] for item in search("nifty")] == ["NSE:NIFTY50-INDEX", call, put]
    assert search("nifty 26000 ce") == [{
        "symbol": call, "ticker": "NIFTY", "kind": "option", "name": f"NIFTY {expiry:%d %b %Y} 26000 CE",
        "lot_size": 65,
    }]
    assert [item["symbol"] for item in search(put.lower())] == [put]
    assert [item["kind"] for item in search("nifty", include_options=False)] == ["index"]
    assert [item["symbol"] for item in search("nifty", include_futures=True)] == [
        "NSE:NIFTY50-INDEX", future, call, put,
    ]
    assert [item["symbol"] for item in search("nifty dec fut", include_futures=True)] == [future]
    assert [item["symbol"] for item in search(future.lower(), include_futures=True)] == [future]
