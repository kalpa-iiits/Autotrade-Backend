import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import OptionContract
from app.orders.schemas import Order, OrderStatus, OrderType, Side
from app.strategies.builtin import nifty_green_candle_option_arm as arm
from app.strategies.deployments import NIFTY_GREEN_OPTION_ARM, NIFTY_RED_CANDLE_SHORT
from tests.conftest import ACCOUNT
from tests.test_strategies import AUTH, deploy  # noqa: F401 (fixture)

OPEN = datetime(2026, 12, 24, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
EXPIRY = OPEN.date() + timedelta(days=5)
SPOT = "NSE:NIFTY50-INDEX"
CE, PE = "NSE:NIFTY26DEC24800CE", "NSE:NIFTY26DEC25200PE"
CHAIN = [
    OptionContract(CE, "CE", 24800, EXPIRY, 65),
    OptionContract(PE, "PE", 25200, EXPIRY, 65),
    OptionContract("ATM-CE", "CE", 25000, EXPIRY, 65),
    OptionContract("ATM-PE", "PE", 25000, EXPIRY, 65),
]


class ArmContext:
    symbol = SPOT
    broker_name = "fyers"
    dropped_ticks = 0
    order_pending = False
    entry_order_pending = False
    entry_orders_available = True
    pending_order_symbols = frozenset()

    def __init__(self):
        self.strategy_state = {"option_arm_units": {"ce": 65, "pe": 130}}
        self.positions = {}
        self.now = OPEN
        self.orders = []
        self.prices = {}
        self.watched = set()

    @property
    def held_symbol(self):
        return next(iter(self.positions), None)

    async def session_order_fills(self, day):
        return []

    async def option_contracts(self):
        return CHAIN

    async def preselect_option_symbols(self, symbols):
        self.watched = symbols
        return True

    async def save_strategy_state(self, state):
        self.strategy_state = state

    def symbol_position(self, symbol):
        return self.positions.get(symbol, 0)

    def fill(self, symbol, side, quantity, product, reason):
        order = Order(symbol=symbol, side=side, quantity=quantity, order_type=OrderType.LIMIT,
                      product=product, status=OrderStatus.FILLED, filled_price=self.prices[symbol],
                      filled_quantity=quantity, created_at=self.now, updated_at=self.now, reason=reason)
        self.orders.append(order)
        self.strategy.on_session_order_fill(order)

    async def buy(self, quantity, reason, *, symbol, product, submit_before, option_entry_limits):
        assert not self.positions and self.now < submit_before
        assert option_entry_limits.max_spread_points == 3
        self.positions[symbol] = quantity
        self.fill(symbol, Side.BUY, quantity, product, reason)

    async def close_position(self, symbol, quantity, reason, *, product):
        assert self.positions.pop(symbol) == quantity
        self.fill(symbol, Side.SELL, quantity, product, reason)


def test_live_arm_chooses_stronger_chart_and_halts_both_after_loss(monkeypatch):
    ctx = ArmContext()
    monkeypatch.setattr(arm, "utcnow", lambda: ctx.now)
    ctx.strategy = arm.NiftyGreenCandleOptionArm(arm.Strategy.Params(), ctx)

    async def tick(minute, second, symbol, price):
        ctx.now = OPEN + timedelta(minutes=minute, seconds=second)
        ctx.prices[symbol] = price
        await ctx.strategy.on_tick(arm.Tick(symbol, price, ctx.now))

    async def run():
        await ctx.strategy.on_start()
        for i in range(10):
            await tick(i, 0, SPOT, 25003)
            await tick(i, 0, CE, 100)
            await tick(i, 0, PE, 100)
        await tick(9, 59, CE, 103)
        await tick(9, 59, PE, 105)
        assert ctx.orders == []
        await tick(10, 0, SPOT, 25003)
        await tick(10, 0, CE, 100)
        await tick(10, 1, PE, 100)
        assert ctx.positions == {PE: 130}
        await tick(10, 30, PE, 20)
        await tick(11, 0, SPOT, 25003)
        assert [(o.side, o.symbol, o.quantity) for o in ctx.orders] == [
            (Side.BUY, PE, 130), (Side.SELL, PE, 130),
        ]
        assert ctx.orders[-1].reason == arm.STOP_REASON
        assert ctx.strategy.halted
        assert ctx.strategy_state["option_arm_halt_day"] == OPEN.date().isoformat()
        assert not ctx.positions

    asyncio.run(run())


@pytest.mark.parametrize("broker_name,credentials", [
    ("fyers", {"client_id": "test-client", "secret_key": "test-secret"}),
    ("arrow", {"app_id": "test-client", "app_secret": "test-secret", "checksum_id": "test-checksum", "arrow_user_id": "test-user"}),
])
def test_ce_pe_arm_validates_and_saves_one_instance_per_live_account(deploy, monkeypatch, broker_name, credentials):
    client = deploy(NIFTY_RED_CANDLE_SHORT, NIFTY_GREEN_OPTION_ARM)
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(arm, "utcnow", lambda: OPEN)
    catalog = client.get(f"/api/strategies/catalog/{NIFTY_RED_CANDLE_SHORT.key}", headers=AUTH).json()
    assert catalog["green_option_arm"]["brokers"] == ["fyers", "arrow"]
    base = {"deployment_key": arm.OPTIONS_ARM_KEY, "account_id": ACCOUNT, "ce_quantity": 65, "pe_quantity": 130}
    refused = client.post("/api/strategies/opening-option-pair", headers=AUTH, json=base)
    assert refused.status_code == 422

    account = client.post("/api/accounts", headers=AUTH, json={
        "label": broker_name, "broker": broker_name, "credentials": credentials,
    })
    assert account.status_code == 201, account.text
    account_id = account.json()["id"]
    original_service = runner.service

    async def chain(symbol):
        assert symbol == SPOT
        return [OptionContract(c.symbol, c.kind, c.strike, OPEN.date().replace(year=2099), c.lot) for c in CHAIN]

    service = SimpleNamespace(name=broker_name, require=lambda: SimpleNamespace(get_option_contracts=chain))
    monkeypatch.setattr(runner, "service", lambda requested: service if requested == account_id else original_service(requested))
    started = []

    async def start(instance_id, *, manual_start):
        from app.core import db
        from app.strategies.models import StrategyInstance

        assert manual_start
        async with db.session() as session, session.begin():
            row = await session.get(StrategyInstance, instance_id)
            row.status = "running"
        started.append(instance_id)

    monkeypatch.setattr(runner, "start", start)
    payload = {**base, "account_id": account_id}
    bad = client.post("/api/strategies/opening-option-pair", headers=AUTH, json={**payload, "ce_quantity": 66})
    assert bad.status_code == 422 and "multiple of 65" in bad.json()["detail"]
    result = client.post("/api/strategies/opening-option-pair", headers=AUTH, json=payload)
    assert result.status_code == 201, result.text
    row, = result.json()["strategies"]
    assert row["green_option_arm_units"] == {"ce": 65, "pe": 130}
    assert row["status"] == "running" and started == [row["id"]]
