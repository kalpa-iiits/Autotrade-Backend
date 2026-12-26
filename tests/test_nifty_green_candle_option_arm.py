import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import Candle, OptionContract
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
        self.entry_fill_at = None
        self.entry_order_id = None
        self.volumes = {}
        self.today_fills = []

    @property
    def held_symbol(self):
        return next(iter(self.positions), None)

    async def session_order_fills(self, day):
        return self.today_fills

    async def history(self, resolution, *, days):
        assert resolution == "1" and days == 0
        return [Candle(OPEN + timedelta(minutes=5), 25003, 25003, 25003, 25003)]

    async def option_contracts(self):
        return CHAIN

    async def preselect_option_symbols(self, symbols):
        self.watched = symbols
        return True

    async def save_strategy_state(self, state):
        self.strategy_state = state

    def checkpoint_in_background(self, state, *, publish):
        self.strategy_state.update(state)

    def symbol_position(self, symbol):
        return self.positions.get(symbol, 0)

    def fill(self, symbol, side, quantity, product, reason):
        order = Order(symbol=symbol, side=side, quantity=quantity, order_type=OrderType.LIMIT,
                      product=product, status=OrderStatus.FILLED, filled_price=self.prices[symbol],
                      filled_quantity=quantity, created_at=self.now, updated_at=self.now, reason=reason)
        self.orders.append(order)
        self.strategy.on_session_order_fill(order)
        return order

    async def buy(self, quantity, reason, *, symbol, product, submit_before,
                  option_entry_limits, option_price_guard):
        assert not self.positions and self.now < submit_before
        assert option_entry_limits.max_spread_points == 3
        assert option_price_guard == 600
        self.positions[symbol] = quantity
        self.entry_fill_at = self.now
        self.entry_order_id = self.fill(symbol, Side.BUY, quantity, product, reason).id

    async def close_position(self, symbol, quantity, reason, *, product):
        assert self.positions.pop(symbol) == quantity
        self.entry_fill_at = None
        self.entry_order_id = None
        self.fill(symbol, Side.SELL, quantity, product, reason)

    async def tick(self, minute, second, symbol, price):
        self.now = OPEN + timedelta(minutes=minute, seconds=second)
        self.prices[symbol] = price
        self.volumes[symbol] = self.volumes.get(symbol, 0) + 65
        await self.strategy.on_tick(arm.Tick(symbol, price, self.now,
                                             traded_epoch=int(self.now.timestamp()),
                                             traded_volume=self.volumes[symbol]))

    async def red_signal(self, minute, ce_open, ce_close, pe_open, pe_close, missing_ce=None):
        for second in range(0, 60, 5):
            if second != missing_ce:
                await self.tick(minute, second, CE, ce_open if second == 0 else ce_close)
            await self.tick(minute, second, PE, pe_open if second == 0 else pe_close)


def make_arm(monkeypatch):
    ctx = ArmContext()
    monkeypatch.setattr(arm, "utcnow", lambda: ctx.now)
    ctx.strategy = arm.NiftyGreenCandleOptionArm(arm.Strategy.Params(), ctx)
    return ctx


def test_live_arm_uses_percent_body_and_updates_trail_after_the_bar(monkeypatch):
    ctx = make_arm(monkeypatch)

    async def run():
        await ctx.strategy.on_start()
        await ctx.strategy.on_clock(OPEN + timedelta(minutes=5))
        assert ctx.watched == {CE, PE}
        await ctx.red_signal(5, 200, 190, 100, 94)
        await ctx.tick(6, 0, PE, 100)
        assert ctx.orders == []
        await ctx.red_signal(6, 200, 190, 100, 94)
        await ctx.tick(7, 0, CE, 100)
        await ctx.tick(7, 1, PE, 100)
        assert ctx.positions == {PE: 130}
        await ctx.tick(7, 6, PE, 140)
        await ctx.tick(7, 8, PE, 110)
        assert ctx.positions == {PE: 130}
        await ctx.tick(7, 10, PE, 120)
        assert [(o.side, o.symbol, o.quantity) for o in ctx.orders] == [
            (Side.BUY, PE, 130), (Side.SELL, PE, 130),
        ]
        assert ctx.orders[-1].reason == arm.STOP_REASON
        assert ctx.strategy_state["option_arm_trail"]["stop"] == 130
        assert ctx.strategy._current_basis().realized == 20

    asyncio.run(run())


def test_live_arm_requires_a_complete_signal_and_next_open_and_prefers_ce_on_tie(monkeypatch):
    ctx = make_arm(monkeypatch)

    async def run():
        await ctx.strategy.on_start()
        await ctx.strategy.on_clock(OPEN + timedelta(minutes=5))
        await ctx.red_signal(6, 200, 180, 100, 96, missing_ce=20)
        await ctx.tick(7, 0, CE, 100)
        await ctx.tick(7, 0, PE, 601)
        await ctx.tick(7, 1, PE, 100)
        assert ctx.orders == []
        await ctx.red_signal(8, 200, 190, 100, 95)
        # A quote repeating the previous positive cumulative volume is not a trade.
        ctx.now = OPEN + timedelta(minutes=9)
        await ctx.strategy.on_tick(arm.Tick(CE, 100, ctx.now, traded_epoch=int(ctx.now.timestamp()),
                                            traded_volume=ctx.volumes[CE]))
        await ctx.tick(9, 0, PE, 100)
        await ctx.tick(9, 4, CE, 75)
        assert ctx.positions == {CE: 65}
        ctx.prices[CE] = 77
        await ctx.strategy.on_clock(ctx.now + timedelta(minutes=30))
        assert ctx.orders[-1].reason == "30-minute option holding limit"

    asyncio.run(run())


@pytest.mark.parametrize("trades,exit_price,can_enter", [(35, 200, False), (1, 100, False), (1, 1200, True)])
def test_live_arm_restores_daily_limits_and_allows_large_gains(monkeypatch, trades, exit_price, can_enter):
    ctx = make_arm(monkeypatch)
    ctx.today_fills = [
        fill for i in range(trades)
        for fill in [(f"buy-{i}", CE, Side.BUY, 65, 200), (f"sell-{i}", CE, Side.SELL, 65, exit_price)]
    ]
    async def run():
        await ctx.strategy.on_start()
        await ctx.strategy.on_clock(OPEN + timedelta(minutes=5))
        await ctx.red_signal(6, 200, 190, 100, 95)
        await ctx.tick(7, 0, CE, 200)
        assert bool(ctx.orders) == can_enter

    asyncio.run(run())


def test_live_arm_restores_raised_stop_from_entry_order_id(monkeypatch):
    ctx = make_arm(monkeypatch)
    ctx.now = OPEN + timedelta(minutes=10)
    ctx.positions[CE] = 65
    ctx.entry_fill_at = OPEN + timedelta(minutes=7, microseconds=500)
    ctx.entry_order_id = "entry"
    ctx.today_fills = [("entry", CE, Side.BUY, 65, 100)]
    ctx.strategy_state["option_arm_trail"] = {"position": "entry", "peak": 150, "stop": 140}

    async def run():
        await ctx.strategy.on_start()
        await ctx.tick(10, 1, CE, 139)
        assert [(order.side, order.reason) for order in ctx.orders] == [(Side.SELL, arm.STOP_REASON)]

    asyncio.run(run())


def test_live_arm_selects_from_0920_open_and_rotates_daily_within_expiry(monkeypatch):
    ctx = make_arm(monkeypatch)
    ctx.strategy_state["option_arm_week"] = {"expiry": EXPIRY.isoformat(), "atm": 25500}
    first_reference = OPEN + timedelta(minutes=5)
    next_reference = first_reference + timedelta(days=4)
    history_calls = []

    async def chain():
        return [
            OptionContract(f"{strike}{kind}", kind, strike, EXPIRY, 65)
            for strike in (25100, 25150, 25200, 25300, 25350, 25400, 25500, 25550, 25600)
            for kind in ("CE", "PE")
        ]

    async def history(resolution, *, days):
        assert resolution == "1" and days == 0
        history_calls.append(ctx.now.date())
        if len(history_calls) == 1:
            return [Candle(first_reference - timedelta(minutes=1), 26000, 26000, 26000, 26000)]
        return [
            Candle(first_reference - timedelta(minutes=1), 26000, 26000, 26000, 26000),
            Candle(first_reference, 25340, 25340, 25340, 25340),
            Candle(first_reference + timedelta(minutes=1), 25370, 25370, 25370, 25370),
            Candle(next_reference, 25360, 25360, 25360, 25360),
        ]

    monkeypatch.setattr(ctx, "option_contracts", chain)
    monkeypatch.setattr(ctx, "history", history)

    async def run():
        await ctx.strategy.on_start()
        await ctx.strategy.on_clock(OPEN)
        assert ctx.watched == set() and not history_calls
        await ctx.strategy.on_clock(first_reference)
        assert ctx.watched == set()
        await ctx.strategy.on_clock(first_reference + timedelta(seconds=5))
        assert ctx.watched == {"25100CE", "25500PE"}
        assert ctx.strategy_state["option_arm_daily_selection"]["atm"] == 25300
        ctx.now = first_reference + timedelta(minutes=10)
        await ctx.strategy.on_start()
        await ctx.strategy.on_clock(ctx.now)
        assert ctx.watched == {"25100CE", "25500PE"}
        assert history_calls == [OPEN.date(), OPEN.date()]
        ctx.now = next_reference
        await ctx.strategy.on_clock(next_reference)
        assert ctx.watched == {"25200CE", "25600PE"}
        assert ctx.strategy_state["option_arm_daily_selection"]["expiry"] == EXPIRY.isoformat()
        assert history_calls == [OPEN.date(), OPEN.date(), next_reference.date()]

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
