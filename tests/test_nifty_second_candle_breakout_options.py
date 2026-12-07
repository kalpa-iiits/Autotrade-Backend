import asyncio
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import Candle, OptionContract, OptionGreeks, OrderError
from app.strategies.base import Tick
from app.strategies.builtin.nifty_second_candle_breakout_options import (
    EXIT_RETRY,
    HalfDeltaOptionLegs,
    NiftySecondCandleBreakoutOptions,
    OPTION_SNAPSHOT_FRESH_SECONDS,
    pick_half_delta_contract,
)
from app.strategies.deployments import DEPLOYMENTS


IST = ZoneInfo("Asia/Kolkata")
DAY = date(2026, 1, 2)
EXPIRY = date(2026, 12, 1)


def option_chain() -> list[OptionContract]:
    return [
        OptionContract(f"NSE:NIFTY0112{strike}{kind}", kind, float(strike), EXPIRY, 65)
        for strike in (24_900, 24_950, 25_000, 25_050, 25_100)
        for kind in ("CE", "PE")
    ]


def option_greeks() -> list[OptionGreeks]:
    return [
        # Wrong-signed rows are deliberately closest to 0.50 and must be ignored.
        OptionGreeks("NSE:NIFTY011224900CE", "CE", 24_900, EXPIRY, -0.500, bid=120, ask=121),
        OptionGreeks("NSE:NIFTY011224950CE", "CE", 24_950, EXPIRY, +0.470, bid=110, ask=111),
        OptionGreeks("NSE:NIFTY011225000CE", "CE", 25_000, EXPIRY, +0.510, bid=100, ask=101),
        OptionGreeks("NSE:NIFTY011225100PE", "PE", 25_100, EXPIRY, +0.500, bid=120, ask=121),
        OptionGreeks("NSE:NIFTY011225050PE", "PE", 25_050, EXPIRY, -0.430, bid=110, ask=111),
        OptionGreeks("NSE:NIFTY011225000PE", "PE", 25_000, EXPIRY, -0.490, bid=100, ask=101),
    ]


def test_half_delta_picker_uses_positive_call_and_negative_put_delta():
    contracts = option_chain()
    rows = option_greeks()

    call_greek, call = pick_half_delta_contract(contracts, rows, "CE", EXPIRY)
    put_greek, put = pick_half_delta_contract(contracts, rows, "PE", EXPIRY)

    assert call is not None and call.symbol == "NSE:NIFTY011225000CE"
    assert call_greek is not None and call_greek.delta == pytest.approx(+0.51)
    assert put is not None and put.symbol == "NSE:NIFTY011225000PE"
    assert put_greek is not None and put_greek.delta == pytest.approx(-0.49)


class OptionCtx:
    def __init__(self, *, quantity: int = 140):
        self.position = 0
        self.quantity = quantity
        self.last_price = 25_000.0
        self.held_symbol = None
        self.order_pending = False
        self.entry_order_pending = False
        self.entry_orders_available = True
        self.calls: list[tuple[str, int, str, str | None]] = []
        self.entry_limits = []
        self.logs: list[str] = []

    async def option_contracts(self):
        return option_chain()

    async def preselect_option_symbols(self, symbols):
        return True

    async def buy(self, quantity=None, reason=None, symbol=None, product=None, max_price=None, *, option_entry_limits=None):
        self.calls.append(("BUY", quantity, symbol, reason))
        self.entry_limits.append(option_entry_limits)
        self.position += quantity
        self.held_symbol = symbol

    async def sell(self, quantity=None, reason=None, symbol=None, product=None):
        self.calls.append(("SELL", quantity, symbol, reason))
        self.position -= quantity

    def log(self, message):
        self.logs.append(message)


class GreeksOptionCtx(OptionCtx):
    async def option_greeks(self, expiry):
        assert expiry == EXPIRY
        return option_greeks()


def fixed_option_day(monkeypatch):
    import app.strategies.builtin.nifty_second_candle_breakout_options as module

    class Now(datetime):
        @staticmethod
        def now(tz=None):
            return datetime(2026, 12, 1, 12, 0, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", Now)


def test_option_signals_buy_half_delta_contracts_and_exit_the_held_symbol(monkeypatch):
    fixed_option_day(monkeypatch)

    async def scenario():
        ctx = GreeksOptionCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        await legs._snapshot_task
        await legs.buy(reason="long reference-high cross")
        assert legs.position == 130
        await legs.exit("target +200")
        await legs.sell(reason="short reference-low cross")
        assert legs.position == -130
        await legs.exit("stop -5")
        return ctx

    ctx = asyncio.run(scenario())
    assert [(side, quantity, symbol) for side, quantity, symbol, _ in ctx.calls] == [
        ("BUY", 130, "NSE:NIFTY011225000CE"),
        ("SELL", 130, "NSE:NIFTY011225000CE"),
        ("BUY", 130, "NSE:NIFTY011225000PE"),
        ("SELL", 130, "NSE:NIFTY011225000PE"),
    ]
    assert "delta +0.510" in ctx.calls[0][3]
    assert "delta -0.490" in ctx.calls[2][3]
    assert all(limits.stream_only for limits in ctx.entry_limits)


def test_option_snapshot_warmup_is_single_flight_and_reused_at_entry(monkeypatch):
    fixed_option_day(monkeypatch)

    class CountingCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.contract_calls = 0
            self.greek_calls = 0

        async def option_contracts(self):
            self.contract_calls += 1
            return await super().option_contracts()

        async def option_greeks(self, expiry):
            self.greek_calls += 1
            return await super().option_greeks(expiry)

    async def scenario():
        ctx = CountingCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        first = legs._snapshot_task
        legs.warm_option_snapshot()
        assert first is not None and legs._snapshot_task is first
        await first
        await legs.buy(reason="preloaded long cross")
        await legs.stop_option_snapshot_warmup()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.contract_calls == 1
    assert ctx.greek_calls == 1
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY011225000CE")


def test_fresh_option_snapshot_is_reused_while_background_refresh_is_pending(monkeypatch):
    fixed_option_day(monkeypatch)

    class CountingCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.greek_calls = 0
            self.refresh_started = asyncio.Event()

        async def option_greeks(self, expiry):
            self.greek_calls += 1
            if self.greek_calls == 2:
                self.refresh_started.set()
                await asyncio.Future()
            return await super().option_greeks(expiry)

    async def scenario():
        ctx = CountingCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        await legs._snapshot_task
        loop = asyncio.get_running_loop()
        original_time = loop.time
        monkeypatch.setattr(loop, "time", lambda: original_time() + 30.1)
        legs.warm_option_snapshot()
        refresh = legs._snapshot_task
        await asyncio.wait_for(ctx.refresh_started.wait(), timeout=0.5)
        await asyncio.wait_for(legs.buy(reason="fresh cached long cross during refresh"), timeout=0.5)
        assert refresh is not None and not refresh.done()
        await legs.stop_option_snapshot_warmup()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.greek_calls == 2  # initial warmup and the already-running background refresh
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY011225000CE")


def test_option_snapshot_presubscribes_selected_call_and_put_and_cleans_up(monkeypatch):
    fixed_option_day(monkeypatch)

    class SubscriptionCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.preselected: list[set[str]] = []

        async def preselect_option_symbols(self, symbols):
            self.preselected.append(set(symbols))
            return True

    async def scenario():
        ctx = SubscriptionCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        await legs._snapshot_task
        await legs.stop_option_snapshot_warmup()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.preselected == [
        {"NSE:NIFTY011225000CE", "NSE:NIFTY011225000PE"},
        set(),
    ]


def test_strike_rotation_publishes_new_pair_before_retiring_old_books(monkeypatch):
    fixed_option_day(monkeypatch)
    old_call = "NSE:NIFTY011225000CE"
    new_call = "NSE:NIFTY011224950CE"
    new_put = "NSE:NIFTY011225050PE"
    old_pair = {old_call, "NSE:NIFTY011225000PE"}
    new_pair = {new_call, new_put}

    class RotatingCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.preselected = []
            self.add_started = asyncio.Event()
            self.finish_add = asyncio.Event()
            self.cleanup_started = asyncio.Event()
            self.finish_cleanup = asyncio.Event()

        async def option_greeks(self, expiry):
            if self.preselected:
                return [
                    OptionGreeks(new_call, "CE", 24_950, expiry, 0.5, bid=110, ask=111),
                    OptionGreeks(new_put, "PE", 25_050, expiry, -0.5, bid=110, ask=111),
                ]
            return await super().option_greeks(expiry)

        async def preselect_option_symbols(self, symbols):
            self.preselected.append(set(symbols))
            if symbols == old_pair | new_pair:
                self.add_started.set()
                await self.finish_add.wait()
            elif symbols == new_pair:
                self.cleanup_started.set()
                await self.finish_cleanup.wait()
            return True

    async def scenario():
        ctx = RotatingCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        await legs._snapshot_task
        loop = asyncio.get_running_loop()
        original_time = loop.time
        monkeypatch.setattr(loop, "time", lambda: original_time() + 30.1)
        legs.warm_option_snapshot()
        refresh = legs._snapshot_task

        await asyncio.wait_for(ctx.add_started.wait(), timeout=0.5)
        assert ctx.preselected == [old_pair, old_pair | new_pair]
        await asyncio.wait_for(legs.buy(reason="cross while new books are added"), timeout=0.5)
        await legs.exit("flat before the next cross")
        assert [row[:3] for row in ctx.calls] == [("BUY", 130, old_call), ("SELL", 130, old_call)]

        ctx.finish_add.set()
        await asyncio.wait_for(ctx.cleanup_started.wait(), timeout=0.5)
        assert ctx.preselected == [old_pair, old_pair | new_pair, new_pair]
        await asyncio.wait_for(legs.buy(reason="cross while old books are retired"), timeout=0.5)
        assert ctx.calls[-1][:3] == ("BUY", 130, new_call)
        assert refresh is not None and not refresh.done()

        ctx.finish_cleanup.set()
        await asyncio.wait_for(refresh, timeout=0.5)

    asyncio.run(scenario())


@pytest.mark.parametrize("subscription_ok", [True, False], ids=["confirmed", "failed"])
def test_trigger_requires_successful_background_preselection(monkeypatch, subscription_ok):
    fixed_option_day(monkeypatch)

    class SubscriptionCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.subscribe_started = asyncio.Event()
            self.release_subscription = asyncio.Event()

        async def preselect_option_symbols(self, symbols):
            self.subscribe_started.set()
            await self.release_subscription.wait()
            return subscription_ok

    async def scenario():
        ctx = SubscriptionCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        warm_task = legs._snapshot_task
        assert warm_task is not None
        await asyncio.wait_for(ctx.subscribe_started.wait(), timeout=0.5)

        await asyncio.wait_for(legs.buy(reason="cross while subscription is pending"), timeout=0.5)
        assert ctx.calls == []
        ctx.release_subscription.set()
        await asyncio.wait_for(asyncio.gather(warm_task, return_exceptions=True), timeout=0.5)
        assert ctx.calls == []

        await legs.buy(reason="fresh cross after subscription completed")
        return ctx

    ctx = asyncio.run(scenario())
    expected = [("BUY", 130, "NSE:NIFTY011225000CE")] if subscription_ok else []
    assert [row[:3] for row in ctx.calls] == expected


def test_stale_option_snapshot_waits_for_background_refresh_before_a_later_entry(monkeypatch):
    fixed_option_day(monkeypatch)

    class CountingCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.contract_calls = 0
            self.greek_calls = 0

        async def option_contracts(self):
            self.contract_calls += 1
            return await super().option_contracts()

        async def option_greeks(self, expiry):
            self.greek_calls += 1
            return await super().option_greeks(expiry)

    async def scenario():
        ctx = CountingCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        assert legs._snapshot_task is not None
        await legs._snapshot_task
        loop = asyncio.get_running_loop()
        original_time = loop.time
        monkeypatch.setattr(loop, "time", lambda: original_time() + OPTION_SNAPSHOT_FRESH_SECONDS + 1)
        await legs.buy(reason="stale-cache long cross")
        assert ctx.calls == []
        assert ctx.contract_calls == ctx.greek_calls == 1
        assert any("live option snapshot unavailable" in message for message in ctx.logs)

        legs.warm_option_snapshot()
        await legs._snapshot_task
        assert ctx.calls == []
        await legs.buy(reason="new long cross after background refresh")
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.contract_calls == 1  # static metadata stays warm
    assert ctx.greek_calls == 2  # live delta is refreshed
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY011225000CE")


def test_stale_entry_does_not_bypass_the_background_option_warm_budget(monkeypatch):
    import app.strategies.builtin.nifty_second_candle_breakout_options as module

    fixed_option_day(monkeypatch)
    monkeypatch.setattr(module, "OPTION_SNAPSHOT_WARM_MAX_PER_DAY", 2)

    class CountingCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.greek_calls = 0
            self.warm_calls = 0

        async def option_greeks(self, expiry):
            self.greek_calls += 1
            return await super().option_greeks(expiry)

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            if self.warm_calls >= daily_limit:
                raise OrderError("daily option-chain warm-up quota exhausted")
            self.warm_calls += 1
            if request_started is not None:
                request_started()
            return await self.option_greeks(expiry)

        def option_chain_warm_available(self, daily_limit):
            return self.warm_calls < daily_limit

    async def scenario():
        ctx = CountingCtx()
        legs = HalfDeltaOptionLegs(ctx)
        loop = asyncio.get_running_loop()
        original_time = loop.time
        age_offset = 0
        monkeypatch.setattr(loop, "time", lambda: original_time() + age_offset)
        for expected in (1, 2):
            legs.warm_option_snapshot()
            await legs._snapshot_task
            assert ctx.greek_calls == expected
            age_offset += OPTION_SNAPSHOT_FRESH_SECONDS + 1

        legs.warm_option_snapshot()  # budget exhausted: no third background broker request
        assert ctx.greek_calls == 2

        await legs.buy(reason="real trigger after warm budget")
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.greek_calls == 2
    assert ctx.calls == []
    assert any("live option snapshot unavailable" in message for message in ctx.logs)


def test_cold_trigger_skips_without_cancelling_a_pending_warm_permit(monkeypatch):
    fixed_option_day(monkeypatch)

    class BlockingWarmCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.warm_started = asyncio.Event()
            self.direct_calls = 0

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            self.warm_started.set()
            await asyncio.Future()

        async def option_greeks(self, expiry):
            self.direct_calls += 1
            return await super().option_greeks(expiry)

    async def scenario():
        ctx = BlockingWarmCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        warm_task = legs._snapshot_task
        assert warm_task is not None
        await asyncio.wait_for(ctx.warm_started.wait(), timeout=0.5)
        await asyncio.wait_for(legs.buy(reason="trigger while warm permit is blocked"), timeout=0.5)
        assert not warm_task.done()
        await legs.stop_option_snapshot_warmup()
        return ctx, warm_task

    ctx, warm_task = asyncio.run(scenario())
    assert warm_task.cancelled()
    assert ctx.direct_calls == 0
    assert ctx.calls == []
    assert any("live option snapshot unavailable" in message for message in ctx.logs)


def test_cold_trigger_skips_while_dispatched_warm_request_continues(monkeypatch):
    fixed_option_day(monkeypatch)

    class DispatchedWarmCtx(GreeksOptionCtx):
        def __init__(self):
            super().__init__()
            self.request_dispatched = asyncio.Event()
            self.release_response = asyncio.Event()
            self.direct_calls = 0

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            if request_started is not None:
                request_started()
            self.request_dispatched.set()
            await self.release_response.wait()
            return option_greeks()

        async def option_greeks(self, expiry):
            self.direct_calls += 1
            return await super().option_greeks(expiry)

    async def scenario():
        ctx = DispatchedWarmCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        warm_task = legs._snapshot_task
        assert warm_task is not None
        await asyncio.wait_for(ctx.request_dispatched.wait(), timeout=0.5)

        await asyncio.wait_for(legs.buy(reason="trigger during physical warm request"), timeout=0.5)
        assert not warm_task.done()
        assert ctx.calls == []
        assert ctx.direct_calls == 0
        ctx.release_response.set()
        await asyncio.wait_for(warm_task, timeout=0.5)
        assert ctx.calls == []

        await legs.buy(reason="later valid crossing")
        return ctx, warm_task

    ctx, warm_task = asyncio.run(scenario())
    assert warm_task.done() and not warm_task.cancelled()
    assert ctx.direct_calls == 0
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY011225000CE")


def test_distinct_call_put_expiries_refresh_greeks_in_parallel(monkeypatch):
    fixed_option_day(monkeypatch)
    call_expiry = date(2026, 12, 3)
    put_expiry = date(2026, 12, 10)

    class SplitExpiryCtx(OptionCtx):
        def __init__(self):
            super().__init__()
            self.started = 0
            self.both_started = asyncio.Event()

        async def option_contracts(self):
            return [
                OptionContract("NSE:NIFTY031225000CE", "CE", 25_000, call_expiry, 65),
                OptionContract("NSE:NIFTY101225000PE", "PE", 25_000, put_expiry, 65),
            ]

        async def option_greeks(self, expiry):
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=0.2)
            kind = "CE" if expiry == call_expiry else "PE"
            symbol = f"NSE:NIFTY{'03' if kind == 'CE' else '10'}1225000{kind}"
            delta = 0.5 if kind == "CE" else -0.5
            return [OptionGreeks(symbol, kind, 25_000, expiry, delta, bid=100, ask=101)]

    async def scenario():
        ctx = SplitExpiryCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        snapshot = await legs._snapshot_task
        return ctx, snapshot

    ctx, snapshot = asyncio.run(scenario())
    assert ctx.started == 2
    assert set(snapshot.greeks_by_expiry) == {call_expiry, put_expiry}


@pytest.mark.parametrize("entry_method", ["buy", "sell"])
def test_cold_trigger_never_fetches_option_data_or_subscribes(monkeypatch, entry_method):
    fixed_option_day(monkeypatch)

    class ColdCtx(OptionCtx):
        async def option_contracts(self):
            pytest.fail("A cold trigger fetched option contracts")

        async def option_greeks(self, expiry):
            pytest.fail("A cold trigger fetched option Greeks")

        async def preselect_option_symbols(self, symbols):
            pytest.fail("A cold trigger subscribed to option quotes")

    async def scenario():
        ctx = ColdCtx()
        legs = HalfDeltaOptionLegs(ctx)
        await asyncio.wait_for(
            getattr(legs, entry_method)(reason="cold trigger"), timeout=0.5,
        )
        assert legs._snapshot_task is legs._contracts_task is None
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.calls == []
    assert any("live option snapshot unavailable" in message for message in ctx.logs)


def test_trigger_skips_without_waiting_for_a_split_expiry_warmup(monkeypatch):
    fixed_option_day(monkeypatch)
    call_expiry = date(2026, 12, 3)
    put_expiry = date(2026, 12, 10)

    class SplitWarmCtx(OptionCtx):
        def __init__(self):
            super().__init__()
            self.started = {call_expiry: asyncio.Event(), put_expiry: asyncio.Event()}
            self.release_call = asyncio.Event()
            self.release_put = asyncio.Event()
            self.direct_expiries = []

        async def option_contracts(self):
            return [
                OptionContract("NSE:NIFTY031225000CE", "CE", 25_000, call_expiry, 65),
                OptionContract("NSE:NIFTY101225000PE", "PE", 25_000, put_expiry, 65),
            ]

        @staticmethod
        def rows(expiry):
            kind = "CE" if expiry == call_expiry else "PE"
            symbol = f"NSE:NIFTY{'03' if kind == 'CE' else '10'}1225000{kind}"
            return [OptionGreeks(
                symbol, kind, 25_000, expiry, 0.5 if kind == "CE" else -0.5,
                bid=100, ask=101,
            )]

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            if request_started is not None:
                request_started()
            self.started[expiry].set()
            if expiry == call_expiry:
                await self.release_call.wait()
            else:
                await self.release_put.wait()
            return self.rows(expiry)

        async def option_greeks(self, expiry):
            self.direct_expiries.append(expiry)
            return self.rows(expiry)

    async def scenario():
        ctx = SplitWarmCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        warm_task = legs._snapshot_task
        assert warm_task is not None
        await asyncio.wait_for(asyncio.gather(*(started.wait() for started in ctx.started.values())), timeout=0.5)

        await asyncio.wait_for(legs.buy(reason="CE trigger before its snapshot is ready"), timeout=0.5)
        assert ctx.calls == []
        assert not warm_task.done()
        ctx.release_call.set()
        await asyncio.wait_for(legs.buy(reason="CE trigger while the PE refresh is pending"), timeout=0.5)
        assert ctx.calls == []
        assert not warm_task.done()  # the unrelated PE request stayed in flight

        ctx.release_put.set()
        await asyncio.wait_for(warm_task, timeout=0.5)
        await asyncio.wait_for(legs.buy(reason="fresh CE trigger with prepared snapshot"), timeout=0.5)
        return ctx, warm_task

    ctx, warm_task = asyncio.run(scenario())
    assert warm_task.done() and not warm_task.cancelled()
    assert ctx.direct_expiries == []
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY031225000CE")


@pytest.mark.parametrize(
    ("successful_kind", "entry_method", "successful_expiry", "expected_symbol"),
    [
        ("CE", "buy", date(2026, 12, 3), "NSE:NIFTY031225000CE"),
        ("PE", "sell", date(2026, 12, 10), "NSE:NIFTY101225000PE"),
    ],
)
def test_one_expiry_failure_preserves_other_side_and_allows_its_entry(
    monkeypatch, successful_kind, entry_method, successful_expiry, expected_symbol,
):
    fixed_option_day(monkeypatch)
    call_expiry = date(2026, 12, 3)
    put_expiry = date(2026, 12, 10)

    class PartialExpiryCtx(OptionCtx):
        async def option_contracts(self):
            return [
                OptionContract("NSE:NIFTY031225000CE", "CE", 25_000, call_expiry, 65),
                OptionContract("NSE:NIFTY101225000PE", "PE", 25_000, put_expiry, 65),
            ]

        async def option_greeks(self, expiry):
            if expiry != successful_expiry:
                raise OrderError(f"option chain unavailable for {expiry}")
            delta = 0.5 if successful_kind == "CE" else -0.5
            return [
                OptionGreeks(
                    expected_symbol, successful_kind, 25_000, expiry, delta,
                    bid=100, ask=101,
                )
            ]

    async def scenario():
        ctx = PartialExpiryCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        snapshot = await legs._snapshot_task
        await getattr(legs, entry_method)(reason="trigger with unrelated expiry failure")
        return ctx, snapshot

    ctx, snapshot = asyncio.run(scenario())
    assert set(snapshot.greeks_by_expiry) == {successful_expiry}
    assert ctx.calls[0][:3] == ("BUY", 130, expected_symbol)


def test_trigger_does_not_bypass_warm_quota_when_only_the_other_side_is_prepared(monkeypatch):
    fixed_option_day(monkeypatch)
    call_expiry = date(2026, 12, 3)
    put_expiry = date(2026, 12, 10)

    class OppositeWarmCtx(OptionCtx):
        def __init__(self):
            super().__init__()
            self.direct_expiries = []

        async def option_contracts(self):
            return [
                OptionContract("NSE:NIFTY031225000CE", "CE", 25_000, call_expiry, 65),
                OptionContract("NSE:NIFTY101225000PE", "PE", 25_000, put_expiry, 65),
            ]

        @staticmethod
        def rows(expiry):
            kind = "CE" if expiry == call_expiry else "PE"
            symbol = f"NSE:NIFTY{'03' if kind == 'CE' else '10'}1225000{kind}"
            return [OptionGreeks(
                symbol, kind, 25_000, expiry, 0.5 if kind == "CE" else -0.5,
                bid=100, ask=101,
            )]

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            if request_started is not None:
                request_started()
            if expiry == call_expiry:
                raise OrderError("warm quota exhausted before CE request")
            return self.rows(expiry)

        async def option_greeks(self, expiry):
            self.direct_expiries.append(expiry)
            return self.rows(expiry)

    async def scenario():
        ctx = OppositeWarmCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        warm = await legs._snapshot_task
        assert set(warm.greeks_by_expiry) == {put_expiry}
        await legs.buy(reason="CE trigger after partial warm quota")
        assert ctx.calls == []
        assert any("live option snapshot unavailable" in message for message in ctx.logs)
        await legs.sell(reason="later PE trigger with prepared data")
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.direct_expiries == []
    assert ctx.calls[0][:3] == ("BUY", 130, "NSE:NIFTY101225000PE")


def test_option_snapshot_still_fails_when_every_expiry_request_fails(monkeypatch):
    fixed_option_day(monkeypatch)
    call_expiry = date(2026, 12, 3)
    put_expiry = date(2026, 12, 10)

    class FailedExpiryCtx(OptionCtx):
        async def option_contracts(self):
            return [
                OptionContract("NSE:NIFTY031225000CE", "CE", 25_000, call_expiry, 65),
                OptionContract("NSE:NIFTY101225000PE", "PE", 25_000, put_expiry, 65),
            ]

        async def option_greeks(self, expiry):
            raise OrderError(f"option chain unavailable for {expiry}")

    async def scenario():
        ctx = FailedExpiryCtx()
        legs = HalfDeltaOptionLegs(ctx)
        legs.warm_option_snapshot()
        with pytest.raises(OrderError, match="option chain unavailable"):
            await legs._snapshot_task
        await legs.buy(reason="trigger while every expiry is unavailable")
        return ctx, legs

    ctx, legs = asyncio.run(scenario())
    assert ctx.calls == []
    assert legs._option_snapshot is None
    assert any("live option snapshot unavailable" in message for message in ctx.logs)


def test_strategy_stop_cancels_inflight_option_snapshot_warmup():
    async def scenario():
        class BlockingCtx(LiveStrategyCtx):
            def __init__(self):
                super().__init__()
                self.started = asyncio.Event()

            async def option_contracts(self):
                self.started.set()
                await asyncio.Future()

            async def option_greeks(self, expiry):
                return option_greeks()

        ctx = BlockingCtx()
        strategy = NiftySecondCandleBreakoutOptions(
            NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        strategy.reference_high = 110.0
        strategy.reference_low = 95.0
        strategy._minute_prices = [108.0]
        strategy._warm_option_snapshot(at("09:25"))
        task = strategy.ctx._snapshot_task
        assert task is not None
        await ctx.started.wait()
        await strategy.on_stop()
        return task

    task = asyncio.run(scenario())
    assert task.cancelled()


def test_option_snapshot_presubscribes_as_soon_as_armed_even_far_from_boundaries(monkeypatch):
    fixed_option_day(monkeypatch)

    async def scenario():
        class WarmCtx(LiveStrategyCtx):
            def __init__(self):
                super().__init__()
                self.preselected = []

            async def option_contracts(self):
                return option_chain()

            async def option_greeks(self, expiry):
                return option_greeks()

            async def preselect_option_symbols(self, symbols):
                self.preselected.append(set(symbols))
                return True

        ctx = WarmCtx()
        strategy = NiftySecondCandleBreakoutOptions(
            NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            strategy.reference_high = 25_200.0
            strategy.reference_low = 24_800.0
            strategy._minute_prices = [25_000.0]
            strategy.long_armed = strategy.short_armed = False
            strategy._warm_option_snapshot(at("09:25"))
            assert strategy.ctx._snapshot_task is None

            strategy.long_armed = strategy.short_armed = True
            strategy._warm_option_snapshot(at("09:25").replace(second=1))
            task = strategy.ctx._snapshot_task
            assert task is not None
            await asyncio.wait_for(task, timeout=0.5)
            assert ctx.preselected == [{"NSE:NIFTY011225000CE", "NSE:NIFTY011225000PE"}]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("with_empty_chain", [False, True])
def test_option_entry_is_strictly_skipped_without_live_greeks(monkeypatch, with_empty_chain):
    fixed_option_day(monkeypatch)

    class NoGreeksCtx(OptionCtx):
        pass

    class EmptyGreeksCtx(OptionCtx):
        async def option_greeks(self, expiry):
            return []

    async def scenario():
        ctx = EmptyGreeksCtx() if with_empty_chain else NoGreeksCtx()
        legs = HalfDeltaOptionLegs(ctx)
        if with_empty_chain:
            legs.warm_option_snapshot()
            await legs._snapshot_task
        await legs.buy(reason="long reference-high cross")
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.calls == []
    assert any("skipped" in message and ("Greeks" in message or "snapshot unavailable" in message)
               for message in ctx.logs)


class ReplayCtx:
    def __init__(self):
        self.symbol = "NSE:NIFTY50-INDEX"
        self.position = 0
        self.quantity = 65
        self.last_price = None
        self.average_entry_price = None
        self.strategy_state = {}
        self.entries: list[tuple[str, float, datetime, str | None]] = []
        self.exits: list[tuple[float, datetime, str | None]] = []
        self.events: list[tuple] = []

    def mark(self, price, at):
        self.last_price = price

    async def buy_at(self, price, at, reason=None, quantity=None):
        self.position = quantity or self.quantity
        self.average_entry_price = price
        event = ("BUY", price, at, reason)
        self.entries.append(event)
        self.events.append(event)

    async def sell_at(self, price, at, reason=None, quantity=None):
        self.position = -(quantity or self.quantity)
        self.average_entry_price = price
        event = ("SELL", price, at, reason)
        self.entries.append(event)
        self.events.append(event)

    async def exit_at(self, price, at, reason=None):
        self.exits.append((price, at, reason))
        self.events.append(("EXIT", price, at, reason))
        self.position = 0
        self.average_entry_price = None

    async def save_strategy_state(self, state):
        self.strategy_state = dict(state)


def at(hhmm: str) -> datetime:
    hour, minute = map(int, hhmm.split(":"))
    return datetime.combine(DAY, time(hour, minute), IST)


def candle(hhmm: str, open_: float, high: float, low: float, close: float) -> Candle:
    return Candle(at(hhmm), open_, high, low, close)


def reference_minutes() -> list[Candle]:
    # The first five minutes are deliberately irrelevant. The fixed second-candle
    # range, 09:20-09:24, is high 110 and low 95.
    return [
        candle("09:15", 100, 101, 99, 100),
        candle("09:16", 100, 101, 99, 100),
        candle("09:17", 100, 101, 99, 100),
        candle("09:18", 100, 101, 99, 100),
        candle("09:19", 100, 101, 99, 100),
        candle("09:20", 100, 105, 99, 104),
        candle("09:21", 104, 108, 103, 107),
        candle("09:22", 107, 110, 105, 109),
        candle("09:23", 109, 109, 95, 97),
        candle("09:24", 97, 103, 96, 100),
    ]


def make_replay():
    ctx = ReplayCtx()
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )
    asyncio.run(strategy.on_start())
    return strategy, ctx


def replay(strategy, *candles):
    async def scenario():
        for row in candles:
            await strategy.on_backtest_candle(row)

    asyncio.run(scenario())


def test_tp200_wins_only_when_the_current_stop_is_unreachable():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        # Exact +5 activation moves the stop to breakeven; this close remains above it.
        candle("09:25", 100, 115, 99, 114.5),
        candle("09:26", 115, 311, 114.5, 310),
    )

    assert [(side, price, opened.strftime("%H:%M")) for side, price, opened, _ in ctx.entries] == [
        ("BUY", 110, "09:25"),
    ]
    assert ctx.exits[0][0] == 310
    assert ctx.exits[0][2].lower() in ("target", "tp")


def test_0925_starts_both_sides_armed_even_when_0924_closes_on_boundary():
    strategy, ctx = make_replay()
    rows = reference_minutes()
    rows[-1] = candle("09:24", 97, 103, 95, 95)

    replay(strategy, *rows, candle("09:25", 100, 112, 99, 111.5))

    assert [(side, price) for side, price, *_ in ctx.entries] == [("BUY", 110)]


@pytest.mark.parametrize(
    "invalid_case",
    ["missing_0921", "missing_0924", "duplicate_0922", "out_of_order"],
)
def test_invalid_reference_skips_only_that_day_and_recovers_next_day(
    invalid_case, caplog,
):
    strategy, ctx = make_replay()
    invalid = reference_minutes()
    if invalid_case == "missing_0921":
        invalid = [row for row in invalid if row.start != at("09:21")]
    elif invalid_case == "missing_0924":
        invalid = [row for row in invalid if row.start != at("09:24")]
    elif invalid_case == "duplicate_0922":
        duplicate_index = next(
            index for index, row in enumerate(invalid) if row.start == at("09:22")
        )
        invalid.insert(duplicate_index + 1, candle("09:22", 107, 150, 90, 109))
    else:
        invalid = [*invalid[:5], invalid[5], invalid[7], invalid[6], invalid[8], invalid[9]]

    next_day = DAY + timedelta(days=3)

    def next_day_candle(row, offset=0):
        return Candle(
            row.start + timedelta(days=3),
            row.open + offset,
            row.high + offset,
            row.low + offset,
            row.close + offset,
            row.volume,
        )

    with caplog.at_level("WARNING"):
        replay(
            strategy,
            *invalid,
            candle("09:25", 100, 250, 50, 150),
            *(next_day_candle(row, 100) for row in reference_minutes()),
            next_day_candle(candle("09:25", 100, 115, 99, 114.5), 100),
        )

    assert [(side, price, opened.date()) for side, price, opened, _ in ctx.entries] == [
        ("BUY", 210, next_day),
    ]
    assert (strategy.reference_low, strategy.reference_high) == (195, 210)
    assert DAY.isoformat() in caplog.text
    assert invalid_case.split("_")[0] in caplog.text


def test_backtest_reference_rejects_unique_out_of_order_rows(caplog):
    strategy, ctx = make_replay()
    rows = reference_minutes()

    with caplog.at_level("WARNING"):
        replay(
            strategy,
            *rows[:5],
            rows[9], rows[6], rows[8], rows[5], rows[7],
            candle("09:25", 100, 112, 99, 111.5),
        )

    assert ctx.entries == []
    assert strategy.reference_high is strategy.reference_low is None
    assert "out of order" in caplog.text.lower()


def test_entry_minute_path_can_hit_initial_short_sl17_before_trail_activation():
    strategy, ctx = make_replay()
    # Bullish O-L-H-C: the 94.5 low crosses 95 without reaching the 90 activation level,
    # then the rise hits the untouched initial short stop exactly 17 points away at 112.
    replay(strategy, *reference_minutes(), candle("09:25", 100, 113, 94.5, 101))

    assert [(side, price) for side, price, *_ in ctx.entries] == [("SELL", 95)]
    assert ctx.exits[0][0] == 112
    assert ctx.exits[0][2].lower() == "initial sl"


def test_older_position_with_stop_and_target_in_one_minute_takes_stop_first():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 114.95, 99, 114.9),
        # Bearish O-H-L-C would reach TP first by path, but both older resting levels
        # are available, so the PDF's conservative stop-before-target rule wins.
        candle("09:26", 111, 311, 90, 100),
    )

    assert ctx.entries[0][:2] == ("BUY", 110)
    assert ctx.exits[0][0] == 93
    assert "sl" in ctx.exits[0][2].lower()


def test_older_whole_bar_current_stop_wins_before_a_later_favorable_ratchet():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 114.95, 99, 114.9),
        # The resting SL93 is reachable in this bearish O-H-L-C bar. Although H=122
        # appears first in the assumed path and could create SL117, whole-bar priority
        # exits at the already-resting stop.
        candle("09:26", 111, 122, 90, 100),
    )

    assert ctx.entries[0][:2] == ("BUY", 110)
    assert ctx.exits[0][0] == 93
    assert ctx.exits[0][2].lower() == "initial sl"


@pytest.mark.parametrize(
    ("entry_candle", "side", "entry", "exit_price"),
    [
        # Bullish path O-L-H-C: +12 overshoot ratchets the long stop to E+7.
        (candle("09:25", 100, 122, 99, 114), "BUY", 110, 117),
        # Bearish path O-H-L-C: -12 overshoot ratchets the short stop to E-7.
        (candle("09:25", 100, 101, 83, 90), "SELL", 95, 88),
    ],
)
def test_entry_candle_can_activate_ratchet_and_hit_trailing_stop(
    entry_candle, side, entry, exit_price,
):
    strategy, ctx = make_replay()

    replay(strategy, *reference_minutes(), entry_candle)

    assert [(actual_side, price) for actual_side, price, *_ in ctx.entries] == [(side, entry)]
    assert ctx.exits[0][:2] == (exit_price, at("09:25"))
    assert ctx.exits[0][2].lower() == "trailing sl"


@pytest.mark.parametrize(
    ("entry_candle", "side", "entry"),
    [
        # Long reaches exactly E+5, moves the stop to E, then returns to breakeven.
        (candle("09:25", 100, 115, 99, 110), "BUY", 110),
        # Short reaches exactly E-5, moves the stop to E, then returns to breakeven.
        (candle("09:25", 100, 101, 90, 95), "SELL", 95),
    ],
)
def test_exact_five_point_activation_moves_stop_to_breakeven(
    entry_candle, side, entry,
):
    strategy, ctx = make_replay()

    replay(strategy, *reference_minutes(), entry_candle)

    assert [(actual_side, price) for actual_side, price, *_ in ctx.entries] == [(side, entry)]
    assert ctx.exits[0][0] == entry
    assert ctx.exits[0][2].lower() == "trailing sl"


def test_older_favorable_gap_ratchets_before_the_remaining_path():
    strategy, ctx = make_replay()

    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 114.95, 99, 114.9),
        # The favorable open ratchets to 125. Whole-bar priority uses that current stop,
        # even though the later high could have tightened it further to 128.
        candle("09:26", 130, 133, 118, 119),
    )

    assert ctx.entries[0][:2] == ("BUY", 110)
    assert ctx.exits[0][0] == 125
    assert ctx.exits[0][2].lower() == "trailing sl"


@pytest.mark.parametrize(
    ("entry_candle", "older_candle", "side", "entry", "tightened_stop"),
    [
        # Existing SL93 and TP310 are both unreachable, so H=122 may create SL117 before L.
        (
            candle("09:25", 100, 114.95, 99, 114.9),
            candle("09:26", 114.9, 122, 100, 105),
            "BUY", 110, 117,
        ),
        # Existing SL112 and TP-105 are unreachable, so L=83 may create SL88 before H.
        (
            candle("09:25", 100, 101, 90.05, 90.1),
            candle("09:26", 90.1, 100, 83, 95),
            "SELL", 95, 88,
        ),
    ],
)
def test_older_path_tightens_at_favorable_extreme_before_later_stop(
    entry_candle, older_candle, side, entry, tightened_stop,
):
    strategy, ctx = make_replay()

    replay(strategy, *reference_minutes(), entry_candle, older_candle)

    assert ctx.entries[0][:2] == (side, entry)
    assert ctx.exits[0][0] == tightened_stop
    assert ctx.exits[0][2].lower() == "trailing sl"


def test_older_adverse_gap_exits_at_the_open_beyond_initial_stop():
    strategy, ctx = make_replay()

    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 114.95, 99, 114.9),
        candle("09:26", 85, 90, 80, 84),
    )

    assert ctx.entries[0][:2] == ("BUY", 110)
    assert ctx.exits[0][0] == 85
    assert ctx.exits[0][2].lower() == "initial sl"


def test_reentry_requires_completed_return_and_never_occurs_on_exit_minute():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 112, 99, 111.5),  # +2 only; trail remains inactive
        candle("09:26", 111, 114, 90, 113),  # resting SL93; outside close disarms both
        candle("09:27", 111, 114, 110.5, 113),  # still outside, so not re-armed
        # Both wicks are outside, but the strict inside close arms both for 09:29.
        candle("09:28", 108, 114, 94, 105),
        candle("09:29", 105, 112, 103, 111.5),  # fresh cross
    )

    assert [(side, price) for side, price, *_ in ctx.entries] == [
        ("BUY", 110),
        ("BUY", 110),
    ]
    assert [opened.strftime("%H:%M") for _, _, opened, _ in ctx.entries] == ["09:25", "09:29"]


def test_exit_minute_inside_close_allows_reentry_next_minute_but_not_same_minute():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 110.5, 99, 106),  # no activation; inside close arms 09:26
        # Starts armed, stops the old trade, then crosses the high; same-minute re-entry is barred.
        candle("09:26", 106, 112, 89, 107),
        candle("09:27", 112, 114, 108, 113),  # next-minute armed gap entry
    )

    assert [(side, price) for side, price, *_ in ctx.entries] == [
        ("BUY", 110),
        ("BUY", 112),
    ]
    assert [opened.strftime("%H:%M") for _, _, opened, _ in ctx.entries] == ["09:25", "09:27"]


def test_1529_flattens_at_close_and_cannot_open_a_new_position():
    strategy, ctx = make_replay()
    replay(
        strategy,
        *reference_minutes(),
        candle("09:25", 100, 110.5, 99, 110.4),
        candle("15:29", 110.4, 110.8, 108, 109),
    )
    assert ctx.exits[-1][0] == 109
    assert "15:29" in ctx.exits[-1][2] or "eod" in ctx.exits[-1][2].lower()

    flat_strategy, flat_ctx = make_replay()
    replay(
        flat_strategy,
        *reference_minutes(),
        candle("15:29", 100, 115, 99, 111),
    )
    assert flat_ctx.entries == []


def test_rules_and_deployment_describe_exact_option_execution():
    params = NiftySecondCandleBreakoutOptions.Params()
    assert params.stop_points == 17
    assert params.target_points == 200
    assert params.trail_activation_points == 5
    assert params.trail_distance_points == 5

    rules = NiftySecondCandleBreakoutOptions.rules(params)
    text = " ".join(
        [NiftySecondCandleBreakoutOptions.description, *NiftySecondCandleBreakoutOptions.tags]
        + [rule["title"] for rule in rules]
        + [condition for rule in rules for condition in rule["conditions"]]
    ).lower()
    assert "09:20" in text and "09:24" in text and "09:25" in text and "15:29" in text
    assert ("0.50" in text or "0.5" in text) and "call" in text and "put" in text
    assert "200" in text and "17" in text and "5-point" in text and "trail" in text
    assert "missing" in text and "duplicate" in text and "out-of-order" in text
    assert "reference low < close < reference high" in text
    assert "equality" in text and "wicks" in text and "while a trade is open" in text

    deployment = next(
        item for item in DEPLOYMENTS if item.key == "nifty-second-candle-breakout-options"
    )
    assert deployment.strategy is NiftySecondCandleBreakoutOptions
    assert deployment.params.stop_points == 17
    assert deployment.params.target_points == 200
    assert deployment.params.trail_activation_points == 5
    assert deployment.params.trail_distance_points == 5
    assert deployment.symbol == "NSE:NIFTY50-INDEX"
    assert deployment.timeframe == "1m"
    assert deployment.quantity == deployment.backtest_fixed_quantity == 65
    assert deployment.max_order_qty == deployment.max_position == 1_800
    assert deployment.strategy.capital_sizing is False
    assert deployment.strategy.low_latency_order_submission is True


class LiveStrategyCtx:
    """Small synchronous-fill context for deterministic live-helper regressions."""

    def __init__(self):
        self.symbol = "NSE:NIFTY50-INDEX"
        self.position = 0
        self.quantity = 65
        self.last_price = 100.0
        self.held_symbol = None
        self.order_pending = False
        self.entry_orders_available = True
        self.strategy_state = {}
        self.recoverable_strategy_state = None
        self.entry_fill_at = None
        self.history_candles: list[Candle] = []
        self.buy_calls: list[tuple[str | None, object]] = []
        self.sell_calls: list[tuple[str | None, object]] = []
        self.exit_calls: list[tuple[str | None, object]] = []
        self.saved: list[dict] = []
        self.logs: list[str] = []

    async def history(self, resolution="1", days=1):
        assert resolution == "1"
        return self.history_candles

    async def buy(self, quantity=None, reason=None, product=None):
        self.buy_calls.append((reason, product))
        self.position += quantity or self.quantity

    async def sell(self, quantity=None, reason=None, product=None):
        self.sell_calls.append((reason, product))
        self.position -= quantity or self.quantity

    async def exit(self, reason=None, product=None):
        self.exit_calls.append((reason, product))
        self.position = 0

    async def save_strategy_state(self, state):
        self.strategy_state = dict(state)
        self.saved.append(dict(state))

    def log(self, message):
        self.logs.append(message)


def test_live_cold_cross_is_not_replayed_when_snapshot_warms(monkeypatch):
    fixed_option_day(monkeypatch)

    class DelayedOptionCtx(GreeksOptionCtx):
        symbol = "NSE:NIFTY50-INDEX"

        def __init__(self):
            super().__init__()
            self.history_candles = reference_minutes()
            self.warm_started = asyncio.Event()
            self.release_warmup = asyncio.Event()
            self.contract_calls = 0
            self.chain_calls = 0

        async def history(self, resolution="1", days=1):
            return self.history_candles

        async def option_contracts(self):
            self.contract_calls += 1
            return await super().option_contracts()

        async def option_greeks(self, expiry):
            self.chain_calls += 1
            return await super().option_greeks(expiry)

        async def warm_option_greeks(self, expiry, daily_limit, request_started=None):
            self.warm_started.set()
            await self.release_warmup.wait()
            return await self.option_greeks(expiry)

    async def scenario():
        ctx = DelayedOptionCtx()
        strategy = NiftySecondCandleBreakoutOptions(NiftySecondCandleBreakoutOptions.Params(), ctx, 60)
        await strategy.on_start()
        try:
            await strategy.on_tick(Tick(ctx.symbol, 100.0, at("09:25")))
            await asyncio.wait_for(ctx.warm_started.wait(), timeout=0.5)
            warm_task = strategy.ctx._snapshot_task
            assert warm_task is not None

            await asyncio.wait_for(strategy.on_tick(Tick(ctx.symbol, 112.0, at("09:25").replace(second=1))),
                                   timeout=0.5)
            assert ctx.calls == []
            assert ctx.contract_calls == 1 and ctx.chain_calls == 0
            assert not warm_task.done()
            assert any("live option snapshot unavailable" in message for message in ctx.logs)

            ctx.release_warmup.set()
            await asyncio.wait_for(warm_task, timeout=0.5)
            await strategy.on_tick(Tick(ctx.symbol, 113.0, at("09:25").replace(second=2)))
            assert ctx.calls == []

            ctx.history_candles = [*ctx.history_candles, candle("09:25", 100, 113, 98, 100)]
            await strategy.on_tick(Tick(ctx.symbol, 100.0, at("09:26")))
            await strategy.on_tick(Tick(ctx.symbol, 94.0, at("09:26").replace(second=1)))
            assert [row[:3] for row in ctx.calls] == [("BUY", 130, "NSE:NIFTY011225000PE")]
            assert ctx.contract_calls == ctx.chain_calls == 1
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_live_entry_submits_before_checkpoint_persistence():
    class OrderedCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.events = []

        def start_execution_trace(self, phase="entry"):
            self.events.append(f"trigger:{phase}")

        async def buy(self, quantity=None, reason=None, product=None):
            self.events.append("submit")
            await super().buy(quantity, reason, product)

        async def save_strategy_state(self, state):
            self.events.append("checkpoint")
            await super().save_strategy_state(state)

    async def scenario():
        ctx = OrderedCtx()
        strategy = NiftySecondCandleBreakoutOptions(
            NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        strategy.day = DAY
        strategy.reference_high = 110.0
        strategy.reference_low = 90.0
        strategy.long_armed = True
        strategy.short_armed = False
        strategy._observed_minute = at("09:25")
        strategy._minute_prices = [109.0, 110.0]
        await strategy._maybe_enter(at("09:25").replace(second=1))
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.events[:3] == ["trigger:entry", "submit", "checkpoint"]


def make_live(ctx=None):
    ctx = ctx or LiveStrategyCtx()
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )
    asyncio.run(strategy.on_start())
    return strategy, ctx


def prime_live_trade(strategy, ctx, *, direction=1, entry=110.0, minute="10:00"):
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    strategy._install_trade(direction, entry, at(minute))
    ctx.position = 65 if direction > 0 else -65


@pytest.mark.parametrize("invalid_case", ["missing", "duplicate", "out_of_order"])
def test_live_invalid_reference_disables_the_session_without_retry(invalid_case):
    rows = reference_minutes()[5:]
    if invalid_case == "missing":
        rows = [row for row in rows if row.start != at("09:21")]
    elif invalid_case == "duplicate":
        rows = [*rows[:3], candle("09:22", 107, 150, 90, 109), *rows[3:]]
    else:
        rows = [rows[0], rows[2], rows[1], rows[3], rows[4]]

    class InvalidReferenceCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.rows = rows
            self.history_calls = 0

        async def history(self, resolution="1", days=1):
            self.history_calls += 1
            return self.rows

    strategy, ctx = make_live(InvalidReferenceCtx())
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("09:25"))))

    assert strategy._reference_invalid is True
    assert strategy.reference_high is strategy.reference_low is None
    assert ctx.buy_calls == ctx.sell_calls == []
    assert ctx.history_calls == 1
    assert "session disabled" in " ".join(ctx.logs).lower()
    marker = "out of order" if invalid_case == "out_of_order" else invalid_case
    assert marker in " ".join(ctx.logs).lower()
    assert ctx.strategy_state["version"] == 8
    assert ctx.strategy_state["reference_invalid"] is True

    # A malformed reference is a session-level invalidation, not a transient history retry.
    ctx.rows = reference_minutes()[5:]
    asyncio.run(strategy.on_clock(at("09:26")))
    assert ctx.history_calls == 1
    assert strategy.reference_high is strategy.reference_low is None


@pytest.mark.parametrize(
    ("direction", "entry", "favorable_price", "expected_active", "expected_stop"),
    [
        (1, 110.0, 114.95, False, 93.0),
        (-1, 95.0, 90.05, False, 112.0),
        (1, 110.0, 115.0, True, 110.0),
        (-1, 95.0, 90.0, True, 95.0),
        (1, 110.0, 122.0, True, 117.0),
        (-1, 95.0, 83.0, True, 88.0),
    ],
)
def test_trail_threshold_exact_activation_and_overshoot_formula(
    direction, entry, favorable_price, expected_active, expected_stop,
):
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, direction=direction, entry=entry)

    strategy._ratchet_stop(favorable_price)

    assert strategy.best_price == favorable_price
    assert strategy.trail_active is expected_active
    assert strategy.stop == expected_stop
    assert ctx.buy_calls == ctx.sell_calls == ctx.exit_calls == []


def live_entry(ctx):
    if ctx.buy_calls:
        side, reason = "BUY", ctx.buy_calls[0][0]
    elif ctx.sell_calls:
        side, reason = "SELL", ctx.sell_calls[0][0]
    else:
        return None
    return side, float(reason.split(" entry ", 1)[1].split(";", 1)[0])


def feed_live_path(strategy, ctx, row):
    path = strategy._path(row)

    async def scenario():
        for offset, price in zip((0, 20, 40, 59), path, strict=True):
            await strategy.on_tick(Tick(ctx.symbol, price, row.start + timedelta(seconds=offset)))

    asyncio.run(scenario())


@pytest.mark.parametrize(("row", "expected"), [
    (candle("09:25", 100, 115, 99, 111), ("BUY", 110)),
    (candle("09:25", 100, 106, 94, 99), ("SELL", 95)),
    (candle("09:25", 112, 115, 111, 114), ("BUY", 112)),
    (candle("09:25", 93, 94, 90, 91), ("SELL", 93)),
    (candle("09:25", 100, 111, 94, 100), ("SELL", 95)),
    (candle("09:25", 100, 111, 94, 99), ("BUY", 110)),
])
def test_live_trigger_matches_tester_for_the_same_assumed_minute_path(row, expected):
    replay_strategy, replay_ctx = make_replay()
    replay(replay_strategy, *reference_minutes(), row)

    live_strategy, live_ctx = make_live()
    live_strategy.day = DAY
    live_strategy.reference_high = 110.0
    live_strategy.reference_low = 95.0
    live_strategy._last_completed_minute = at("09:24")
    live_strategy._observed_minute = at("09:24")
    live_strategy._last_tick_at = at("09:24") + timedelta(seconds=59)
    feed_live_path(live_strategy, live_ctx, row)

    assert (replay_ctx.entries[0][0], replay_ctx.entries[0][1]) == expected
    assert live_entry(live_ctx) == expected


def test_exact_minute_open_is_not_suppressed_on_cold_start():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:24")

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("09:25"))))

    assert live_entry(ctx) == ("BUY", 112.0)
    assert strategy._skip_entry_minute is None


def test_live_breakout_scan_only_evaluates_new_prices_and_resets_each_minute():
    strategy, _ = make_live()
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0

    strategy._observe(at("10:00"), 100.0)
    assert strategy._next_live_breakout() is None
    assert strategy._minute_scan_index == 1

    strategy._observe(at("10:00").replace(second=10), 104.0)
    assert strategy._next_live_breakout() is None
    assert strategy._minute_scan_index == 2

    strategy._observe(at("10:00").replace(second=20), 112.0)
    breakout = strategy._next_live_breakout()
    assert breakout is not None
    assert (breakout.direction, breakout.entry, breakout.fill_mode) == (1, 110.0, "boundary")
    assert breakout.remaining_path == (110.0, 112.0)
    assert strategy._minute_scan_index == 3

    strategy._observe(at("10:01"), 93.0)
    assert strategy._minute_scan_index == 0
    gap = strategy._next_live_breakout()
    assert gap is not None
    assert (gap.direction, gap.entry, gap.fill_mode) == (-1, 93.0, "gap")


def test_delayed_first_tick_after_feed_gap_is_not_mislabelled_as_minute_open():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("10:00")
    strategy._observed_minute = at("10:00")
    strategy._last_tick_at = at("10:00").replace(second=5)

    delayed = at("10:01").replace(second=40)
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 115.0, delayed)))

    assert live_entry(ctx) is None
    assert strategy._skip_entry_minute == at("10:01")


def test_open_gap_is_buffered_while_a_transient_history_request_recovers():
    class DelayedReferenceCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.history_calls = 0

        async def history(self, resolution="1", days=1):
            self.history_calls += 1
            rows = reference_minutes()[5:]
            if self.history_calls == 1:
                raise OrderError("temporary reference-history outage")
            return rows

    strategy, ctx = make_live(DelayedReferenceCtx())

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("09:25"))))
    asyncio.run(strategy.on_clock(at("09:25").replace(second=6)))

    assert ctx.history_calls == 2
    assert live_entry(ctx) == ("BUY", 112.0)


def test_buffered_entry_path_applies_live_stop_before_minute_closes():
    class DelayedReferenceCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.history_calls = 0

        async def history(self, resolution="1", days=1):
            self.history_calls += 1
            rows = reference_minutes()[5:]
            if self.history_calls == 1:
                raise OrderError("temporary reference-history outage")
            if self.history_calls == 2:
                return rows
            return [*rows, candle("09:25", 100, 114.95, 90, 90)]

    strategy, ctx = make_live(DelayedReferenceCtx())

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 100.0, at("09:25"))))
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 114.95, at("09:25").replace(second=2))))
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 90.0, at("09:25").replace(second=4))))
    asyncio.run(strategy.on_clock(at("09:25").replace(second=6)))

    assert live_entry(ctx) == ("BUY", 110.0)
    assert len(ctx.exit_calls) == 1
    assert "SL 93.00" in ctx.exit_calls[0][0]
    assert ctx.position == 0
    assert strategy._last_exit_minute == at("09:25")


def test_live_rearms_from_completed_minute_while_position_is_open():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy.long_armed = strategy.short_armed = False
    strategy._last_completed_minute = at("09:59")
    strategy._observed_minute = at("10:00")
    strategy._last_tick_at = at("10:00").replace(second=59)
    # Wick above the reference high is ignored; the position remains open and its close arms both.
    ctx.history_candles = [candle("10:00", 108, 110.5, 94, 108)]

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 108.0, at("10:01"))))

    assert ctx.position == 65
    assert strategy.long_armed and strategy.short_armed
    assert strategy._last_completed_minute == at("10:00")


def test_live_exit_minute_inside_close_allows_next_minute_gap_entry():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 111, 114, 90, 106)]

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("10:01"))))

    assert len(ctx.exit_calls) == 1
    assert strategy._last_exit_minute == at("10:00")
    assert live_entry(ctx) == ("BUY", 112.0)
    assert strategy._entry_minute == at("10:01")


@pytest.mark.parametrize(
    ("close", "expected_armed"),
    [
        (105.0, True),
        (110.0, False),
        (95.0, False),
        (111.0, False),
        (94.0, False),
    ],
)
def test_live_completed_close_strictly_sets_both_sides_and_ignores_wicks(
    close, expected_armed,
):
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy.long_armed = not expected_armed
    strategy.short_armed = expected_armed
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 100, 115, 90, close)]

    assert asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))

    assert strategy.long_armed is expected_armed
    assert strategy.short_armed is expected_armed


def test_live_history_catchup_uses_latest_completed_close_for_both_sides():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [
        candle("10:00", 100, 115, 90, 105),  # inside: arm both
        candle("10:01", 105, 116, 94, 110),  # equality: disarm both
    ]

    assert asyncio.run(strategy._sync_completed_minutes(at("10:02").replace(second=5)))

    assert not strategy.long_armed and not strategy.short_armed
    assert strategy._last_completed_minute == at("10:01")


def test_completed_live_trail_ratchets_monotonically_without_broker_calls():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    strategy._last_completed_minute = at("09:59")

    ctx.history_candles = [
        # Existing SL93 is unreachable. High 116 activates the 5-point trail at 111.
        candle("10:00", 114.9, 116, 100, 115.9),
    ]
    assert asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))
    assert strategy.stop == 111
    assert ctx.exit_calls == []
    assert ctx.buy_calls == ctx.sell_calls == []

    ctx.history_candles.append(
        # No new best favorable price: the stop must not loosen below 111.
        candle("10:01", 115.9, 115.9, 111.1, 115.5),
    )
    assert asyncio.run(strategy._sync_completed_minutes(at("10:02").replace(second=5)))
    assert strategy.stop == 111
    assert ctx.exit_calls == []

    ctx.history_candles.append(
        # A +12 best high of 122 tightens the stop to E+7 = 117.
        candle("10:02", 115.5, 122, 111.1, 121.9),
    )
    assert asyncio.run(strategy._sync_completed_minutes(at("10:03").replace(second=5)))
    assert strategy.stop == 117
    assert ctx.exit_calls == []
    assert ctx.buy_calls == ctx.sell_calls == []


def test_checkpoint_restores_best_price_active_trail_and_tightened_stop():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 114.9, 116, 100, 115.9)]

    assert asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))
    checkpoint = dict(ctx.strategy_state)
    assert checkpoint["version"] == 8
    assert checkpoint["reference_invalid"] is False
    assert checkpoint["best_price"] == 116
    assert checkpoint["trail_active"] is True
    assert checkpoint["stop"] == 111

    restarted = LiveStrategyCtx()
    restarted.position = 65
    restarted.strategy_state = checkpoint
    resumed = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), restarted, 60,
    )
    asyncio.run(resumed.on_start())

    assert resumed.best_price == 116
    assert resumed.trail_active is True
    assert resumed.stop == 111
    assert restarted.exit_calls == []


def test_live_short_trail_exits_then_takes_next_armed_cross():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, direction=-1, entry=25735, minute="12:29")
    strategy.reference_low = 25735
    strategy.reference_high = 25789.2
    strategy._entry_filled_minute = at("12:29")
    strategy._last_completed_minute = at("12:29")

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 25722.15, at("12:30").replace(second=10))))
    assert strategy.stop == pytest.approx(25727.15)
    assert not ctx.exit_calls

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 25735.70, at("12:30").replace(second=58))))
    assert len(ctx.exit_calls) == 1
    assert "trailing SL 25727.15 hit on live NIFTY tick" in ctx.exit_calls[0][0]
    assert ctx.position == 0
    assert strategy._last_exit_minute == at("12:30")

    ctx.history_candles = [candle("12:30", 25735.30, 25736.40, 25722.15, 25735.70)]
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 25735.65, at("12:31"))))
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 25733.95, at("12:31").replace(second=1))))
    assert len(ctx.exit_calls) == 1
    assert live_entry(ctx) == ("SELL", 25735.0)


def test_live_risk_minute_is_not_replayed_in_a_different_ohlc_order():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._last_completed_minute = at("09:59")
    for price, second in ((110.0, 0), (100.0, 5), (122.0, 50)):
        asyncio.run(strategy.on_tick(Tick(ctx.symbol, price, at("10:00").replace(second=second))))
    assert strategy.stop == 117
    assert not ctx.exit_calls

    ctx.history_candles = [candle("10:00", 110, 122, 100, 122)]
    asyncio.run(strategy.on_clock(at("10:01")))
    assert not ctx.exit_calls
    assert strategy.stop == 117


def test_reconnect_applies_older_completed_stop_before_current_target_tick():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 111, 122, 90, 100)]

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 310.0, at("10:01").replace(second=30))))

    assert len(ctx.exit_calls) == 1
    assert "SL 93.00" in ctx.exit_calls[0][0]
    assert "10:00" in ctx.exit_calls[0][0]


def test_live_history_does_not_apply_pre_entry_low_to_entry_minute_stop():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx)
    # The low happened before the 110 breakout in this bullish minute. Completed-minute
    # Reconciliation must not treat the pre-entry low as a post-entry breach of SL93.
    # The post-entry high stops at +4.95, so the trail remains inactive and the trade survives.
    ctx.history_candles = [candle("10:00", 100, 114.95, 80, 114.9)]

    current = at("10:01").replace(second=5)
    assert asyncio.run(strategy._sync_completed_minutes(current))

    assert ctx.exit_calls == []
    assert strategy._exit_reason is None
    assert ctx.position == 65


def test_live_history_applies_post_breakout_stop_in_entry_minute():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx)
    strategy._entry_filled_minute = at("10:00")
    strategy._last_completed_minute = at("09:59")
    # Bearish O-H-L-C: +4.95 does not activate; the post-breakout fall hits SL93.
    ctx.history_candles = [candle("10:00", 100, 114.95, 90, 90)]

    current = at("10:01").replace(second=5)
    assert asyncio.run(strategy._sync_completed_minutes(current))

    assert len(ctx.exit_calls) == 1
    assert "SL 93.00" in ctx.exit_calls[0][0]
    assert ctx.position == 0


def test_lost_ack_keeps_risk_state_until_late_fill_then_trailing_exit():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 25_631.15
    strategy.reference_low = 25_580.0
    strategy._last_completed_minute = at("09:44")
    strategy._install_trade(1, 25_631.15, at("09:45"))
    strategy._entry_pending_direction = 1

    # Production incident: REST acknowledgement was lost while the broker had not yet sent
    # OPEN/FILLED. An outcome-unknown submission must keep the logical entry and its SL alive.
    ctx.order_pending = True
    asyncio.run(strategy._reconcile_transitions(at("09:45").replace(second=37)))

    assert strategy._direction == strategy._entry_pending_direction == 1
    assert strategy.entry_price == 25_631.15
    assert strategy.stop == 25_614.15

    # The socket confirms the fill two seconds later. Reconcile it, then replay the exact
    # finalized FYERS candles from 4 December 2026 that should have protected the position.
    ctx.position = 65
    ctx.entry_fill_at = at("09:45").replace(second=39)
    ctx.order_pending = False
    asyncio.run(strategy._reconcile_transitions(at("09:45").replace(second=39)))
    ctx.history_candles = [
        candle("09:45", 25_594.15, 25_633.25, 25_593.0, 25_626.05),
        candle("09:46", 25_625.95, 25_639.35, 25_624.95, 25_637.0),
        candle("09:47", 25_638.25, 25_648.75, 25_636.3, 25_644.35),
        candle("09:48", 25_644.75, 25_645.7, 25_637.15, 25_641.9),
    ]

    assert asyncio.run(strategy._sync_completed_minutes(at("09:49").replace(second=5)))

    assert len(ctx.exit_calls) == 1
    assert ctx.exit_calls[0][0] == (
        "trailing SL 25643.75 detected from completed 09:48 NIFTY minute"
    )
    assert ctx.position == 0


def test_completed_stop_cancels_zero_fill_pending_entry():
    class CancellableCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.cancel_reasons = []
            self.trace_phase = None
            self.discarded_trace_phases = []

        def start_execution_trace(self, phase="entry"):
            self.trace_phase = phase

        def discard_execution_trace(self, phase=None):
            if self.trace_phase is None or (phase is not None and phase != self.trace_phase):
                return False
            self.discarded_trace_phases.append(self.trace_phase)
            self.trace_phase = None
            return True

        async def cancel_pending_entry(self, reason):
            self.cancel_reasons.append(reason)
            self.order_pending = False

    strategy, ctx = make_live(CancellableCtx())
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("10:00")
    strategy._install_trade(1, 110.0, at("10:00"))
    strategy._entry_pending_direction = 1
    ctx.order_pending = True
    ctx.history_candles = [candle("10:01", 111, 114, 90, 100)]

    assert asyncio.run(strategy._sync_completed_minutes(at("10:02").replace(second=5)))

    assert len(ctx.cancel_reasons) == 1
    assert "SL 93.00" in ctx.cancel_reasons[0]
    assert not ctx.order_pending
    assert strategy._last_exit_minute == at("10:01")
    assert ctx.discarded_trace_phases == ["exit"]
    assert ctx.trace_phase is None


def test_stop_intent_latches_during_partial_entry_and_exits_when_pending_clears():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx)
    ctx.position = 30  # the live option entry has partially filled
    ctx.order_pending = True
    strategy._entry_pending_direction = 1
    strategy._entry_filled_minute = at("10:00")
    ctx.history_candles = [candle("10:00", 100, 114.95, 90, 90)]
    now = at("10:01").replace(second=5)

    assert asyncio.run(strategy._sync_completed_minutes(now))

    assert ctx.exit_calls == []
    assert strategy._exit_reason is not None and "sl" in strategy._exit_reason.lower()
    assert ctx.saved[-1]["exit_reason"] == strategy._exit_reason

    ctx.order_pending = False
    asyncio.run(strategy._reconcile_transitions(now.replace(second=31)))

    assert len(ctx.exit_calls) == 1
    assert ctx.exit_calls[0][0] == strategy._exit_reason
    assert ctx.position == 0


def test_normal_exit_persists_complete_intent_after_submission():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 111, 114, 90, 100)]
    now = at("10:01").replace(second=5)

    assert asyncio.run(strategy._sync_completed_minutes(now))

    checkpoint = next(state for state in ctx.saved if state.get("exit_sent_at"))
    assert checkpoint["exit_reason"] == strategy._exit_reason
    assert checkpoint["last_exit_minute"] == at("10:00").isoformat()
    assert checkpoint["exit_sent_at"] == now.isoformat()
    assert len(ctx.exit_calls) == 1


def test_new_live_exit_starts_trace_then_submits_before_checkpoint():
    class OrderedExitCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.events = []

        def start_execution_trace(self, phase="entry"):
            self.events.append(f"trigger:{phase}")

        async def save_strategy_state(self, state):
            self.events.append("checkpoint")
            await super().save_strategy_state(state)

        async def exit(self, reason=None, product=None):
            self.events.append("submit")
            await super().exit(reason, product)

    async def scenario():
        ctx = OrderedExitCtx()
        strategy = NiftySecondCandleBreakoutOptions(
            NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        prime_live_trade(strategy, ctx, minute="09:59")
        strategy._entry_filled_minute = at("09:59")
        strategy._last_completed_minute = at("09:59")
        ctx.history_candles = [candle("10:00", 111, 114, 90, 100)]
        ctx.events.clear()
        await strategy._sync_completed_minutes(at("10:01").replace(second=5))
        return ctx

    ctx = asyncio.run(scenario())

    assert ctx.events[:3] == ["trigger:exit", "submit", "checkpoint"]


def test_live_protective_exit_is_not_blocked_by_checkpoint_database_io():
    async def scenario():
        release_checkpoint = asyncio.Event()
        checkpoint_started = asyncio.Event()

        class BlockedCheckpointCtx(LiveStrategyCtx):
            def __init__(self):
                super().__init__()
                self.events = []
                self.block_checkpoint = False

            async def save_strategy_state(self, state):
                self.events.append("checkpoint")
                checkpoint_started.set()
                if self.block_checkpoint:
                    await release_checkpoint.wait()
                await super().save_strategy_state(state)

            async def exit(self, reason=None, product=None):
                self.events.append("submit")
                await super().exit(reason, product)

        ctx = BlockedCheckpointCtx()
        strategy = NiftySecondCandleBreakoutOptions(
            NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        prime_live_trade(strategy, ctx, minute="09:59")
        strategy._entry_filled_minute = at("09:59")
        ctx.events.clear()
        ctx.block_checkpoint = True

        exiting = asyncio.create_task(
            strategy._request_exit(
                at("10:01").replace(second=5), "protective trailing stop",
            )
        )
        await asyncio.wait_for(checkpoint_started.wait(), 1)
        await asyncio.wait_for(exiting, 1)
        assert ctx.events[:2] == ["submit", "checkpoint"]
        assert len(ctx.exit_calls) == 1
        assert ctx.position == 0

        release_checkpoint.set()
        await asyncio.sleep(0)
        await strategy.on_stop()

    asyncio.run(scenario())


def test_combined_exit_checkpoint_retries_exit_immediately_after_restart():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx, minute="09:59")
    strategy._entry_filled_minute = at("09:59")
    strategy._last_completed_minute = at("09:59")
    ctx.history_candles = [candle("10:00", 111, 114, 90, 100)]
    asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))
    checkpoint = dict(next(state for state in ctx.saved if state.get("exit_sent_at")))

    restarted = LiveStrategyCtx()
    restarted.position = 65
    restarted.strategy_state = checkpoint
    resumed = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), restarted, 60,
    )
    asyncio.run(resumed.on_start())

    assert len(restarted.exit_calls) == 1
    assert restarted.exit_calls[0][0] == checkpoint["exit_reason"]
    assert restarted.position == 0


def test_zero_fill_entry_is_cancelled_when_cloud_stop_fires():
    class CancellableCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.cancel_reasons = []

        async def cancel_pending_entry(self, reason):
            self.cancel_reasons.append(reason)
            self.order_pending = False

    strategy, ctx = make_live(CancellableCtx())
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    strategy._install_trade(1, 110.0, at("10:00"))
    strategy._entry_pending_direction = 1
    ctx.order_pending = True
    ctx.history_candles = [candle("10:00", 100, 114.95, 90, 90)]

    asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))

    assert len(ctx.cancel_reasons) == 1 and "sl" in ctx.cancel_reasons[0].lower()
    assert ctx.exit_calls == []
    assert strategy._entry_pending_direction == 0
    assert strategy.entry_price is strategy.stop is strategy.target is None


def test_partial_entry_is_cancelled_then_flattened_without_cancelling_its_exit():
    class PartialCtx(LiveStrategyCtx):
        async def cancel_pending_entry(self, reason):
            self.order_pending = False

    strategy, ctx = make_live(PartialCtx())
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    strategy._install_trade(1, 110.0, at("10:00"))
    strategy._entry_pending_direction = 1
    ctx.position = 30
    ctx.order_pending = True
    ctx.history_candles = [candle("10:00", 100, 114.95, 90, 90)]

    asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))

    assert strategy._entry_pending_direction == 0
    assert len(ctx.exit_calls) == 1
    assert "sl" in ctx.exit_calls[0][0].lower()
    assert ctx.position == 0


def test_failed_zero_fill_cancellation_is_retried_on_the_next_tick():
    class RetryCancelCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.cancel_calls = 0

        async def cancel_pending_entry(self, reason):
            self.cancel_calls += 1
            if self.cancel_calls > 1:
                self.order_pending = False

    strategy, ctx = make_live(RetryCancelCtx())
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    strategy._install_trade(1, 110.0, at("10:00"))
    strategy._entry_pending_direction = 1
    ctx.order_pending = True
    ctx.history_candles = [candle("10:00", 100, 114.95, 90, 90)]

    asyncio.run(strategy._sync_completed_minutes(at("10:01").replace(second=5)))
    assert ctx.cancel_calls == 1 and ctx.order_pending
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 106.0, at("10:01").replace(second=11))))

    assert ctx.cancel_calls == 2
    assert not ctx.order_pending
    assert strategy._entry_pending_direction == 0


def test_live_clock_cancels_zero_fill_entry_at_152945():
    class CancellableCtx(LiveStrategyCtx):
        async def cancel_pending_entry(self, reason):
            self.order_pending = False

    strategy, ctx = make_live(CancellableCtx())
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("15:28")
    strategy._install_trade(1, 110.0, at("15:28"))
    strategy._entry_pending_direction = 1
    ctx.order_pending = True

    asyncio.run(strategy.on_clock(at("15:29").replace(second=45)))

    assert not ctx.order_pending
    assert strategy._entry_pending_direction == 0
    assert strategy.entry_price is strategy.stop is strategy.target is None


def test_partial_fill_uses_broker_first_fill_minute_for_history_recovery():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")
    strategy._install_trade(1, 110.0, at("10:00"))
    strategy._entry_pending_direction = 1
    ctx.position = 30
    ctx.order_pending = True
    ctx.entry_fill_at = at("10:00").replace(second=10)

    asyncio.run(strategy._reconcile_transitions(at("10:02")))

    assert strategy._entry_filled_minute == at("10:00")
    assert strategy._entry_pending_direction == 1
    ctx.history_candles = [
        candle("10:00", 100, 110.5, 80, 110.4),  # pre-fill low ignored; no activation
        candle("10:01", 111, 114, 90, 100),  # older-position SL93 is valid
    ]
    asyncio.run(strategy._sync_completed_minutes(at("10:02").replace(second=5)))

    assert len(ctx.exit_calls) == 0  # the still-open entry is cancelled before flattening
    assert strategy._exit_reason is not None and "10:01" in strategy._exit_reason


def test_live_clock_submits_end_of_day_exit_at_152945():
    strategy, ctx = make_live()
    prime_live_trade(strategy, ctx)
    strategy._last_completed_minute = at("15:28")

    asyncio.run(strategy.on_clock(at("15:29").replace(second=44)))
    assert ctx.exit_calls == []

    asyncio.run(strategy.on_clock(at("15:29").replace(second=45)))
    assert len(ctx.exit_calls) == 1
    assert "15:29:45" in ctx.exit_calls[0][0]
    assert ctx.position == 0


def test_mid_minute_cold_start_suppresses_entry_until_next_minute():
    strategy, ctx = make_live()
    strategy.day = DAY
    strategy.reference_high = 110.0
    strategy.reference_low = 95.0
    strategy._last_completed_minute = at("09:59")

    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 111.0, at("10:00").replace(second=30))))
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("10:00").replace(second=45))))
    assert ctx.buy_calls == []
    assert strategy._skip_entry_minute == at("10:00")

    # Model a completed in-range 10:00 minute and verify that a new-minute gap is eligible.
    strategy._last_completed_minute = at("10:00")
    strategy.long_armed = True
    asyncio.run(strategy.on_tick(Tick(ctx.symbol, 112.0, at("10:01"))))

    assert len(ctx.buy_calls) == 1
    assert strategy.entry_price == 112.0
    assert strategy._entry_minute == at("10:01")


@pytest.mark.parametrize(
    ("long_armed", "short_armed"),
    [
        (True, False),
        ("false", "false"),
        (None, None),
    ],
)
def test_invalid_v8_armed_checkpoint_is_rejected_without_partial_restore(
    long_armed, short_armed,
):
    params = NiftySecondCandleBreakoutOptions.Params()
    ctx = LiveStrategyCtx()
    ctx.strategy_state = {
        "version": NiftySecondCandleBreakoutOptions.checkpoint_version,
        "strategy": NiftySecondCandleBreakoutOptions.name,
        "bar_seconds": 60,
        "params": params.model_dump(mode="json"),
        "day": DAY.isoformat(),
        "reference_high": 110.0,
        "reference_low": 95.0,
        "long_armed": long_armed,
        "short_armed": short_armed,
        "direction": 0,
        "entry_pending_direction": 0,
    }

    strategy = NiftySecondCandleBreakoutOptions(params, ctx, 60)
    asyncio.run(strategy.on_start())

    assert strategy.day is None
    assert strategy.reference_high is None and strategy.reference_low is None
    assert strategy.long_armed and strategy.short_armed
    assert strategy._last_checkpoint is None


def test_pending_put_checkpoint_restores_selected_symbol_and_short_direction():
    put_symbol = "NSE:NIFTY011225000PE"
    params = NiftySecondCandleBreakoutOptions.Params()

    class PendingOptionCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.cancel_calls = 0

        async def option_contracts(self):
            return option_chain()

        async def cancel_pending_entry(self, reason):
            self.cancel_calls += 1

    ctx = PendingOptionCtx()
    ctx.position = 0  # accepted PE entry has not filled yet
    # The runner recovered the accepted PE from the pending broker order, while the
    # pre-request strategy checkpoint raced and still contains a null held symbol.
    ctx.held_symbol = put_symbol
    ctx.order_pending = True
    ctx.strategy_state = {
        "version": NiftySecondCandleBreakoutOptions.checkpoint_version,
        "strategy": NiftySecondCandleBreakoutOptions.name,
        "bar_seconds": 60,
        "params": params.model_dump(mode="json"),
        "day": DAY.isoformat(),
        "reference_high": 110.0,
        "reference_low": 95.0,
        "long_armed": False,
        "short_armed": False,
        "last_completed_minute": at("09:59").isoformat(),
        "direction": -1,
        "entry_price": 95.0,
        "stop": 112.0,
        "target": -105.0,
        "best_price": 95.0,
        "trail_active": False,
        "entry_pending_direction": -1,
        "entry_minute": at("10:00").isoformat(),
        "last_exit_minute": None,
        "exit_sent_at": None,
        "exit_reason": None,
        "held_symbol": None,
    }

    strategy = NiftySecondCandleBreakoutOptions(params, ctx, 60)
    asyncio.run(strategy.on_start())

    assert isinstance(strategy.ctx, HalfDeltaOptionLegs)
    assert strategy.ctx.held == put_symbol
    assert ctx.cancel_calls == 1
    assert strategy._cancel_only
    ctx.position = 65  # the pending long PE fills after restart
    assert strategy.ctx.position == -65
    assert strategy._direction == strategy._entry_pending_direction == -1
    assert (strategy.entry_price, strategy.stop, strategy.target) == (95.0, 112.0, -105.0)


def test_zero_fill_pending_entry_without_checkpoint_is_cancelled_and_contained():
    class PendingOptionCtx(LiveStrategyCtx):
        async def option_contracts(self):
            return option_chain()

        async def cancel_pending_entry(self, reason):
            self.cancel_reason = reason
            self.order_pending = False

    ctx = PendingOptionCtx()
    ctx.order_pending = True
    ctx.held_symbol = "NSE:NIFTY011225000CE"
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )

    asyncio.run(strategy.on_start())

    assert not ctx.order_pending
    assert "without checkpoint" in ctx.cancel_reason
    assert strategy._entry_pending_direction == 0


def test_cancel_only_checkpoint_survives_restart_until_pending_order_is_terminal():
    class PendingOptionCtx(LiveStrategyCtx):
        def __init__(self, *, cancellation_succeeds):
            super().__init__()
            self.cancellation_succeeds = cancellation_succeeds
            self.cancel_calls = 0

        async def cancel_pending_entry(self, reason):
            self.cancel_calls += 1
            if self.cancellation_succeeds:
                self.order_pending = False

    first = PendingOptionCtx(cancellation_succeeds=False)
    first.order_pending = True
    first.held_symbol = "NSE:NIFTY011225000CE"
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), first, 60,
    )
    asyncio.run(strategy.on_start())

    assert first.cancel_calls == 1
    assert strategy._cancel_only
    checkpoint = dict(first.strategy_state)
    first_attempt = strategy._exit_sent_at
    assert checkpoint["cancel_only"] is True and first_attempt is not None

    restarted = PendingOptionCtx(cancellation_succeeds=True)
    restarted.order_pending = True
    restarted.held_symbol = "NSE:NIFTY011225000CE"
    restarted.strategy_state = checkpoint
    resumed = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), restarted, 60,
    )
    asyncio.run(resumed.on_start())
    asyncio.run(resumed._retry_exit(first_attempt + EXIT_RETRY))

    assert restarted.cancel_calls == 1
    assert not restarted.order_pending
    assert not resumed._cancel_only
    assert resumed._exit_reason is None


def test_unidentified_pending_option_is_kept_alive_and_cancel_is_retried():
    class MissingSymbolCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.cancel_calls = 0

        async def cancel_pending_entry(self, reason):
            self.cancel_calls += 1
            if self.cancel_calls == 2:
                self.order_pending = False

    ctx = MissingSymbolCtx()
    ctx.order_pending = True
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )

    asyncio.run(strategy.on_start())
    first_attempt = strategy._exit_sent_at
    assert first_attempt is not None and strategy._cancel_only
    asyncio.run(strategy._retry_exit(first_attempt + EXIT_RETRY))

    assert ctx.cancel_calls == 2
    assert not ctx.order_pending
    assert not strategy._cancel_only


def test_option_adapter_recovers_filled_contract_from_positions_before_exit():
    ctx = OptionCtx(quantity=65)
    symbol = "NSE:NIFTY011225000PE"
    ctx.position = 65
    ctx.positions = {symbol: 65}
    legs = HalfDeltaOptionLegs(ctx)

    assert legs.position == -65
    asyncio.run(legs.exit("cloud stop"))

    assert ctx.calls[-1][:3] == ("SELL", 65, symbol)


def test_filled_option_without_checkpoint_is_immediately_flattened_on_start():
    class FilledOptionCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.flattened: list[tuple[int, str, str]] = []

        async def option_contracts(self):
            return option_chain()

        async def sell(self, quantity=None, reason=None, symbol=None, product=None):
            self.flattened.append((quantity, symbol, reason))
            self.position -= quantity

    ctx = FilledOptionCtx()
    ctx.position = 65
    ctx.held_symbol = "NSE:NIFTY011225000CE"
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )

    asyncio.run(strategy.on_start())

    assert ctx.position == 0
    assert ctx.flattened[0][:2] == (65, ctx.held_symbol)
    assert "without compatible cloud risk state" in ctx.flattened[0][2]


class RecoverableFilledOptionCtx(LiveStrategyCtx):
    def __init__(self):
        super().__init__()
        self.flattened: list[tuple[int, str, str]] = []

    async def option_contracts(self):
        return option_chain()

    async def sell(self, quantity=None, reason=None, symbol=None, product=None):
        self.flattened.append((quantity, symbol, reason))
        self.position -= quantity


def recoverable_late_fill(history=None, ctx=None):
    ctx = ctx or RecoverableFilledOptionCtx()
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )
    asyncio.run(strategy.on_start())
    strategy.day = DAY
    strategy.reference_high = 25_631.15
    strategy.reference_low = 25_580.0
    strategy._last_completed_minute = at("09:44")
    strategy._install_trade(1, 25_631.15, at("09:45"))
    strategy._entry_pending_direction = 1
    strategy.ctx.held = "NSE:NIFTY011225000CE"
    snapshot = strategy.submission_recovery_state()

    # Reproduce the old failure after the immutable pre-send snapshot has been captured.
    strategy._clear_trade()
    ctx.recoverable_strategy_state = snapshot
    ctx.held_symbol = "NSE:NIFTY011225000CE"
    ctx.position = 65
    ctx.entry_fill_at = at("09:45").replace(second=39)
    ctx.history_candles = list(history or [])
    return strategy, ctx


def test_late_fill_recovers_risk_state_before_flattening():
    strategy, ctx = recoverable_late_fill()

    asyncio.run(strategy._reconcile_transitions(at("09:45").replace(second=39)))

    assert ctx.position == 65
    assert ctx.flattened == []
    assert strategy._direction == 1
    assert strategy.entry_price == 25_631.15
    assert strategy.stop == 25_614.15
    assert strategy.target == 25_831.15
    assert strategy.best_price == 25_631.15
    assert strategy._entry_pending_direction == 0
    assert any("restored entry risk state" in message for message in ctx.logs)
    assert ctx.strategy_state["stop"] == 25_614.15


def test_recovered_late_fill_replays_safe_candles_and_keeps_position():
    strategy, ctx = recoverable_late_fill([
        candle("09:45", 25_594.15, 25_633.25, 25_593.0, 25_626.05),
        candle("09:46", 25_625.95, 25_639.35, 25_624.95, 25_637.0),
    ])

    asyncio.run(strategy._reconcile_transitions(at("09:47").replace(second=5)))

    assert ctx.position == 65
    assert ctx.flattened == []
    assert strategy.best_price == 25_639.35
    assert strategy.stop == 25_634.35
    assert strategy.trail_active is True


def test_recovered_late_fill_replays_incident_and_exits_at_trailing_stop():
    strategy, ctx = recoverable_late_fill([
        candle("09:45", 25_594.15, 25_633.25, 25_593.0, 25_626.05),
        candle("09:46", 25_625.95, 25_639.35, 25_624.95, 25_637.0),
        candle("09:47", 25_638.25, 25_648.75, 25_636.3, 25_644.35),
        candle("09:48", 25_644.75, 25_645.7, 25_637.15, 25_641.9),
    ])

    asyncio.run(strategy._reconcile_transitions(at("09:49").replace(second=5)))

    assert ctx.position == 0
    assert len(ctx.flattened) == 1
    assert ctx.flattened[0][2] == (
        "trailing SL 25643.75 detected from completed 09:48 NIFTY minute"
    )


def test_recovered_terminal_entry_never_cancels_pending_protective_exit():
    class OpenExitCtx(RecoverableFilledOptionCtx):
        def __init__(self):
            super().__init__()
            self.cancel_calls = 0

        async def sell(self, quantity=None, reason=None, symbol=None, product=None):
            self.flattened.append((quantity, symbol, reason))
            self.order_pending = True  # protective exit accepted but not filled yet

        async def cancel_pending_entry(self, reason):
            self.cancel_calls += 1

    ctx = OpenExitCtx()
    strategy, ctx = recoverable_late_fill([
        candle("09:45", 25_594.15, 25_633.25, 25_593.0, 25_626.05),
        candle("09:46", 25_625.95, 25_639.35, 25_624.95, 25_637.0),
        candle("09:47", 25_638.25, 25_648.75, 25_636.3, 25_644.35),
        candle("09:48", 25_644.75, 25_645.7, 25_637.15, 25_641.9),
    ], ctx=ctx)
    now = at("09:49").replace(second=5)

    asyncio.run(strategy._reconcile_transitions(now))
    asyncio.run(strategy._retry_exit(now + EXIT_RETRY))

    assert ctx.position == 65
    assert strategy._entry_pending_direction == 0
    assert len(ctx.flattened) == 1
    assert ctx.order_pending is True
    assert ctx.cancel_calls == 0


def test_recovery_never_overwrites_an_existing_protective_exit_intent():
    strategy, ctx = recoverable_late_fill()
    strategy._exit_reason = "protective exit already submitted"
    ctx.order_pending = True
    ctx.entry_order_pending = False

    asyncio.run(strategy._reconcile_transitions(at("09:45").replace(second=39)))

    assert ctx.position == 65
    assert strategy._direction == 0
    assert strategy.stop is None
    assert strategy._exit_reason == "protective exit already submitted"
    assert ctx.flattened == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", -1),
        ("direction", -1),
        ("held_symbol", "NSE:NIFTY011225000PE"),
    ],
)
def test_incompatible_recovery_snapshot_falls_back_to_flatten(field, value):
    strategy, ctx = recoverable_late_fill()
    ctx.recoverable_strategy_state = dict(ctx.recoverable_strategy_state)
    ctx.recoverable_strategy_state[field] = value

    asyncio.run(strategy._reconcile_transitions(at("09:45").replace(second=39)))

    assert ctx.position == 0
    assert len(ctx.flattened) == 1
    assert "without compatible cloud risk state" in ctx.flattened[0][2]


def test_startup_recovers_durable_entry_snapshot_before_flattening(monkeypatch):
    import app.strategies.builtin.nifty_second_candle_breakout_options as module

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 9, 45, 39, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", FixedDatetime)
    _, source = recoverable_late_fill()
    restarted = RecoverableFilledOptionCtx()
    restarted.recoverable_strategy_state = source.recoverable_strategy_state
    restarted.held_symbol = "NSE:NIFTY011225000CE"
    restarted.position = 65
    restarted.entry_fill_at = at("09:45").replace(second=39)
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), restarted, 60,
    )

    asyncio.run(strategy.on_start())

    assert restarted.position == 65
    assert restarted.flattened == []
    assert strategy._direction == 1
    assert strategy.stop == 25_614.15
    assert strategy._entry_pending_direction == 0


def test_recovered_late_fill_flattens_when_candle_replay_is_incomplete():
    strategy, ctx = recoverable_late_fill()

    asyncio.run(strategy._reconcile_transitions(at("09:46").replace(second=5)))

    assert ctx.position == 0
    assert len(ctx.flattened) == 1
    assert "without compatible cloud risk state" in ctx.flattened[0][2]


def test_recovery_exception_still_falls_back_to_flatten():
    class BrokenHistoryCtx(RecoverableFilledOptionCtx):
        async def history(self, resolution="1", days=1):
            raise RuntimeError("history transport broke unexpectedly")

    strategy, ctx = recoverable_late_fill(ctx=BrokenHistoryCtx())

    asyncio.run(strategy._reconcile_transitions(at("09:46").replace(second=5)))

    assert ctx.position == 0
    assert len(ctx.flattened) == 1
    assert "entry risk-state recovery failed" in " ".join(ctx.logs)


@pytest.mark.parametrize(
    "risk_state",
    [
        "missing",
        "wrong_direction",
        "missing_stop",
        "pending_wrong_direction",
        "pending_missing_stop",
    ],
)
def test_live_fill_with_incompatible_risk_state_is_immediately_flattened(risk_state):
    class FilledOptionCtx(LiveStrategyCtx):
        def __init__(self):
            super().__init__()
            self.flattened: list[tuple[int, str, str]] = []

        async def option_contracts(self):
            return option_chain()

        async def sell(self, quantity=None, reason=None, symbol=None, product=None):
            self.flattened.append((quantity, symbol, reason))
            self.position -= quantity

    ctx = FilledOptionCtx()
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )
    asyncio.run(strategy.on_start())

    if risk_state in {"wrong_direction", "pending_wrong_direction"}:
        strategy._install_trade(-1, 25_631.15, at("10:00"))
        if risk_state == "pending_wrong_direction":
            strategy._entry_pending_direction = -1
    elif risk_state in {"missing_stop", "pending_missing_stop"}:
        strategy._install_trade(1, 25_631.15, at("10:00"))
        strategy.stop = None
        if risk_state == "pending_missing_stop":
            strategy._entry_pending_direction = 1

    # A late socket fill must never remain live without compatible logical SL state.
    ctx.held_symbol = "NSE:NIFTY011225000CE"
    ctx.position = 65
    asyncio.run(strategy._reconcile_transitions(at("10:00")))

    assert ctx.position == 0
    assert ctx.flattened[0][:2] == (65, ctx.held_symbol)
    assert "live option position appeared without compatible cloud risk state" in (
        ctx.flattened[0][2]
    )


def test_filled_option_with_ambiguous_symbol_still_fails_closed_on_start():
    class FilledOptionCtx(LiveStrategyCtx):
        async def option_contracts(self):
            return option_chain()

    ctx = FilledOptionCtx()
    ctx.position = 65
    strategy = NiftySecondCandleBreakoutOptions(
        NiftySecondCandleBreakoutOptions.Params(), ctx, 60,
    )

    with pytest.raises(RuntimeError, match="contract symbol cannot be recovered"):
        asyncio.run(strategy.on_start())
