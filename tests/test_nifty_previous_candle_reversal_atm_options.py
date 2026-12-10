import asyncio
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Product
from app.strategies.backtest import Backtester, History, Simulation
from app.strategies.base import ENTRY_LEDGER_PAUSED, TIMEFRAMES, Tick
from app.strategies.builtin import nifty_previous_candle_reversal_atm_options as reversal
from app.strategies.builtin.nifty_previous_candle_reversal_atm_options import (
    ATMOptionLegs,
    NiftyPreviousCandleReversalATMOptions,
    pick_atm_contract,
)
from app.strategies.deployment import Deployment


IST = ZoneInfo("Asia/Kolkata")
DAY = date(2026, 12, 3)
SYM = "NSE:NIFTY50-INDEX"


def contract(kind: str, strike: float, expiry: date = DAY, lot: int = 65) -> OptionContract:
    return OptionContract(
        f"NFO:NIFTY26D03{int(strike)}{kind}", kind, strike, expiry, lot,
    )


def option_chain() -> list[OptionContract]:
    return [
        contract("CE", 25_000, DAY - timedelta(days=1)),
        *[
            contract(kind, strike)
            for strike in (24_950, 25_000, 25_050, 25_100)
            for kind in ("CE", "PE")
        ],
        contract("CE", 25_000, DAY + timedelta(days=7)),
        contract("PE", 25_000, DAY + timedelta(days=7)),
    ]


def params():
    return NiftyPreviousCandleReversalATMOptions.Params(
        max_quote_age_ms=250,
        max_spread_pct=2,
        max_close_seconds=3,
    )


def candle(at: datetime, open_: float, high: float, low: float, close: float) -> Candle:
    return Candle(at, open_, high, low, close)


def run_backtest(
    candles: list[Candle], timeframe: str = "1m", *,
    execution: tuple[Candle, ...] = (), tick_size: float | None = None,
) -> Simulation:
    deployment = Deployment(
        key="previous-candle-reversal-atm-test",
        strategy=NiftyPreviousCandleReversalATMOptions,
        symbol=SYM,
        timeframe=timeframe,
        params=params(),
        quantity=1,
        max_order_qty=130,
        max_position=65,
        max_orders_per_day=1_000,
        backtest_fixed_quantity=1,
    )
    simulation = Simulation(deployment, SYM, timeframe, daily=[], fixed_quantity=1, tick_size=tick_size)
    asyncio.run(simulation.run(candles, execution))
    return simulation


class LiveOptionContext:
    """Runner-shaped context: spot drives signals while the real position is a long option."""

    def __init__(self, *, defer_closes: bool = False) -> None:
        self.quantity = 65
        self.position = 0
        self.held_symbol = None
        self.last_price = 25_000.0
        self.last_fill_price = None
        self.entry_fill_at = None
        self.order_pending = False
        self.entry_order_pending = False
        self.entry_orders_available = True
        self.strategy_state = {}
        self.recoverable_strategy_state = None
        self.defer_closes = defer_closes
        self.contract_calls = 0
        self.orders: list[dict] = []
        self.preselected: list[set[str]] = []
        self.traces: list[str] = []
        self.logs: list[str] = []
        self.quote_at = datetime(2026, 12, 3, 9, 15, tzinfo=IST)

    @property
    def positions(self):
        return {self.held_symbol: self.position} if self.position and self.held_symbol else {}

    async def option_contracts(self):
        self.contract_calls += 1
        return option_chain()

    async def preselect_option_symbols(self, symbols):
        self.preselected.append(set(symbols))

    async def executable_quote(self, symbol, side):
        return SimpleNamespace(
            price=100.0,
            observed_at=self.quote_at,
            source="stream",
            bid=99.5,
            ask=100.0,
        )

    async def quote(self, symbol):
        return 100.0

    async def buy(
        self, quantity=None, reason=None, symbol=None, product=None,
        option_price_guard=None, *, option_entry_limits=None,
    ):
        assert option_entry_limits.submit_before == self.quote_at.replace(
            hour=15, minute=15, second=0, microsecond=0,
        )
        quantity = quantity or self.quantity
        self.orders.append({
            "side": "BUY", "quantity": quantity, "symbol": symbol, "reason": reason, "product": product,
        })
        self.position += quantity
        self.held_symbol = symbol
        self.last_fill_price = 100.0
        self.entry_fill_at = self.quote_at
        return SimpleNamespace(outcome="placed", message=None)

    async def sell(
        self, quantity=None, reason=None, symbol=None, product=None,
        option_price_guard=None, **_kwargs,
    ):
        quantity = quantity or self.position or self.quantity
        self.orders.append({
            "side": "SELL", "quantity": quantity, "symbol": symbol, "reason": reason, "product": product,
        })
        if self.defer_closes:
            self.order_pending = True
        else:
            self.position = max(0, self.position - quantity)
            if not self.position:
                self.held_symbol = None
        return SimpleNamespace(outcome="placed", message=None)

    async def cancel_pending_entry(self, _reason):
        self.order_pending = False

    async def sync_execution(self):
        return True

    async def cancel_pending_close(self, _reason):
        self.order_pending = False

    async def close_position(self, symbol, quantity, reason, *, product=Product.INTRADAY):
        assert self.positions[symbol] == quantity > 0
        await self.sell(quantity, reason, symbol, product)

    async def save_strategy_state(self, state):
        self.strategy_state = dict(state)

    async def history(self, resolution="1", days=1):
        return []

    def start_execution_trace(self, phase="entry"):
        self.traces.append(phase)

    def discard_execution_trace(self, phase=None):
        return True

    def log(self, message):
        self.logs.append(message)

    def complete_pending_close(self):
        self.position = 0
        self.held_symbol = None
        self.order_pending = False
        self.defer_closes = False


async def send_tick(strategy, ctx: LiveOptionContext, price: float, at: datetime) -> None:
    # StrategyRunner sets these immediately before dispatching the tick.
    ctx.last_price = price
    ctx.quote_at = at
    await strategy.on_tick(Tick(SYM, price, at))


async def seed_0915_candle(strategy, ctx: LiveOptionContext, start: datetime) -> None:
    await send_tick(strategy, ctx, 25_000, start)
    await send_tick(strategy, ctx, 25_010, start + timedelta(seconds=15))
    await send_tick(strategy, ctx, 24_990, start + timedelta(seconds=30))
    await send_tick(strategy, ctx, 25_000, start + timedelta(seconds=59))


def test_atm_picker_uses_same_day_nearest_expiry_and_lower_strike_on_a_tie():
    contracts = option_chain()
    call = pick_atm_contract(contracts, "CE", 25_025, DAY)
    put = pick_atm_contract(contracts, "PE", 25_025, DAY)

    assert call is not None and (call.expiry, call.strike) == (DAY, 25_000)
    assert put is not None and (put.expiry, put.strike) == (DAY, 25_000)
    assert pick_atm_contract(contracts, "CE", 25_000, DAY + timedelta(days=8)) is None


def test_atm_entry_leaves_manual_long_on_the_selected_strike_alone():
    async def scenario():
        ctx = LiveOptionContext()
        ctx.external_long_options = {contract("CE", 25_000).symbol}
        legs = ATMOptionLegs(ctx, max_quote_age_ms=250, max_spread_pct=2)
        await legs.load_contracts(DAY)
        assert await legs.open_direction(1, 25_000, DAY, "initial LONG") is None
        assert "separate manual long position" in ctx.logs[-1]
        assert not ctx.orders
        assert not ctx.positions

    asyncio.run(scenario())


@pytest.mark.parametrize(("kind", "partial_fill"), [
    ("CE", None), ("PE", None), ("CE", 0), ("CE", 65), ("CE", 130), ("PE", 195),
])
def test_selected_option_uses_one_reversal_order(monkeypatch, kind, partial_fill):
    opening = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    selected = contract(kind, 25_050)

    class StartClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (opening - timedelta(minutes=5)).astimezone(tz)

    class PremiumContext(LiveOptionContext):
        symbol = selected.symbol

        async def option_contracts(self):
            pytest.fail("A selected contract does not use the ATM option chain")

        async def listed_nifty_option(self, symbol):
            assert symbol == selected.symbol
            return selected

        async def buy(self, *args, **kwargs):
            checkpoint = strategy.submission_recovery_state()
            assert checkpoint["signal_option"] == selected.symbol
            assert checkpoint["held_symbol"] == selected.symbol
            assert checkpoint["target_direction"] == 1
            assert checkpoint.get("option_reversal_from", 0) == self.position
            assert checkpoint["option_product"] == Product.DELIVERY.value
            assert kwargs["product"] == Product.DELIVERY
            return await super().buy(*args, **kwargs)

        async def sell(self, quantity, reason, *, symbol, product, option_entry_limits):
            checkpoint = strategy.submission_recovery_state()
            assert checkpoint["signal_option"] == checkpoint["held_symbol"] == selected.symbol
            assert checkpoint["target_direction"] == -1
            assert product == Product.DELIVERY
            assert option_entry_limits.max_quote_age_ms == 250
            assert option_entry_limits.submit_before == opening.replace(hour=15)
            assert checkpoint["option_reversal_from"] == self.position == self.quantity
            assert quantity == 2 * self.quantity
            self.orders.append({"side": "SELL", "symbol": symbol, "quantity": quantity, "reason": reason})
            filled = quantity if partial_fill is None else partial_fill
            self.position -= filled
            self.held_symbol = symbol if self.position else None
            self.order_pending = partial_fill not in (None, 0)
            return SimpleNamespace(outcome="rejected" if partial_fill == 0 else "placed", message=None)

        async def close_position(self, symbol, quantity, reason, *, product):
            assert self.positions[symbol] == quantity
            assert product == Product.DELIVERY
            self.orders.append({"side": "SELL" if quantity > 0 else "BUY", "symbol": symbol,
                                "quantity": abs(quantity), "reason": reason})
            self.complete_pending_close()

    monkeypatch.setattr(reversal, "datetime", StartClock)
    ctx = PremiumContext()
    ctx.quantity = 130
    strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)

    async def scenario():
        async def premium(price, seconds):
            at = opening + timedelta(seconds=seconds)
            ctx.quote_at = at
            ctx.last_price = price
            await strategy.on_tick(Tick(selected.symbol, price, at))

        await strategy.on_start()
        await premium(100, 8)
        await premium(102, 25)
        await premium(99, 35)
        await premium(101, 65)
        await strategy.on_tick(Tick(SYM, 1, opening + timedelta(seconds=70)))
        assert [o["side"] for o in ctx.orders] == ["BUY"]
        await premium(98.75, 75)
        assert [(o["side"], o["quantity"]) for o in ctx.orders[:2]] == [("BUY", 130), ("SELL", 260)]
        if partial_fill is not None:
            residual = 130 - partial_fill
            if partial_fill:
                assert ctx.position == residual and len(ctx.orders) == 2
            ctx.order_pending = False
            await strategy.on_clock(opening + timedelta(seconds=76))
            await strategy.on_clock(opening + timedelta(seconds=79))
            assert ctx.position == 0
            assert [(o["side"], o["quantity"]) for o in ctx.orders[2:]] == (
                [("SELL" if residual > 0 else "BUY", abs(residual))] if residual else []
            )
            await strategy.on_stop()
            return
        assert ctx.position == -130
        await premium(102.25, 90)
        assert ctx.position == 130
        await premium(98.75, 100)
        assert ctx.position == -130
        await strategy.on_clock(opening.replace(hour=15))
        assert ctx.position == 0
        assert [(o["side"], o["quantity"]) for o in ctx.orders] == [
            ("BUY", 130), ("SELL", 260), ("BUY", 260), ("SELL", 260), ("BUY", 130),
        ]
        assert {o["symbol"] for o in ctx.orders} == {selected.symbol}
        assert ctx.orders[-1]["reason"] == reversal.SQUARE_OFF_REASON
        await strategy.on_stop()

    asyncio.run(scenario())


def test_strategy_declares_the_latency_and_option_safety_capabilities():
    assert ATMOptionLegs is not None
    assert NiftyPreviousCandleReversalATMOptions.timeframes == tuple(TIMEFRAMES)
    assert NiftyPreviousCandleReversalATMOptions.default_timeframe == "1m"
    assert NiftyPreviousCandleReversalATMOptions.capital_sizing is False
    assert NiftyPreviousCandleReversalATMOptions.reconcile_option_positions is True
    assert NiftyPreviousCandleReversalATMOptions.low_latency_option_pricing is True
    assert NiftyPreviousCandleReversalATMOptions.low_latency_order_submission is True
    assert NiftyPreviousCandleReversalATMOptions.trade_without_periodic_snapshot is True


def test_entry_submission_exposes_an_immutable_complete_recovery_snapshot():
    class SnapshotContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshots = []

        async def buy(self, *args, **kwargs):
            self.snapshots.append(self.strategy.submission_recovery_state())
            return await super().buy(*args, **kwargs)

    async def scenario():
        ctx = SnapshotContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        ctx.strategy = strategy
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        first = ctx.snapshots[0]

        await send_tick(
            strategy, ctx, 24_989.75,
            start + timedelta(minutes=1, seconds=10),
        )
        second = ctx.snapshots[1]
        await strategy.on_stop()
        return first, second

    first, second = asyncio.run(scenario())
    assert first["strategy"] == NiftyPreviousCandleReversalATMOptions.name
    assert first["day"] == DAY.isoformat()
    assert first["logical_direction"] == first["target_direction"] == 1
    assert first["pending_action"] == "entry"
    assert first["pending_direction"] == 1
    assert first["held_symbol"].endswith("CE")
    assert first["previous_bar"] is not None and first["current_bar"] is not None
    assert first["transition_started_at"] is not None
    assert second["logical_direction"] == second["target_direction"] == -1
    assert second["pending_action"] == "entry"
    assert second["pending_direction"] == -1
    assert second["held_symbol"].endswith("PE")
    # A later reversal must never mutate the exact pre-send snapshot for the old CE.
    assert first["target_direction"] == 1
    assert first["held_symbol"].endswith("CE")


def test_submission_recovery_state_refuses_an_incomplete_transition():
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        await strategy.on_start()
        with pytest.raises(RuntimeError, match="recovery state is incomplete"):
            strategy.submission_recovery_state()
        await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("original_product", [Product.INTRADAY, Product.DELIVERY])
def test_restart_flattens_with_the_original_product_without_reopening(original_product):
    class SnapshotContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshot = None

        async def buy(self, *args, **kwargs):
            self.snapshot = self.strategy.submission_recovery_state()
            return await super().buy(*args, **kwargs)

    async def scenario():
        source = SnapshotContext()
        original = NiftyPreviousCandleReversalATMOptions(params(), source, 60)
        source.strategy = original
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await original.on_start()
        await seed_0915_candle(original, source, start)
        await send_tick(original, source, 25_000, start + timedelta(minutes=1))
        snapshot = source.snapshot
        if original_product == Product.INTRADAY:
            snapshot.pop("option_product")  # Pre-upgrade snapshots had no product field.
        await original.on_stop()

        restarted_ctx = LiveOptionContext()
        restarted_ctx.position = 65
        restarted_ctx.held_symbol = snapshot["held_symbol"]
        restarted_ctx.entry_fill_at = start + timedelta(minutes=1)
        restarted_ctx.recoverable_strategy_state = snapshot
        # Deliberately stale/incompatible ordinary state: exact order-bound recovery must win.
        restarted_ctx.strategy_state = {}
        restarted = NiftyPreviousCandleReversalATMOptions(params(), restarted_ctx, 60)
        await restarted.on_start()
        restored_previous = restarted._previous_bar
        restored_day = restarted.day
        await restarted.on_stop()
        return restarted_ctx, restored_previous, restored_day

    ctx, previous, restored_day = asyncio.run(scenario())
    assert restored_day == DAY
    assert previous is not None and previous.start.time() == datetime(2026, 12, 3, 9, 15, tzinfo=IST).time()
    assert [(order["side"], order["symbol"][-2:]) for order in ctx.orders] == [
        ("SELL", "CE"),
    ]
    assert ctx.position == 0
    assert ctx.orders[0]["product"] == original_product
    assert any("recovered option exposure" in message for message in ctx.logs)


def test_contract_metadata_failure_cannot_block_recovered_position_flattening():
    class SnapshotContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshot = None

        async def buy(self, *args, **kwargs):
            self.snapshot = self.strategy.submission_recovery_state()
            return await super().buy(*args, **kwargs)

    class UnavailableContractsContext(LiveOptionContext):
        async def option_contracts(self):
            raise OrderError("contract metadata unavailable")

    async def scenario():
        source = SnapshotContext()
        original = NiftyPreviousCandleReversalATMOptions(params(), source, 60)
        source.strategy = original
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await original.on_start()
        await seed_0915_candle(original, source, start)
        await send_tick(original, source, 25_000, start + timedelta(minutes=1))
        snapshot = source.snapshot
        await original.on_stop()

        restarted_ctx = UnavailableContractsContext()
        restarted_ctx.position = 65
        restarted_ctx.held_symbol = snapshot["held_symbol"]
        restarted_ctx.recoverable_strategy_state = snapshot
        restarted = NiftyPreviousCandleReversalATMOptions(params(), restarted_ctx, 60)
        await restarted.on_start()
        await restarted.on_stop()
        return restarted_ctx

    ctx = asyncio.run(scenario())
    assert [(order["side"], order["symbol"][-2:]) for order in ctx.orders] == [
        ("SELL", "CE"),
    ]
    assert ctx.position == 0


def test_restart_uses_pending_reversal_pe_snapshot_instead_of_stale_ce_state():
    class CaptureContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshots = []

        async def buy(self, *args, **kwargs):
            self.snapshots.append(self.strategy.submission_recovery_state())
            return await super().buy(*args, **kwargs)

    class PendingRestartContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.cancelled_symbols = []

        async def cancel_pending_entry(self, _reason):
            self.cancelled_symbols.append(self.strategy.ctx.held)
            self.order_pending = False
            self.entry_order_pending = False

    async def scenario():
        source = CaptureContext()
        original = NiftyPreviousCandleReversalATMOptions(params(), source, 60)
        source.strategy = original
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await original.on_start()
        await seed_0915_candle(original, source, start)
        await send_tick(original, source, 25_000, start + timedelta(minutes=1))
        await send_tick(
            original, source, 24_989.75,
            start + timedelta(minutes=1, seconds=10),
        )
        stale_ce, exact_pe = source.snapshots
        await original.on_stop()

        restarted_ctx = PendingRestartContext()
        restarted_ctx.held_symbol = exact_pe["held_symbol"]
        restarted_ctx.order_pending = True
        restarted_ctx.entry_order_pending = True
        restarted_ctx.strategy_state = stale_ce
        restarted_ctx.recoverable_strategy_state = exact_pe
        restarted = NiftyPreviousCandleReversalATMOptions(params(), restarted_ctx, 60)
        restarted_ctx.strategy = restarted
        await restarted.on_start()
        restored_direction = restarted.logical_direction
        await restarted.on_stop()
        return restarted_ctx, restored_direction

    ctx, restored_direction = asyncio.run(scenario())
    assert restored_direction == -1
    assert [symbol[-2:] for symbol in ctx.cancelled_symbols] == ["PE"]
    assert ctx.orders == []
    assert ctx.position == 0


def test_pending_exit_keeps_durable_exit_state_instead_of_entry_snapshot():
    class CaptureContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshot = None

        async def buy(self, *args, **kwargs):
            self.snapshot = self.strategy.submission_recovery_state()
            return await super().buy(*args, **kwargs)

    class PendingExitContext(LiveOptionContext):
        async def cancel_pending_entry(self, _reason):
            # The runner scopes this helper to the exact entry order. An open exit is untouched.
            return None

    async def scenario():
        source = CaptureContext()
        original = NiftyPreviousCandleReversalATMOptions(params(), source, 60)
        source.strategy = original
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await original.on_start()
        await seed_0915_candle(original, source, start)
        await send_tick(original, source, 25_000, start + timedelta(minutes=1))
        entry_snapshot = source.snapshot
        await original.on_stop()

        durable_exit = deepcopy(entry_snapshot)
        durable_exit.update({
            "target_direction": 0,
            "pending_action": "exit",
            "pending_direction": 0,
            "finished": True,
        })
        restarted_ctx = PendingExitContext()
        restarted_ctx.position = 65
        restarted_ctx.held_symbol = entry_snapshot["held_symbol"]
        restarted_ctx.order_pending = True
        restarted_ctx.entry_order_pending = False
        restarted_ctx.strategy_state = durable_exit
        restarted_ctx.recoverable_strategy_state = entry_snapshot
        restarted = NiftyPreviousCandleReversalATMOptions(params(), restarted_ctx, 60)
        await restarted.on_start()
        pending_action = restarted._pending_action
        await restarted.on_stop()
        return restarted_ctx, pending_action

    ctx, pending_action = asyncio.run(scenario())
    assert pending_action == "exit"
    assert ctx.orders == []
    assert ctx.position == 65  # the already-open exit remains owned by its resumed chaser


def test_held_symbol_mismatch_rejects_checkpoint_without_partial_mutation():
    class CaptureContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.strategy = None
            self.snapshot = None

        async def buy(self, *args, **kwargs):
            self.snapshot = self.strategy.submission_recovery_state()
            return await super().buy(*args, **kwargs)

    async def scenario():
        source = CaptureContext()
        original = NiftyPreviousCandleReversalATMOptions(params(), source, 60)
        source.strategy = original
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await original.on_start()
        await seed_0915_candle(original, source, start)
        await send_tick(original, source, 25_000, start + timedelta(minutes=1))
        snapshot = source.snapshot
        await original.on_stop()

        target_ctx = LiveOptionContext()
        target_ctx.held_symbol = snapshot["held_symbol"].replace("CE", "PE")
        target = NiftyPreviousCandleReversalATMOptions(params(), target_ctx, 60)
        await target.on_start()
        before = (
            target.day, target.logical_direction, target._target_direction,
            target._previous_bar, target._current_bar, target.ctx.held,
        )
        restored = target._restore_checkpoint(snapshot)
        after = (
            target.day, target.logical_direction, target._target_direction,
            target._previous_bar, target._current_bar, target.ctx.held,
        )
        await target.on_stop()
        return restored, before, after

    restored, before, after = asyncio.run(scenario())
    assert restored is False
    assert after == before


def test_blocked_checkpoint_persistence_does_not_delay_reversal_execution():
    class SlowCheckpointContext(LiveOptionContext):
        def __init__(self):
            super().__init__()
            self.writer_started = asyncio.Event()
            self.release_writer = asyncio.Event()
            self.saved = []

        async def save_strategy_state(self, state):
            self.writer_started.set()
            await self.release_writer.wait()
            self.strategy_state = dict(state)
            self.saved.append(dict(state))

    async def scenario():
        ctx = SlowCheckpointContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await asyncio.wait_for(
            send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1)),
            timeout=1,
        )
        await asyncio.wait_for(ctx.writer_started.wait(), timeout=1)

        # The database writer is still blocked, but the old CE must close and the new PE must
        # open immediately on the next reversal signal.
        await asyncio.wait_for(
            send_tick(
                strategy, ctx, 24_989.75,
                start + timedelta(minutes=1, seconds=10),
            ),
            timeout=1,
        )
        assert [(order["side"], order["symbol"][-2:]) for order in ctx.orders] == [
            ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"),
        ]

        ctx.release_writer.set()
        await asyncio.wait_for(strategy._checkpoint_task, timeout=1)
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.saved
    assert ctx.saved[-1]["target_direction"] == -1
    assert ctx.saved[-1]["held_symbol"].endswith("PE")


def test_live_enters_the_initial_atm_call_at_the_0916_open():
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        await asyncio.sleep(0)
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert [(order["side"], order["symbol"], order["quantity"])
            for order in ctx.orders] == [
        ("BUY", "NFO:NIFTY26D0325000CE", 65),
    ]
    assert ctx.traces and ctx.traces[0] == "entry"


@pytest.mark.parametrize("timeframe,reopened", [("1m", False), ("5m", True)])
def test_late_start_buys_first_tick_and_waits_for_a_complete_reversal_reference(
    monkeypatch, timeframe, reopened,
):
    bar_start = datetime(2026, 12, 3, 10, 15, tzinfo=IST)
    started_at = bar_start + timedelta(seconds=30)
    bar_duration = timedelta(seconds=TIMEFRAMES[timeframe])
    clock_at = started_at

    class StartClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock_at.astimezone(tz)

    class SnapshotContext(LiveOptionContext):
        async def buy(self, *args, **kwargs):
            snapshot = strategy.submission_recovery_state()
            if not self.orders:
                assert snapshot["previous_bar"] is None
                assert snapshot["current_bar"]["start"] == bar_start.isoformat()
                assert snapshot["target_direction"] == 1
            return await super().buy(*args, **kwargs)

    async def scenario():
        nonlocal clock_at
        if reopened:
            clock_at = started_at.replace(hour=9, minute=14)
            first_run = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES[timeframe])
            await first_run.on_start()
            await send_tick(first_run, ctx, 25_000, started_at)
            await first_run.on_stop()
            assert ctx.strategy_state["halted"] and not ctx.orders
            clock_at = started_at
        await strategy.on_start()
        assert not ctx.orders
        await send_tick(strategy, ctx, 25_000, started_at)
        assert [(order["side"], order["symbol"][-2:]) for order in ctx.orders] == [("BUY", "CE")]
        assert ctx.entry_fill_at == started_at

        next_bar = bar_start + bar_duration
        minute = bar_start
        while minute < next_bar:
            await send_tick(strategy, ctx, 24_990, minute + timedelta(seconds=59))
            minute += timedelta(minutes=1)

        # The opening tick crosses the partial startup candle's low. Only the
        # next complete candle can establish a reversal boundary.
        await send_tick(strategy, ctx, 24_980, next_bar)
        assert len(ctx.orders) == 1
        while minute < next_bar + bar_duration:
            await send_tick(strategy, ctx, 24_985, minute + timedelta(seconds=59))
            minute += timedelta(minutes=1)
        await send_tick(strategy, ctx, 24_979.75, minute)
        await strategy.on_stop()

    monkeypatch.setattr(reversal, "datetime", StartClock)
    ctx = SnapshotContext()
    strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES[timeframe])
    asyncio.run(scenario())
    assert [(order["side"], order["symbol"][-2:]) for order in ctx.orders] == [
        ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"),
    ]


@pytest.mark.parametrize("manual_start", [True, False])
def test_flat_same_day_restart_after_a_put_entry(monkeypatch, manual_start):
    open_at = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    started_at = open_at

    class StartClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return started_at.astimezone(tz)

    async def scenario():
        nonlocal started_at
        previous_ctx = LiveOptionContext()
        previous = NiftyPreviousCandleReversalATMOptions(params(), previous_ctx, 60)
        await previous.on_start()
        await seed_0915_candle(previous, previous_ctx, open_at)
        await send_tick(previous, previous_ctx, 25_000, open_at + timedelta(minutes=1))
        await send_tick(previous, previous_ctx, 24_989.75, open_at + timedelta(minutes=1, seconds=10))
        await previous.on_stop()
        assert previous_ctx.strategy_state["logical_direction"] == -1

        started_at = open_at.replace(hour=14, minute=30, second=30)
        ctx = LiveOptionContext()
        ctx.strategy_state = previous_ctx.strategy_state
        ctx.manual_start = manual_start
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        await strategy.on_start()
        await send_tick(strategy, ctx, 24_900, started_at - timedelta(seconds=1))
        assert not ctx.orders
        await send_tick(strategy, ctx, 25_052, started_at + timedelta(seconds=1))
        await strategy.on_stop()
        return ctx

    monkeypatch.setattr(reversal, "datetime", StartClock)
    ctx = asyncio.run(scenario())
    if manual_start:
        assert [(order["side"], order["symbol"]) for order in ctx.orders] == [
            ("BUY", contract("CE", 25_050).symbol),
        ]
    else:
        assert not ctx.orders
        assert ctx.strategy_state["halted"]


@pytest.mark.parametrize(("entry_quantity", "reversal_quantity"), [(65, 65), (130, 130), (130, 65)])
def test_equality_reversal_closes_the_call_before_opening_the_put(entry_quantity, reversal_quantity):
    async def scenario():
        ctx = LiveOptionContext(defer_closes=True)
        ctx.quantity = entry_quantity
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        assert ctx.position == entry_quantity
        ctx.quantity = reversal_quantity

        # Previous low 24,990 minus the fixed 0.25 buffer. Equality must trigger.
        await send_tick(
            strategy, ctx, 24_989.75,
            start + timedelta(minutes=1, seconds=10),
        )
        assert [(o["side"], o["symbol"]) for o in ctx.orders] == [
            ("BUY", "NFO:NIFTY26D0325000CE"),
            ("SELL", "NFO:NIFTY26D0325000CE"),
        ]
        assert ctx.order_pending

        ctx.complete_pending_close()
        await strategy.on_clock(start + timedelta(minutes=1, seconds=11))
        await strategy.on_stop()
        assert ctx.position == reversal_quantity
        return ctx

    ctx = asyncio.run(scenario())
    assert [(o["side"], o["symbol"], o["quantity"]) for o in ctx.orders] == [
        ("BUY", "NFO:NIFTY26D0325000CE", entry_quantity),
        ("SELL", "NFO:NIFTY26D0325000CE", entry_quantity),
        ("BUY", "NFO:NIFTY26D0325000PE", reversal_quantity),
    ]


def test_configured_quantity_must_match_the_selected_contract_lot():
    async def scenario():
        ctx = LiveOptionContext()
        ctx.quantity = 100
        legs = ATMOptionLegs(ctx, max_quote_age_ms=250, max_spread_pct=2)
        await legs.load_contracts(DAY)

        assert await legs.open_direction(1, 25_000, DAY, "initial LONG") is None
        assert not ctx.orders
        assert "configured quantity 100" in ctx.logs[-1]
        assert "65-unit exchange lot" in ctx.logs[-1]

    asyncio.run(scenario())


@pytest.mark.parametrize(("spot", "kind", "strike"), [
    (24_948, "PE", 24_950),
    (25_040, "CE", 25_050),
])
def test_timed_out_close_retries_only_residual_and_resumes_after_sync(spot, kind, strike):
    class RecoveryContext(LiveOptionContext):
        sync_available = True
        cancel_attempts = 0

        async def sync_execution(self):
            return self.sync_available and await super().sync_execution()

        async def cancel_pending_close(self, _reason):
            self.cancel_attempts += 1  # no terminal acknowledgement yet

    async def scenario():
        ctx = RecoveryContext(defer_closes=True)
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        entry_at = start + timedelta(minutes=1)
        await send_tick(strategy, ctx, 25_000, entry_at)

        close_at = entry_at + timedelta(seconds=54)
        await send_tick(strategy, ctx, 24_989.75, close_at)
        await strategy.on_clock(close_at + timedelta(seconds=3))
        assert ctx.order_pending and len(ctx.orders) == 2
        await send_tick(strategy, ctx, 24_990, close_at + timedelta(seconds=5))
        await send_tick(strategy, ctx, 24_990, close_at + timedelta(seconds=6))
        assert ctx.cancel_attempts == 2 and len(ctx.orders) == 2

        # The broker cancelled the original close after filling 45 of the 65 units.
        ctx.order_pending = ctx.defer_closes = False
        ctx.position = 20
        await strategy.on_clock(close_at + timedelta(seconds=7))
        assert ctx.position == 0 and len(ctx.orders) == 3

        ctx.sync_available = False
        await strategy.on_clock(close_at + timedelta(seconds=9))
        assert len(ctx.orders) == 3
        ctx.sync_available = True
        await send_tick(strategy, ctx, spot, close_at + timedelta(seconds=11))
        await strategy.on_stop()
        assert not ctx.strategy_state["halted"]
        assert [(o["side"], o["quantity"], o["symbol"]) for o in ctx.orders] == [
            ("BUY", 65, contract("CE", 25_000).symbol),
            ("SELL", 65, contract("CE", 25_000).symbol),
            ("SELL", 20, contract("CE", 25_000).symbol),
            ("BUY", 65, contract(kind, strike).symbol),
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(("spot", "kind", "strike"), [
    (24_948, "PE", 24_950),
    (25_040, "CE", 25_050),
])
def test_reversal_retries_latest_direction_after_ledger_pause(spot, kind, strike):
    class LedgerPauseContext(LiveOptionContext):
        attempts = 0
        trade_ledger_ready = False

        async def buy(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 2:
                return SimpleNamespace(outcome="blocked", message=ENTRY_LEDGER_PAUSED)
            return await super().buy(*args, **kwargs)

        async def sync_execution(self):
            pytest.fail("a blocked pre-submission entry must not wait for a broker snapshot")

    async def scenario():
        ctx = LedgerPauseContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        try:
            await seed_0915_candle(strategy, ctx, start)
            await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
            await send_tick(strategy, ctx, 24_989.75, start + timedelta(minutes=1, seconds=58))
            next_bar = start + timedelta(minutes=2)
            await send_tick(strategy, ctx, 24_990, next_bar)
            assert ctx.attempts == 2 and ctx.position == 0

            ctx.trade_ledger_ready = True
            await send_tick(strategy, ctx, spot, next_bar + timedelta(seconds=2))
            assert ctx.attempts == 3 and ctx.position == 65
            assert [(order["side"], order["symbol"]) for order in ctx.orders] == [
                ("BUY", contract("CE", 25_000).symbol),
                ("SELL", contract("CE", 25_000).symbol),
                ("BUY", contract(kind, strike).symbol),
            ]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["missing", "rejected", "partial"])
def test_failed_entry_recovers_and_waits_for_next_signal(failure):
    class FailedFirstEntryContext(LiveOptionContext):
        attempts = 0

        async def buy(self, quantity, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                if failure == "missing":
                    return None
                if failure == "rejected":
                    return SimpleNamespace(outcome="rejected", message="broker rejected entry")
                quantity = 25
            return await super().buy(quantity, *args, **kwargs)

    async def scenario():
        ctx = FailedFirstEntryContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        entry_at = start + timedelta(minutes=1)
        await send_tick(strategy, ctx, 25_000, entry_at)
        await strategy.on_clock(entry_at + timedelta(seconds=3))
        assert ctx.attempts == 1 and ctx.position == 0
        if failure == "partial":
            assert [(o["side"], o["quantity"]) for o in ctx.orders] == [("BUY", 25), ("SELL", 25)]
        else:
            assert not ctx.orders

        await send_tick(strategy, ctx, 24_989.75, entry_at + timedelta(seconds=5))
        await strategy.on_stop()
        assert ctx.attempts == 2
        assert ctx.position == 65 and ctx.held_symbol == contract("PE", 25_000).symbol
        assert not ctx.strategy_state["halted"]

    asyncio.run(scenario())


def test_multiple_live_reversals_use_the_same_completed_candle():
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        await send_tick(strategy, ctx, 24_989.75, start + timedelta(minutes=1, seconds=10))
        await strategy.on_clock(start + timedelta(minutes=1, seconds=11))

        await send_tick(strategy, ctx, 25_010.20, start + timedelta(minutes=1, seconds=20))
        assert len(ctx.orders) == 3
        await send_tick(strategy, ctx, 25_010.25, start + timedelta(minutes=1, seconds=30))
        await send_tick(strategy, ctx, 24_989.75, start + timedelta(minutes=1, seconds=40))
        await send_tick(strategy, ctx, 24_989.70, start + timedelta(minutes=1, seconds=41))
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [
        ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"),
        ("SELL", "PE"), ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"),
    ]


def test_opposite_crossing_on_close_fill_tick_supersedes_the_unsubmitted_entry():
    async def scenario():
        ctx = LiveOptionContext(defer_closes=True)
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        entry_at = start + timedelta(minutes=1)
        await send_tick(strategy, ctx, 25_000, entry_at)
        await send_tick(strategy, ctx, 24_989.75, entry_at + timedelta(seconds=10))
        assert ctx.order_pending

        ctx.complete_pending_close()
        await send_tick(strategy, ctx, 25_010.25, entry_at + timedelta(seconds=11))
        await strategy.on_stop()
        assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [
            ("BUY", "CE"), ("SELL", "CE"), ("BUY", "CE"),
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(("timeframe", "entry_hour", "entry_minute"), [
    ("3m", 9, 18),
    ("5m", 9, 20),
    ("10m", 9, 25),
    ("15m", 9, 30),
    ("30m", 9, 45),
    ("60m", 10, 15),
])
def test_live_entry_waits_for_complete_session_anchored_reference(timeframe, entry_hour, entry_minute):
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES[timeframe])
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        entry_at = start.replace(hour=entry_hour, minute=entry_minute)
        await strategy.on_start()
        minute = start
        while minute < entry_at:
            await send_tick(strategy, ctx, 25_000, minute)
            await send_tick(strategy, ctx, 25_000, minute + timedelta(seconds=59))
            minute += timedelta(minutes=1)
        assert not ctx.orders

        await send_tick(strategy, ctx, 25_000, entry_at)
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [("BUY", "CE")]
    assert ctx.entry_fill_at == datetime(2026, 12, 3, entry_hour, entry_minute, tzinfo=IST)


def test_live_five_minute_reversals_use_the_full_prior_bar():
    async def scenario():
        ctx = LiveOptionContext()
        ctx.quantity = 130
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES["5m"])
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        for minute in range(5):
            minute_start = start + timedelta(minutes=minute)
            await send_tick(strategy, ctx, 25_000, minute_start)
            if minute == 2:
                await send_tick(strategy, ctx, 24_980, minute_start + timedelta(seconds=15))
            await send_tick(strategy, ctx, 25_000, minute_start + timedelta(seconds=59))

        entry_at = start + timedelta(minutes=5)
        await send_tick(strategy, ctx, 25_000, entry_at)
        await send_tick(strategy, ctx, 24_990, entry_at + timedelta(seconds=10))
        assert len(ctx.orders) == 1  # below the final 1m low, but above the 5m low
        await send_tick(strategy, ctx, 24_979.75, entry_at + timedelta(seconds=20))
        assert [o["side"] for o in ctx.orders] == ["BUY", "SELL", "BUY"]
        await send_tick(strategy, ctx, 25_000, entry_at + timedelta(seconds=59))

        for minute in range(1, 5):
            minute_start = entry_at + timedelta(minutes=minute)
            await send_tick(strategy, ctx, 25_030, minute_start)
            await send_tick(strategy, ctx, 25_030, minute_start + timedelta(seconds=59))
        # The opposite crossing is still in the same 5m candle.
        assert ctx.held_symbol.endswith("PE")
        assert len(ctx.orders) == 3

        third_bar = entry_at + timedelta(minutes=5)
        await send_tick(strategy, ctx, 25_030, third_bar)
        assert ctx.held_symbol.endswith("PE")
        await send_tick(strategy, ctx, 25_030.25, third_bar + timedelta(seconds=1))
        assert ctx.held_symbol.endswith("CE")
        await send_tick(strategy, ctx, 24_979.50, third_bar + timedelta(seconds=2))
        assert ctx.held_symbol.endswith("CE")
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [
        ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"), ("SELL", "PE"), ("BUY", "CE"),
    ]
    assert {o["quantity"] for o in ctx.orders} == {65}


def test_live_five_minute_reversal_filling_after_boundary_uses_the_new_candle_cap():
    async def scenario():
        ctx = LiveOptionContext(defer_closes=True)
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES["5m"])
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        for minute in range(10):
            await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=minute))
            await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=minute, seconds=59 if minute < 9 else 50))
        await send_tick(strategy, ctx, 24_999.75, start + timedelta(minutes=9, seconds=58))
        assert ctx.order_pending and strategy.logical_direction == -1

        next_bar = start + timedelta(minutes=10)
        await send_tick(strategy, ctx, 25_001, next_bar)
        assert strategy.logical_direction == -1
        ctx.position = 0
        ctx.held_symbol = None
        ctx.order_pending = False
        await strategy.on_clock(next_bar + timedelta(seconds=1))
        assert ctx.held_symbol.endswith("PE")
        await send_tick(strategy, ctx, 25_001, next_bar + timedelta(seconds=2))
        assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [
            ("BUY", "CE"), ("SELL", "CE"), ("BUY", "PE"),
        ]
        await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("missing_minute", [0, 4])
def test_live_skips_entry_when_feed_misses_a_reference_minute(missing_minute):
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES["10m"])
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        for minute in range(10):
            if minute == missing_minute:
                continue
            at = start + timedelta(minutes=minute)
            await send_tick(strategy, ctx, 25_000, at)
            await send_tick(strategy, ctx, 25_000, at + timedelta(seconds=59))
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=10))
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert not ctx.orders
    assert any("controlled recovery" in msg.lower() for msg in ctx.logs)


@pytest.mark.parametrize("cutoff_event", ["tick", "clock"])
@pytest.mark.parametrize("close_already_filled", [False, True])
@pytest.mark.parametrize("timeframe", ["1m", "10m"])
def test_live_squares_off_without_opening_another_leg_at_1515(
    cutoff_event, close_already_filled, timeframe,
):
    async def scenario():
        ctx = LiveOptionContext(defer_closes=close_already_filled)
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, TIMEFRAMES[timeframe])
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        cutoff = start.replace(hour=15, minute=15)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        minute = start + timedelta(minutes=1)
        while minute < cutoff:
            await send_tick(strategy, ctx, 25_000, minute)
            price = 25_000
            if close_already_filled and minute == cutoff - timedelta(minutes=1):
                price = 24_999.75
            await send_tick(strategy, ctx, price, minute + timedelta(seconds=59))
            minute += timedelta(minutes=1)

        if close_already_filled:
            assert ctx.order_pending
            ctx.complete_pending_close()
        else:
            await strategy.on_clock(cutoff - timedelta(milliseconds=1))
            assert ctx.position == 65

        if cutoff_event == "tick":
            # This would trigger a reversal if the bar logic ran first.
            await send_tick(strategy, ctx, 24_980, cutoff)
        else:
            await strategy.on_clock(cutoff)
        await send_tick(strategy, ctx, 25_030, cutoff + timedelta(minutes=1))
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.position == 0
    assert [(o["side"], o["symbol"][-2:]) for o in ctx.orders] == [("BUY", "CE"), ("SELL", "CE")]
    assert all(o["product"] == Product.DELIVERY for o in ctx.orders)
    if not close_already_filled:
        assert "15:15 IST" in ctx.orders[-1]["reason"]


def test_cutoff_cancels_an_open_entry_and_closes_a_fill_that_races_cancellation():
    class PendingEntryContext(LiveOptionContext):
        async def buy(self, *args, **kwargs):
            result = await super().buy(*args, **kwargs)
            self.position = 0
            self.order_pending = True
            return result

        async def cancel_pending_entry(self, reason):
            assert "15:15 IST" in reason
            self.position = 25  # a partial fill wins the cancellation race
            self.order_pending = False

    async def scenario():
        ctx = PendingEntryContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        assert ctx.order_pending

        await strategy.on_clock(start.replace(hour=15, minute=15))
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert [(o["side"], o["quantity"]) for o in ctx.orders] == [("BUY", 65), ("SELL", 25)]
    assert ctx.position == 0


def test_backtest_uses_exact_buffered_touch_gap_fill_and_1515_open():
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    cutoff = start.replace(hour=15, minute=15)
    simulation = run_backtest([
        candle(start, 25_000, 25_010, 24_990, 25_000),
        # Long at 25,000; equality at previous low - 0.25 reverses at 24,989.75.
        # Both boundaries are crossed, but OHLC does not reveal the intrabar tick order.
        candle(start + timedelta(minutes=1), 25_000, 25_020, 24_989.75, 25_005),
        # The short boundary is 25,020.25; this adverse gap fills at the 25,030 open.
        candle(start + timedelta(minutes=2), 25_030, 25_035, 25_000, 25_020),
        *[
            candle(start + timedelta(minutes=minute), 25_020, 25_040, 25_000, 25_015)
            for minute in range(3, 360)
        ],
        # Price crosses the reversal level during this candle, after square-off.
        candle(cutoff, 25_020, 25_025, 24_980, 25_022),
        candle(cutoff + timedelta(minutes=1), 25_022, 25_030, 25_000, 25_005),
    ])

    assert [(trade.direction, trade.entry_price, trade.exit_price)
            for trade in simulation.trades] == [
        ("LONG", 25_000, 24_989.75),
        ("SHORT", 24_989.75, 25_030),
        ("LONG", 25_030, 25_020),
    ]
    assert simulation.trades[-1].exit_reason and "end" in simulation.trades[-1].exit_reason.lower()
    assert simulation.trades[-1].exit_at == cutoff
    assert simulation.position == 0


def test_backtest_long_reversal_gap_and_delayed_cutoff_use_the_available_open():
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    simulation = run_backtest([
        candle(start, 25_000, 25_010, 24_990, 25_000),
        candle(start + timedelta(minutes=1), 25_000, 25_010, 24_995, 25_005),
        # Previous low 24,995 makes 24,994.75 the boundary; open is below it.
        candle(start + timedelta(minutes=2), 24_980, 24_990, 24_970, 24_985),
        candle(start.replace(hour=15, minute=16), 24_985, 24_990, 24_975, 24_980),
    ])

    assert simulation.trades[0].direction == "LONG"
    assert simulation.trades[0].entry_price == 25_000
    assert simulation.trades[0].exit_price == 24_980
    assert simulation.trades[1].direction == "SHORT"
    assert simulation.trades[1].exit_price == 24_985
    assert simulation.trades[1].exit_at == start.replace(hour=15, minute=16)


@pytest.mark.parametrize("timeframe", ["3m", "5m", "10m", "15m", "30m", "60m"])
def test_backtest_aligned_reference_extremes_and_cutoff_fill(timeframe):
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    width = TIMEFRAMES[timeframe] // 60
    cutoff_quote_at = start.replace(hour=15, minute=16)
    source = [
        candle((start + timedelta(minutes=i)).astimezone(timezone.utc),
               25_000, 25_040 if i == width + 2 else 25_010,
               {1: 24_980, width + 1: 24_979.75}.get(i, 24_990), 25_000)
        for i in range(width * 2)
    ]
    source.append(candle(cutoff_quote_at, 25_005, 25_100, 24_900, 25_010))

    simulation = run_backtest(source, timeframe)

    long, short, *later = simulation.trades
    assert (long.direction, long.entry_at, long.entry_price) == (
        "LONG", start + timedelta(minutes=width), 25_000,
    )
    assert long.exit_price == short.entry_price == 24_979.75
    if timeframe == "5m":
        assert not later
        assert (short.direction, short.exit_at, short.exit_price) == ("SHORT", cutoff_quote_at, 25_005)
        return
    final_long, = later
    assert (short.direction, short.exit_at, short.exit_price) == (
        "SHORT", start + timedelta(minutes=width + 2), 25_010.25,
    )
    assert (final_long.direction, final_long.exit_at, final_long.exit_price) == ("LONG", cutoff_quote_at, 25_005)


def test_backtest_does_not_supply_a_partial_reference_candle():
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    simulation = run_backtest([
        candle(start + timedelta(minutes=i), 25_000, 25_010, 24_990, 25_000)
        for i in range(20) if i != 3
    ], "5m")

    assert simulation.trades == []


def test_backtest_caps_december_10_reversals_and_keeps_five_second_fills():
    market_open = datetime(2026, 12, 10, 9, 15, tzinfo=IST)
    reversal_bar = market_open.replace(hour=11, minute=45)
    count = int((reversal_bar - market_open).total_seconds() // 60)
    source = [
        candle(market_open + timedelta(minutes=i), 441, 448.05, 437.55, 441)
        for i in range(count)
    ]
    source.extend(
        candle(reversal_bar + timedelta(minutes=i), *ohlc)
        for i, ohlc in enumerate([
            (438.7, 439.4, 436.55, 439.15),
            (442, 442.15, 432.1, 434.65),
            (439.5, 444.35, 439.25, 442),
            (442, 450, 439.4, 449.75),
            (448.55, 450.2, 445.4, 445.4),
        ])
    )
    next_bar = reversal_bar + timedelta(minutes=5)
    source.extend(
        candle(next_bar + timedelta(minutes=i), 450, 451.25, 449.5, 450)
        for i in range(5)
    )
    execution = (
        candle(reversal_bar + timedelta(seconds=25), 438.7, 439.4, 436.55, 437.4),
        candle(reversal_bar + timedelta(seconds=30), 437.4, 439.15, 437.4, 439.15),
        candle(reversal_bar + timedelta(minutes=3, seconds=40), 442, 450, 439.4, 449.75),
        candle(reversal_bar + timedelta(minutes=3, seconds=45), 449.75, 449.8, 449.75, 449.75),
        candle(next_bar + timedelta(seconds=10), 450, 451.25, 449.5, 451),
        candle(next_bar + timedelta(seconds=15), 451.25, 451.25, 450, 450),
    )

    run = run_backtest(source, "5m", execution=execution, tick_size=0.05)
    long, short, final_long = run.trades
    first_reversal = reversal_bar + timedelta(seconds=30)
    assert run.fixed_quantity == 65 and {trade.quantity for trade in run.trades} == {65}
    assert (long.direction, long.exit_at, long.exit_price) == ("LONG", first_reversal, 437.35)
    assert (short.direction, short.entry_at, short.entry_price) == ("SHORT", first_reversal, 437.35)
    second_reversal = next_bar + timedelta(seconds=15)
    assert (short.exit_at, short.exit_price) == (second_reversal, 451.30)
    assert (final_long.direction, final_long.entry_at, final_long.entry_price) == (
        "LONG", second_reversal, 451.30,
    )


@pytest.mark.parametrize("complete_seconds", [True, False])
def test_backtester_uses_next_observed_open_and_discloses_minute_fallback(monkeypatch, complete_seconds):
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    minute = start + timedelta(minutes=1)
    cutoff = start.replace(hour=15, minute=15)
    minutes = [
        candle(start, 100, 101, 99, 100),
        candle(minute, 100, 102, 98.5, 101.6),
        candle(cutoff, 101.5, 102, 101, 102),
    ]
    seconds = [
        candle(minute, 100, 100.2, 98.5, 99),
        candle(minute + timedelta(seconds=5), 98.6, 99.4, 98.55, 99),
        candle(minute + timedelta(seconds=10), 99.5, 102, 99.4, 101.8),
        candle(minute + timedelta(seconds=15), 101.6, 101.8, 101.4, 101.6),
    ]
    deployment = Deployment(
        key="previous-candle-execution-test", strategy=NiftyPreviousCandleReversalATMOptions,
        symbol=SYM, timeframe="1m", quantity=1, backtest_fixed_quantity=1,
    )
    tester = Backtester()

    async def history(*args):
        return History(minutes, [], start.date(), tick_size=0.05)

    class Broker:
        async def get_backtest_execution_history(self, symbol, first, last):
            assert (symbol, first, last) == (SYM, start.date(), start.date())
            return seconds if complete_seconds else seconds[1:]

    monkeypatch.setattr(tester, "_history", history)
    run = asyncio.run(tester.run(1, Broker(), deployment, SYM, "1m", start.date(), start.date()))

    if complete_seconds:
        long, short, closing = run.trades
        assert (long.entry_price, long.exit_at, long.exit_price) == (100.05, seconds[1].start, 98.55)
        assert (short.entry_at, short.entry_price, short.exit_at, short.exit_price) == (
            seconds[1].start, 98.55, seconds[3].start, 101.65,
        )
        assert (closing.direction, closing.exit_at, closing.exit_price) == ("LONG", cutoff, 101.45)
        assert "covers 1 of 3" in run.assumptions[-1]
    else:
        long, short = run.trades
        assert (long.exit_at, long.exit_price) == (minute, 98.70)
        assert (short.exit_at, short.exit_price) == (cutoff, 101.55)
        assert "covers 0 of 3" in run.assumptions[-1]


def test_backtest_closes_each_day_when_cutoff_quotes_are_missing():
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    simulation = run_backtest([
        candle(start + timedelta(days=day, minutes=i), 25_000, 25_010, 24_990, 25_005)
        for day in range(2) for i in range(10)
    ], "5m")

    assert [trade.entry_at for trade in simulation.trades] == [
        start + timedelta(days=day, minutes=5) for day in range(2)
    ]
    for trade in simulation.trades:
        assert trade.exit_at == trade.entry_at + timedelta(minutes=5)
        assert trade.exit_price == 25_005
        assert "cutoff quote unavailable" in trade.exit_reason


def test_warmed_initial_entry_does_not_fetch_contract_metadata_on_the_trigger_path():
    async def scenario():
        ctx = LiveOptionContext()
        strategy = NiftyPreviousCandleReversalATMOptions(params(), ctx, 60)
        start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
        await strategy.on_start()
        await seed_0915_candle(strategy, ctx, start)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        warmed_calls = ctx.contract_calls
        assert warmed_calls >= 1

        await send_tick(strategy, ctx, 25_000, start + timedelta(minutes=1))
        assert ctx.contract_calls == warmed_calls
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.orders and ctx.orders[0]["symbol"].endswith("CE")
    assert any(
        {"NFO:NIFTY26D0325000CE", "NFO:NIFTY26D0325000PE"}.issubset(symbols)
        for symbols in ctx.preselected
    )
