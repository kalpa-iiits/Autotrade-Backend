import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.orders.schemas import Product, Side
from app.strategies import runner as runner_module
from app.strategies.opening_option_pairs import OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY
from app.strategies.runner import OptionPrice, RunningInstance
from tests.conftest import ACCOUNT, run, runtime


def test_blocked_stop_retry_does_not_discard_matching_audit_for_both_variants(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    symbol = "NSE:NIFTY26DEC24200CE"
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(runner, "_reconcile_broker_state", AsyncMock(return_value={}))
    place = AsyncMock()
    monkeypatch.setattr(service, "place_order", place)

    async def exercise():
        instances = []
        for key in (OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY):
            call, _ = await runner.opening_options.arm_pair(ACCOUNT, {}, {"CE": 65}, key)
            call.symbol = symbol
            inst = RunningInstance(call)
            inst.strategy = SimpleNamespace(trade_during_reconciliation=True, keep_running_on_reconciliation_error=True,
                                            independent_option_legs=False)
            inst.position = 65
            inst.positions[symbol] = 65
            inst.opening_position_error = "MARGIN ownership check pending"
            inst.reconciliation_error = inst.opening_position_error
            runner.running[inst.id] = inst
            instances.append(inst)

        reading, release = asyncio.Event(), asyncio.Event()

        async def slow_positions():
            reading.set()
            await release.wait()
            return []  # The audited position match is supplied by _reconcile_broker_state above.

        monkeypatch.setattr(service.broker, "get_positions", slow_positions)
        audit = asyncio.create_task(runner._reconcile_running())
        try:
            await asyncio.wait_for(reading.wait(), 1)
            for inst in instances:
                signal = await runner.request(
                    inst, Side.SELL, 65, "retry protection", product=Product.DELIVERY,
                    reduce_only=True, broker_stop=(149, 140), opening_protection=True,
                )
                assert signal.outcome == "blocked" and signal.message == inst.opening_position_error
        finally:
            release.set()
            await audit
        assert all(inst.opening_position_error is None for inst in instances)
        assert all(inst.reconciliation_error is None for inst in instances)
        place.assert_not_awaited()

    run(client, exercise)


def test_opening_exit_reprice_rechecks_coverage_after_waiting_for_capacity(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    symbol = "NSE:NIFTY26DEC24200CE"
    modify = AsyncMock()
    monkeypatch.setattr(service.broker, "modify_order", modify)
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(runner, "_option_price", AsyncMock(return_value=OptionPrice(90, "bid", "stream", 1)))

    async def exercise():
        row, _ = await runner.opening_options.arm_pair(ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_TP50_KEY)
        row.symbol = symbol
        inst = RunningInstance(row)
        inst.strategy = SimpleNamespace(trade_during_reconciliation=True)
        inst.position = inst.positions[symbol] = 65
        inst.pending_order_ids.add("own-exit")
        runner.running[inst.id] = inst
        waiting, release, acquired = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def wait_for_capacity(**options):
            assert options["priority"]
            waiting.set()
            await release.wait()
            acquired.set()

        monkeypatch.setattr(service._orders_limit, "acquire", wait_for_capacity)
        chase = asyncio.create_task(runner._chase(inst, "own-exit", symbol, Side.SELL, 95, closing=True))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            inst.opening_position_error = "Confirmed MARGIN shortfall"
            release.set()
            await asyncio.wait_for(acquired.wait(), 1)
            modify.assert_not_awaited()
            assert runner._option_price.await_args.kwargs["buffer_pct"] == 2
        finally:
            chase.cancel()
            await asyncio.gather(chase, return_exceptions=True)
            del runner.running[inst.id]

    run(client, exercise)


def test_shutdown_order_deadline_bounds_an_inflight_orderbook_read(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    monkeypatch.setattr(runner_module, "SHUTDOWN_ORDER_TIMEOUT", 0.02)
    monkeypatch.setattr(runner, "_recover_stopped_unknown_submissions", AsyncMock())

    async def exercise():
        read_cancelled = asyncio.Event()

        async def read_orders(*, recovery_priority):
            assert recovery_priority
            try:
                await asyncio.Future()
            finally:
                read_cancelled.set()

        monkeypatch.setattr(service, "resync", read_orders)
        key = (ACCOUNT, "unresolved")
        runner._pending_submissions[key] = SimpleNamespace(
            submission_unknown=True, request=SimpleNamespace(client_order_id=key[1]),
            instance=SimpleNamespace(account_id=ACCOUNT),
        )
        try:
            await asyncio.wait_for(runner.quiesce(), 0.5)
            assert read_cancelled.is_set()
            assert key in runner._pending_submissions  # Shutdown preserves genuinely unknown ownership.
        finally:
            runner._pending_submissions.pop(key, None)

    run(client, exercise)
