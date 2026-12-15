import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.orders.schemas import Product, Side
from app.strategies.opening_option_pairs import OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY
from app.strategies.runner import RunningInstance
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
