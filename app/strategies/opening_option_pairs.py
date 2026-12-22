"""Bind two independent Opening Reference instances to a single pre-open NIFTY snapshot."""

import asyncio
import logging
from collections import defaultdict
from contextlib import AsyncExitStack
from datetime import date, datetime, time, timedelta
from math import floor, isfinite
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.brokers import OrderError
from app.brokers.base import Broker, OptionContract
from app.core import db
from app.core.market import IST
from app.strategies.base import OPENING_EXECUTION_BROKERS, MARKET_OPEN
from app.strategies.models import StrategyInstance
from app.strategies.opening_ema_basket import ARM_AT
from app.strategies.opening_reference_hedges import HEDGE_AT, HEDGE_BUY_CUTOFF, HEDGE_KEY

if TYPE_CHECKING:
    from app.strategies.builtin.nifty_opening_ema_auto import LiveEmaBasket
    from app.strategies.runner import StrategyRunner

log = logging.getLogger(__name__)
OPEN_REFERENCE_KEY = "nifty-open-reference-futures-1pt"
BROKER_STOP_REASON = "Opening reference broker stop"
OPEN_REFERENCE_TP50_KEY = "nifty-open-reference-futures-1pt-tp50"
LEG_KEYS = {side: f"nifty-open-reference-auto-{side.lower()}" for side in ("CE", "PE")}
TP50_LEG_KEYS = {side: f"{key}-tp50" for side, key in LEG_KEYS.items()}
AUTO_OPTION_PAIR_KEY = OPEN_REFERENCE_TP50_KEY
RETIRED_AUTO_LEGS = frozenset(LEG_KEYS.values())
PAIR_KEYS = {OPEN_REFERENCE_KEY: LEG_KEYS, OPEN_REFERENCE_TP50_KEY: TP50_LEG_KEYS}
SIDES = {key: side for legs in PAIR_KEYS.values() for side, key in legs.items()}
PAIR_BY_LEG = {leg: parent for parent, legs in PAIR_KEYS.items() for leg in legs.values()}
PREVIOUS_BODY_KEY = "previous-body-breakout"
PREVIOUS_BODY_LEG_KEYS = {side: f"{PREVIOUS_BODY_KEY}-auto-{side.lower()}" for side in ("CE", "PE")}
PREVIOUS_BODY_SIDES = {key: side for side, key in PREVIOUS_BODY_LEG_KEYS.items()}
AUTO_OPTION_SIDES = SIDES | PREVIOUS_BODY_SIDES
AUTO_PAIR_BY_LEG = PAIR_BY_LEG | dict.fromkeys(PREVIOUS_BODY_SIDES, PREVIOUS_BODY_KEY)
NIFTY_SPOT = "NSE:NIFTY50-INDEX"
WARM_UP = time(9, 19)
SELECT_AT = ARM_AT
SELECTION_END = time(9, 21)
RELEASE_AT = time(15, 30)
STRIKE_STEP = 100
STRIKE_OFFSET = 200


def opening_lot_size(row: StrategyInstance, live_lot: int = 0) -> int:
    return live_lot or (row.strategy_state or {}).get("lot") or row.quantity


def opening_lot_settings(row: StrategyInstance, lots: int, live_lot: int = 0) -> dict:
    maximum = min(row.max_order_qty, row.max_position) // opening_lot_size(row, live_lot)
    if not 1 <= lots <= maximum:
        raise ValueError(f"{AUTO_OPTION_SIDES[row.deployment_key]} allows between 1 and {maximum} lots")
    return {"size_mode": "fixed", "opening_option_lots": lots,
            "fixed_quantity": None, "capital_per_trade": None}


def opening_quantity_settings(row: StrategyInstance, units: int | None, live_lot: int = 0) -> dict:
    maximum = min(row.max_order_qty, row.max_position)
    if units is not None:
        if not 1 <= units <= maximum:
            raise ValueError(f"{AUTO_OPTION_SIDES[row.deployment_key]} allows between 1 and {maximum} units")
        if live_lot and units % live_lot:
            raise ValueError(f"{AUTO_OPTION_SIDES[row.deployment_key]} quantity must be a multiple of {live_lot} units")
    return {"size_mode": "fixed", "opening_option_lots": None,
            "fixed_quantity": units, "capital_per_trade": None}


def select_pair(chain: list[OptionContract], spot: float, day: date, *,
                legacy: bool = False) -> dict[str, OptionContract]:
    expiry = min((c.expiry for c in chain if c.expiry >= day), default=None)
    eligible = [c for c in chain if c.expiry == expiry and c.strike % STRIKE_STEP == 0]
    if legacy:
        call = min((c for c in eligible if c.kind == "CE" and spot - c.strike > STRIKE_STEP),
                   key=lambda c: (-c.strike, c.symbol), default=None)
        put = min((c for c in eligible if c.kind == "PE" and c.strike - spot > STRIKE_STEP),
                  key=lambda c: (c.strike, c.symbol), default=None)
    else:
        atm = STRIKE_STEP * floor((spot + STRIKE_STEP / 2) / STRIKE_STEP)
        call = min((c for c in eligible if c.kind == "CE" and c.strike == atm - STRIKE_OFFSET),
                   key=lambda c: c.symbol, default=None)
        put = min((c for c in eligible if c.kind == "PE" and c.strike == atm + STRIKE_OFFSET),
                  key=lambda c: c.symbol, default=None)
    if call is None or put is None:
        raise OrderError("No eligible CE and PE on the nearest NIFTY expiry")
    return {"CE": call, "PE": put}


class OpeningOptionPairs:
    pairs = PAIR_KEYS
    sides = SIDES
    pair_by_leg = PAIR_BY_LEG
    select_at = SELECT_AT
    selection_end = SELECTION_END
    use_stream_index = True

    def __init__(self, runner: "StrategyRunner") -> None:
        self.runner = runner
        self.watches: dict[int, set[str]] = defaultdict(set)
        self.locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.paused_accounts: set[int] = set()
        self.paused_legs: set[int] = set()
        self._chains: dict[int, tuple[Broker, list[OptionContract]]] = {}
        self._prepared: dict[int, Broker] = {}
        self._warm_options: dict[int, set[str]] = {}
        self._selection_snapshots: dict[int, tuple[float, int]] = {}
        self._started_accounts: set[int] = set()
        self.ema_baskets: dict[tuple[int, str, date], "LiveEmaBasket"] = {}
        self.hedge_armed_units: dict[int, dict[str, int]] = {}
        self._hedge_lots: dict[int, tuple[date, int]] = {}
        self._day: date | None = None
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def entry_enabled(self, row: StrategyInstance) -> bool:
        return (row.auto_armed and row.account_id not in self.paused_accounts
                and row.id not in self.paused_legs)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        await self._release_spot_watches()

    async def arm_pair(self, account_id: int, lots: dict[str, int],
                       quantities: dict[str, int | None],
                       deployment_key: str = AUTO_OPTION_PAIR_KEY,
                       timeframe: str | None = None) -> list[StrategyInstance]:
        keys = self.pairs[deployment_key]
        async with self.locks[account_id], AsyncExitStack() as locks:
            changed_keys = set(keys.values()) if timeframe is not None else {
                keys[side] for side in lots.keys() | quantities.keys()
            }
            live = {inst.config.deployment_key: inst for inst in self.runner.running.values()
                    if inst.account_id == account_id and inst.config.deployment_key in changed_keys}
            for key in sorted(live):
                await locks.enter_async_context(live[key].lock)
            sizes = {}
            async with db.session() as session, session.begin():
                rows = {row.deployment_key: row for row in await session.scalars(
                    select(StrategyInstance).where(StrategyInstance.account_id == account_id,
                                                   StrategyInstance.deployment_key.in_(keys.values())),
                )}
                for row in rows.values():
                    if timeframe is not None and timeframe != row.timeframe and (
                        self.runner.strategy_active(row) or await self.runner.has_unsettled_execution(row)
                    ):
                        raise ValueError("Disarm both option legs and settle their orders and positions before changing timeframe")
                for side, key in keys.items():
                    row = rows.get(key)
                    if row is None:
                        dep = self.runner.deployments[key]
                        row = rows[key] = StrategyInstance(
                            account_id=account_id, deployment_key=key, symbol=NIFTY_SPOT,
                            timeframe=timeframe or dep.timeframe, **dep.settings(),
                        )
                        session.add(row)
                    elif row.status == "archived":
                        row.status, row.last_error = "stopped", None
                    if timeframe is not None:
                        row.timeframe = timeframe
                    lot_size = live[key].lot_size if key in live else 0
                    if side in quantities:
                        sizes[key] = opening_quantity_settings(row, quantities[side], lot_size)
                    elif side in lots:
                        sizes[key] = opening_lot_settings(row, lots[side], lot_size)
                    if key in sizes:
                        for field, value in sizes.get(key, {}).items():
                            setattr(row, field, value)
                    row.auto_armed = True
            for key, inst in live.items():
                for field, value in sizes[key].items():
                    setattr(inst.config, field, value)
            self._started_accounts.discard(account_id)
            return list(rows.values())

    async def set_armed(self, row: StrategyInstance, armed: bool) -> None:
        if armed and row.deployment_key in RETIRED_AUTO_LEGS:
            raise ValueError("This auto option pair has been retired")
        if not armed:
            self.paused_legs.add(row.id)
        try:
            async with self.locks[row.account_id]:
                async with db.session() as session, session.begin():
                    current = await session.get(StrategyInstance, row.id)
                    if current.status in ("removed", "archived"):
                        raise ValueError("Add the auto option pair again to use this leg")
                    current.auto_armed = armed
                if not armed:
                    await self.runner.stop(row.id)
                else:
                    self._started_accounts.discard(row.account_id)
        finally:
            if not armed:
                self.paused_legs.discard(row.id)

    async def archive(self, row: StrategyInstance) -> None:
        async with self.locks[row.account_id]:
            async with db.session() as session, session.begin():
                current = await session.get(StrategyInstance, row.id)
                if current.auto_armed or self.runner.strategy_active(current):
                    raise ValueError("Disarm this leg before removing it")
                if (
                    current.deployment_key in RETIRED_AUTO_LEGS or current.deployment_key in PREVIOUS_BODY_SIDES
                ) and await self.runner.has_unsettled_execution(current):
                    raise ValueError("The leg still has unresolved orders or exposure")
                current.status = "archived"

    async def stop_all(self, account_ids: set[int]) -> list[int]:
        async def stop_account(account_id: int) -> list[int]:
            async with self.locks[account_id]:
                async with db.session() as session, session.begin():
                    rows = list(await session.scalars(select(StrategyInstance).where(
                        StrategyInstance.account_id == account_id, StrategyInstance.auto_armed.is_(True),
                    )))
                    for row in rows:
                        row.auto_armed = False
                stopped = await self.runner.stop_all({account_id})
                return list(dict.fromkeys(stopped + [row.id for row in rows]))

        self.paused_accounts.update(account_ids)
        try:
            return [instance_id for ids in await asyncio.gather(*(stop_account(i) for i in account_ids))
                    for instance_id in ids]
        finally:
            self.paused_accounts.difference_update(account_ids)

    async def _run(self) -> None:
        await self.release_flat_legs(db.utcnow(), retired_only=True)
        while True:
            now = db.utcnow().astimezone(IST)
            clock = now.time()
            if now.weekday() < 5 and WARM_UP <= clock < SELECTION_END:
                try:
                    await self.prepare(now)
                except Exception:
                    log.exception("09:20 option selector failed")
                await asyncio.sleep(0.5)
                continue
            if self._prepared:
                await self._release_spot_watches()
            if now.weekday() < 5 and HEDGE_AT <= clock < HEDGE_BUY_CUTOFF:
                await self.prepare_hedges()
                await asyncio.sleep(2)
                continue
            if now.weekday() < 5 and MARKET_OPEN <= clock < RELEASE_AT:
                next_clock = next(boundary for boundary in (HEDGE_AT, WARM_UP, RELEASE_AT) if boundary > clock)
                wake_at = datetime.combine(now.date(), next_clock, IST)
            else:
                if now.weekday() < 5 and clock < MARKET_OPEN:
                    wake_at = datetime.combine(now.date(), HEDGE_AT, IST)
                    await asyncio.sleep(max(0, (wake_at - db.utcnow().astimezone(IST)).total_seconds()))
                    continue
                if await self.release_flat_legs(now):
                    await asyncio.sleep(2)
                    continue
                day = now.date()
                if clock >= WARM_UP:
                    day += timedelta(days=1)
                while day.weekday() >= 5:
                    day += timedelta(days=1)
                wake_at = datetime.combine(day, WARM_UP, IST)
            await asyncio.sleep(max(0, (wake_at - db.utcnow().astimezone(IST)).total_seconds()))

    async def prepare_hedges(self) -> None:
        deployment = self.runner.deployments.get(HEDGE_KEY)
        if deployment is None:
            return
        managed = {inst.account_id for inst in self.runner.running.values() if inst.config.deployment_key == HEDGE_KEY}
        async with db.session() as session:
            armed = list(await session.scalars(select(StrategyInstance).where(
                StrategyInstance.deployment_key.in_(SIDES), StrategyInstance.auto_armed.is_(True),
                StrategyInstance.status.not_in(("removed", "archived")),
            )))
        by_account: dict[int, list[StrategyInstance]] = defaultdict(list)
        for row in armed:
            if row.id not in self.runner.running and self.entry_enabled(row):
                by_account[row.account_id].append(row)
        accounts = {inst.account_id for inst in self.runner.running.values()} | by_account.keys() | managed

        async def start_account(account_id: int) -> None:
            async with self.locks[account_id]:
                service = self.runner.service(account_id)
                if service is None or not service.connected or service.name not in OPENING_EXECUTION_BROKERS:
                    return
                try:
                    if rows := by_account.get(account_id):
                        day = db.utcnow().astimezone(IST).date()
                        cached = self._hedge_lots.get(account_id)
                        if cached is None or cached[0] != day:
                            chain = await service.require().get_option_contracts(NIFTY_SPOT)
                            nearest = min((contract for contract in chain if contract.expiry >= day and contract.lot > 0),
                                          key=lambda contract: contract.expiry, default=None)
                            if nearest is None:
                                return
                            self._hedge_lots[account_id] = (day, nearest.lot)
                        lot = self._hedge_lots[account_id][1]
                        units = {"CE": 0, "PE": 0}
                        for armed_leg in rows:
                            quantity = armed_leg.fixed_quantity or (armed_leg.opening_option_lots or 1) * lot
                            if 0 < quantity <= min(armed_leg.max_position, armed_leg.max_order_qty) and quantity % lot == 0:
                                units[SIDES[armed_leg.deployment_key]] += quantity
                        self.hedge_armed_units[account_id] = units
                    else:
                        self.hedge_armed_units.pop(account_id, None)
                    if account_id in managed or not self.runner.opening_reference_hedge_targets(account_id):
                        return
                    async with db.session() as session, session.begin():
                        row = await session.scalar(select(StrategyInstance).where(
                            StrategyInstance.account_id == account_id, StrategyInstance.deployment_key == HEDGE_KEY,
                            StrategyInstance.symbol == NIFTY_SPOT, StrategyInstance.timeframe == deployment.timeframe,
                        ))
                        if row is None:
                            row = StrategyInstance(account_id=account_id, deployment_key=HEDGE_KEY,
                                                   symbol=NIFTY_SPOT, timeframe=deployment.timeframe,
                                                   **deployment.settings())
                            session.add(row)
                    await self.runner.start(row.id)
                except Exception:
                    log.exception("09:16 hedge manager could not start for account %s", account_id)

        await asyncio.gather(*(start_account(account_id) for account_id in accounts))

    async def release_flat_legs(self, now: datetime, *, retired_only: bool = False) -> bool:
        """Clear completed selections once their orders and exposure have settled."""
        now = now.astimezone(IST)
        last_session = now.date() if now.time() >= RELEASE_AT else now.date() - timedelta(days=1)
        cutoff = last_session.isoformat()
        retired = StrategyInstance.deployment_key.in_(RETIRED_AUTO_LEGS)
        completed = StrategyInstance.strategy_state["selection_day"].as_string() <= cutoff
        due_filter = retired if retired_only else retired | completed
        try:
            async with db.session() as session:
                due = (await session.execute(
                    select(StrategyInstance.id, StrategyInstance.account_id).where(
                        StrategyInstance.deployment_key.in_(self.sides),
                        StrategyInstance.status.not_in(("archived", "removed")),
                        due_filter,
                    ),
                )).all()
        except Exception:
            log.exception("Could not find completed opening option selections")
            return True

        async def release(instance_id: int, account_id: int) -> bool:
            async with self.locks[account_id]:
                try:
                    async with db.session() as session:
                        row = await session.get(StrategyInstance, instance_id)
                    if row is None or row.status in ("archived", "removed"):
                        return False
                    retiring = row.deployment_key in RETIRED_AUTO_LEGS
                    selected = (row.strategy_state or {}).get("selection_day")
                    if not retiring and (not selected or selected > cutoff):
                        return False
                    if await self.runner.has_unsettled_execution(row):
                        return True
                    if self.runner.strategy_active(row):
                        await self.runner.stop(instance_id)
                        if await self.runner.has_unsettled_execution(row):
                            return True
                    async with db.session() as session, session.begin():
                        current = await session.get(StrategyInstance, instance_id)
                        if retiring:
                            current.auto_armed = False
                            current.status = "archived"
                        else:
                            lot = (current.strategy_state or {}).get("lot")
                            current.symbol = NIFTY_SPOT
                            current.strategy_state = {"lot": lot} if lot else {}
                    await self.runner.accounts.publish(account_id, {
                        "type": "strategy_status", "instance_id": instance_id,
                        "status": current.status, "error": current.last_error, "active": False,
                    })
                except Exception:
                    log.exception("Could not release opening option instance %s", instance_id)
                    return True
                return False

        return any(await asyncio.gather(*(release(instance_id, account_id) for instance_id, account_id in due)))

    async def prepare(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if now.time() >= self.selection_end:
            await self._release_spot_watches()
            return
        if self._day != now.date():
            await self._release_spot_watches()
            self._chains.clear()
            self._selection_snapshots.clear()
            self._started_accounts.clear()
            self.ema_baskets = {key: value for key, value in self.ema_baskets.items() if key[-1] == now.date()}
            self._day = now.date()
        async with db.session() as session:
            accounts = set(await session.scalars(select(StrategyInstance.account_id).where(
                StrategyInstance.deployment_key.in_(self.sides), StrategyInstance.auto_armed.is_(True),
            )))
        ids = (accounts - self._started_accounts) | set(self._prepared)
        await asyncio.gather(*(self._prepare_account(i, now) for i in ids))

    async def _prepare_account(self, account_id: int, now: datetime) -> None:
        async with self.locks[account_id]:
            async with db.session() as session:
                rows = list(await session.scalars(select(StrategyInstance).where(
                    StrategyInstance.account_id == account_id, StrategyInstance.deployment_key.in_(self.sides),
                )))
            armed = [row for row in rows if self.entry_enabled(row) and row.status not in ("archived", "removed")]
            selected = now.time() >= self.select_at
            day = now.date().isoformat()
            bound = [row for row in armed if row.strategy_state.get("selection_day") == day]
            pending = [row for row in armed if row.strategy_state.get("selection_day") != day]
            ready = [row for row in bound if row.id not in self.runner.running]
            try:
                if not armed:
                    return
                service = self.runner.service(account_id)
                if service is None or not service.connected or service.name not in OPENING_EXECUTION_BROKERS or service.broker is None:
                    raise OrderError("The opening pair needs a connected FYERS or Arrow account")
                broker = service.broker
                if not selected:
                    if pending:
                        if self.use_stream_index:
                            await self._warm_spot(account_id, broker)
                        chain = await self._chain(account_id, broker)
                        if self.use_stream_index:
                            await self._warm_option_books(
                                account_id, broker, chain, now.date(),
                                legacy=all(row.deployment_key in RETIRED_AUTO_LEGS for row in pending),
                            )
                    return
                if pending:
                    ready.extend(await self._select_unbound(account_id, broker, pending, bound, now.date()))
                if ready:
                    await self._start_legs(ready, broker)
                if all(row.strategy_state.get("selection_day") == day and row.id in self.runner.running
                       for row in armed):
                    self._started_accounts.add(account_id)
            except Exception as exc:
                if selected:
                    await self._selection_failed(
                        [row for row in armed if row.id not in self.runner.running], str(exc) or type(exc).__name__,
                    )
                else:
                    log.debug("Prewarming NIFTY options for %s: %s", account_id, exc)
            finally:
                if not armed or account_id in self._selection_snapshots or not pending:
                    if prepared := self._prepared.pop(account_id, None):
                        await self._release_prepared(account_id, prepared)

    def _seconds_before_selection_end(self) -> float:
        now = db.utcnow().astimezone(IST)
        remaining = (datetime.combine(now.date(), self.selection_end, IST) - now).total_seconds()
        if remaining <= 0:
            raise OrderError(f"The {self.select_at:%H:%M} selection window closed")
        return remaining

    async def _warm_spot(self, account_id: int, broker: Broker) -> None:
        prepared = self._prepared.get(account_id)
        if prepared is broker:
            return
        if prepared is not None:
            self._prepared.pop(account_id)
            await self._release_prepared(account_id, prepared)
        self.watches[account_id].add(NIFTY_SPOT)
        try:
            async with asyncio.timeout(min(5.0, self._seconds_before_selection_end())):
                await broker.subscribe([NIFTY_SPOT])
        except (Exception, asyncio.CancelledError):
            await self._release(account_id, broker, {NIFTY_SPOT})
            raise
        self._prepared[account_id] = broker

    async def _warm_option_books(self, account_id: int, broker: Broker, chain: list[OptionContract],
                                 day: date, *, legacy: bool) -> None:
        now = db.utcnow().astimezone(IST)
        remaining = (datetime.combine(day, self.select_at, IST) - now).total_seconds()
        snapshot = broker.stream_index_snapshot(NIFTY_SPOT)
        if (remaining <= 1 or snapshot is None or not isfinite(snapshot[0]) or snapshot[0] <= 0
                or not 0 <= now.timestamp() - snapshot[1] <= 15):
            return
        pair = select_pair(chain, snapshot[0], day, legacy=legacy)
        wanted = {contract.symbol for contract in pair.values()}
        previous = self._warm_options.get(account_id, set())
        unconfirmed = getattr(broker, "unconfirmed_subscriptions", None)
        missing = unconfirmed(wanted) if unconfirmed else wanted - previous
        self.watches[account_id].update(wanted)
        try:
            if missing:
                async with asyncio.timeout(min(5.0, remaining)):
                    await broker.subscribe(sorted(missing))
        except (Exception, asyncio.CancelledError):
            await self._release(account_id, broker, wanted - previous)
            raise
        self._warm_options[account_id] = wanted
        await self._release(account_id, broker, previous - wanted)

    async def _release_prepared(self, account_id: int, broker: Broker) -> None:
        await self._release(account_id, broker, {NIFTY_SPOT} | self._warm_options.pop(account_id, set()))

    async def _release_spot_watches(self) -> None:
        prepared = tuple(self._prepared.items())
        self._prepared.clear()
        await asyncio.gather(*(self._release_prepared(account_id, broker) for account_id, broker in prepared))

    async def _select_unbound(self, account_id: int, broker: Broker, rows: list[StrategyInstance],
                              bound: list[StrategyInstance], day: date) -> list[StrategyInstance]:
        try:
            snapshot = self._selection_snapshots.get(account_id)
            if snapshot is None:
                # If the app restarted mid-selection, finish from the snapshot already saved by
                # an eligible peer so a later tick cannot change the counterpart's contract.
                for row in bound:
                    spot = row.strategy_state.get("spot")
                    epoch = row.strategy_state.get("spot_epoch")
                    if type(spot) in (int, float) and isfinite(spot) and spot > 0 and type(epoch) is int:
                        snapshot = (spot, epoch)
                        break
                else:
                    if self.use_stream_index:
                        await self._warm_spot(account_id, broker)
                    snapshot = await self._snapshot(broker, day)
            contracts = await self._chain(account_id, broker)
        except Exception as exc:
            await self._selection_failed(rows, str(exc) or type(exc).__name__)
            return []

        groups = defaultdict(list)
        for row in rows:
            groups[self.pair_by_leg[row.deployment_key]].append(row)
        ready = []
        for parent, legs in groups.items():
            try:
                pair = select_pair(contracts, snapshot[0], day, legacy=parent == OPEN_REFERENCE_KEY)
            except OrderError as exc:
                self._chains.pop(account_id, None)
                await self._selection_failed(legs, str(exc))
                continue
            self._selection_snapshots[account_id] = snapshot
            for row in legs:
                try:
                    await self._bind(row, pair[self.sides[row.deployment_key]], day.isoformat(), snapshot)
                except Exception as exc:
                    await self._selection_failed([row], str(exc) or type(exc).__name__)
                else:
                    ready.append(row)
        return ready

    async def _chain(self, account_id: int, broker: Broker) -> list[OptionContract]:
        cached = self._chains.get(account_id)
        if cached is None or cached[0] is not broker:
            async with asyncio.timeout(min(5.0, self._seconds_before_selection_end())):
                chain = await broker.get_option_contracts(NIFTY_SPOT)
            if not chain:
                raise OrderError("NIFTY option catalogue is empty")
            cached = self._chains[account_id] = (broker, chain)
        return cached[1]

    async def _snapshot(self, broker: Broker, day: date) -> tuple[float, int]:
        try:
            async with asyncio.timeout(min(4.0, self._seconds_before_selection_end())):
                while (now := db.utcnow().astimezone(IST)).date() == day and now.time() < self.selection_end:
                    snapshot = broker.stream_index_snapshot(NIFTY_SPOT)
                    if (snapshot is not None and 0 <= now.timestamp() - snapshot[1] <= 15
                            and isfinite(snapshot[0]) and snapshot[0] > 0):
                        return snapshot
                    await asyncio.sleep(0.05)
        except TimeoutError:
            pass
        raise OrderError("No fresh NIFTY snapshot for the 09:20 selection")

    async def _bind(self, row: StrategyInstance, contract: OptionContract,
                    day: str, snapshot: tuple[float, int]) -> None:
        self._seconds_before_selection_end()
        if await self.runner.has_unsettled_execution(row):
            raise OrderError(f"{self.sides[row.deployment_key]} has unresolved orders or exposure on its old contract")
        if self.runner.strategy_active(row):
            await self.runner.stop(row.id)
            if await self.runner.has_unsettled_execution(row):
                raise OrderError(f"{self.sides[row.deployment_key]} still has unsettled execution")
        self._seconds_before_selection_end()
        async with db.session() as session, session.begin():
            current = await session.get(StrategyInstance, row.id)
            current.symbol = contract.symbol
            current.strategy_state = {
                "selection_day": day, "contract": contract.symbol, "strike": contract.strike,
                "expiry": contract.expiry.isoformat(), "spot": snapshot[0], "spot_epoch": snapshot[1],
                "lot": contract.lot,
            }
            current.last_error = None
        row.symbol = contract.symbol
        row.strategy_state = current.strategy_state

    async def _start_legs(self, rows: list[StrategyInstance], broker: Broker) -> None:
        account_id = rows[0].account_id
        grouped = defaultdict(list)
        for row in rows:
            grouped[row.symbol].append(row)
        symbols = set(grouped)
        service = self.runner.service(account_id)
        if unconfirmed := getattr(broker, "unconfirmed_subscriptions", None):
            unwatched = unconfirmed(symbols)
        else:
            unwatched = symbols - service.watched_symbols() if service is not None else symbols

        async def start_symbol(symbol: str, legs: list[StrategyInstance]) -> None:
            try:
                if symbol in unwatched:
                    async with asyncio.timeout(min(5.0, self._seconds_before_selection_end())):
                        await broker.subscribe([symbol])
                self._seconds_before_selection_end()
            except Exception as exc:
                await self._selection_failed(legs, str(exc) or type(exc).__name__)
                return
            results = await asyncio.gather(*(self.runner.start(row.id) for row in legs), return_exceptions=True)
            for row, result in zip(legs, results, strict=True):
                if isinstance(result, Exception):
                    await self._selection_failed([row], str(result) or type(result).__name__)

        self.watches[account_id].update(symbols)
        try:
            await asyncio.gather(*(start_symbol(symbol, legs) for symbol, legs in grouped.items()))
        finally:
            await self._release(account_id, broker, symbols - self._warm_options.get(account_id, set()))

    async def _release(self, account_id: int, broker: Broker, symbols: set[str]) -> None:
        self.watches[account_id].difference_update(symbols)
        service = self.runner.service(account_id)
        if service is not None and service.broker is broker:
            unwatched = symbols - service.watched_symbols()
            if unwatched:
                try:
                    async with asyncio.timeout(3):
                        await broker.unsubscribe(sorted(unwatched))
                except Exception:
                    log.warning("Could not release opening subscriptions for account %s", account_id)

    async def _selection_failed(self, rows: list[StrategyInstance], error: str) -> None:
        for row in rows:
            note = f"{self.select_at:%H:%M} selection unavailable: {error}"[:1024]
            async with db.session() as session, session.begin():
                current = await session.get(StrategyInstance, row.id)
                if current.last_error == note or (current.last_error and self.runner.strategy_active(current)):
                    continue
                current.last_error = note
            await self.runner.accounts.publish(row.account_id, {
                "type": "strategy_status", "instance_id": row.id, "status": current.status, "error": note,
            })


class MarketOpenOptionPairs(OpeningOptionPairs):
    """Select the breakout legs from the exchange's 09:15 NIFTY candle open."""

    pairs = {PREVIOUS_BODY_KEY: PREVIOUS_BODY_LEG_KEYS}
    sides = PREVIOUS_BODY_SIDES
    pair_by_leg = dict.fromkeys(PREVIOUS_BODY_SIDES, PREVIOUS_BODY_KEY)
    select_at = MARKET_OPEN
    selection_end = time(9, 17)
    warm_up = time(9, 14)
    use_stream_index = False

    def __init__(self, runner: "StrategyRunner", opening_options: OpeningOptionPairs) -> None:
        super().__init__(runner)
        self.locks = opening_options.locks
        self.paused_accounts = opening_options.paused_accounts
        self.paused_legs = opening_options.paused_legs

    def selected_for_today(self, row: StrategyInstance) -> bool:
        state = row.strategy_state or {}
        return (
            state.get("selection_day") == db.utcnow().astimezone(IST).date().isoformat()
            and state.get("contract") == row.symbol
        )

    def can_open(self, row: StrategyInstance) -> bool:
        return self.entry_enabled(row) and self.selected_for_today(row)

    async def _run(self) -> None:
        while True:
            now = db.utcnow().astimezone(IST)
            clock = now.time()
            if now.weekday() < 5 and self.warm_up <= clock < self.selection_end:
                try:
                    await self.prepare(now)
                except Exception:
                    log.exception("Market-open option selector failed")
                await asyncio.sleep(0.5)
                continue
            if self._prepared:
                await self._release_spot_watches()
            if await self.release_flat_legs(now):
                await asyncio.sleep(2)
                continue
            day = now.date()
            if now.weekday() < 5 and self.selection_end <= clock < RELEASE_AT:
                wake_at = datetime.combine(day, RELEASE_AT, IST)
            else:
                if clock >= RELEASE_AT:
                    day += timedelta(days=1)
                while day.weekday() >= 5:
                    day += timedelta(days=1)
                wake_at = datetime.combine(day, self.warm_up, IST)
            await asyncio.sleep(max(0, (wake_at - db.utcnow().astimezone(IST)).total_seconds()))

    async def _bind(self, row: StrategyInstance, contract: OptionContract,
                    day: str, snapshot: tuple[float, int]) -> None:
        quantity = row.fixed_quantity or (row.opening_option_lots or 1) * contract.lot
        if not contract.lot or not 0 < quantity <= min(row.max_position, row.max_order_qty) or quantity % contract.lot:
            raise OrderError(f"{self.sides[row.deployment_key]} quantity must be in whole exchange lots within the size limit")
        await super()._bind(row, contract, day, snapshot)

    async def _snapshot(self, broker: Broker, day: date) -> tuple[float, int]:
        opening = datetime.combine(day, self.select_at, IST)
        async with asyncio.timeout(min(4.0, self._seconds_before_selection_end())):
            candles = await broker.get_history(NIFTY_SPOT, "1", day, day)
        prices = {bar.open for bar in candles if bar.start == opening and isfinite(bar.open) and bar.open > 0}
        if len(prices) != 1:
            raise OrderError("The 09:15 NIFTY opening price is not available yet")
        return prices.pop(), int(opening.timestamp())
