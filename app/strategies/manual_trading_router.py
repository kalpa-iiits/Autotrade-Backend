"""Prepare contracts over HTTP and accept Buy on an authenticated account socket."""
from asyncio import Lock
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket
from pydantic import BaseModel, Field, TypeAdapter
from sqlalchemy import select

from app.accounts.dependencies import account_runtime
from app.accounts.registry import AccountRuntime
from app.brokers import OrderError
from app.core import db
from app.core.connections import ConnectionManager
from app.core.http import broker_errors, broker_or_503
from app.core.schemas import Ping
from app.core.ws import serve
from app.strategies.builtin.manual_trading import (
    IST, KEY, MAX_UNITS, ManualRisk, ManualTrading, PreparedOption,
)
from app.strategies.instruments import option_side
from app.strategies.models import StrategyInstance
from app.strategies.runner import StrategyRunner

router = APIRouter(prefix="/accounts/{account_id}", tags=["manual trading"])
_prepare_locks: dict[int, Lock] = defaultdict(Lock)


class PrepareManualOption(ManualRisk):
    symbol: str = Field(min_length=1, max_length=64)
    side: Literal["PE", "CE"]


class ManualOptionStatus(PreparedOption):
    instance_id: int
    symbol: str
    running: bool
    busy: bool
    position: int
    error: str | None


class ManualOptionTickSize(BaseModel):
    tick_size: float | None


class BuyManualOption(BaseModel):
    action: Literal["buy"]
    request_id: str = Field(min_length=1, max_length=64)
    instance_id: int = Field(gt=0, strict=True)
    revision: str = Field(min_length=1, max_length=64)


def _status(row: StrategyInstance, runner: StrategyRunner) -> ManualOptionStatus:
    live = runner.running.get(row.id)
    prepared = PreparedOption.model_validate(row.strategy_state["manual_preparation"])
    return ManualOptionStatus(
        **prepared.model_dump(), instance_id=row.id, symbol=row.symbol, running=live is not None,
        busy=bool(live and live.strategy.busy), position=live.position if live else 0,
        error=row.last_error,
    )


@router.get("/manual-trading")
async def prepared_options(request: Request, runtime: AccountRuntime = Depends(account_runtime)) -> list[ManualOptionStatus]:
    runner = request.app.state.strategy_runner
    async with db.session() as session:
        rows = list(await session.scalars(select(StrategyInstance).where(
            StrategyInstance.account_id == runtime.id,
            StrategyInstance.deployment_key == KEY,
            StrategyInstance.status.not_in(("removed", "archived")),
        )))
    return [_status(row, runner) for row in rows]


@router.get("/manual-trading/tick-size")
async def manual_option_tick_size(symbol: str, runtime: AccountRuntime = Depends(account_runtime)) -> ManualOptionTickSize:
    symbol = symbol.strip().upper()
    if not option_side(symbol):
        raise HTTPException(422, "Choose a listed CE or PE option")
    async with broker_errors():
        tick_size = await broker_or_503(runtime.service).get_tick_size(symbol)
    return ManualOptionTickSize(tick_size=tick_size)


@router.post("/manual-trading/prepare")
async def prepare_option(
    request: Request, body: PrepareManualOption, runtime: AccountRuntime = Depends(account_runtime),
) -> ManualOptionStatus:
    runner: StrategyRunner = request.app.state.strategy_runner
    dep = runner.deployments[KEY]
    if runtime.broker not in dep.strategy.required_execution_brokers:
        raise HTTPException(422, "Manual trading requires an Arrow, FYERS, or Zerodha account")
    symbol = body.symbol.strip().upper()
    if option_side(symbol) != body.side:
        raise HTTPException(422, f"Choose a listed {body.side} option for this chart")
    broker = broker_or_503(runtime.service)
    async with broker_errors():
        catalogue = await broker.get_option_catalogue()
    today = datetime.now(IST).date()
    contract = next((c for contracts in catalogue.values() for c in contracts if c.symbol == symbol), None)
    if contract is None or contract.kind != body.side or contract.expiry < today or contract.lot <= 0:
        raise HTTPException(422, f"Cannot verify an unexpired {body.side} contract and its lot size")
    quantity = body.lots * contract.lot
    if quantity > MAX_UNITS:
        raise HTTPException(422, f"Order size is {quantity} units. The maximum is {MAX_UNITS}")
    values = body.model_dump(exclude={"symbol"}) | {"quantity": quantity, "expiry": contract.expiry}

    async with _prepare_locks[runtime.id]:
        async with db.session() as session:
            row = await session.scalar(select(StrategyInstance).where(
                StrategyInstance.account_id == runtime.id, StrategyInstance.deployment_key == KEY,
                StrategyInstance.symbol == symbol, StrategyInstance.timeframe == dep.timeframe,
                StrategyInstance.launch_key == "",
            ))
        lifecycle = runner.instance_start_lock(row.id) if row else nullcontext()
        async with lifecycle:
            existing = PreparedOption.model_validate(row.strategy_state["manual_preparation"]) if row else None
            if existing is None or existing.model_dump(exclude={"revision"}) != values:
                prepared = PreparedOption(**values, revision=uuid4().hex)
                live = runner.running.get(row.id) if row else None
                strategy = live.strategy if live else None
                if strategy is not None:
                    if strategy.busy:
                        raise HTTPException(409, "Wait for this contract's position and orders to settle before changing settings")
                    strategy.configuring = True
                    try:
                        if await runner.has_unsettled_execution(row):
                            raise HTTPException(409, "Wait for this contract's orders to reconcile")
                        await runner.save_strategy_state(live, live.strategy_state | {
                            "manual_preparation": prepared.model_dump(mode="json"),
                        })
                        strategy.prepared = prepared
                    finally:
                        strategy.configuring = False
                else:
                    if row is not None and await runner.has_unsettled_execution(row):
                        raise HTTPException(409, "Resume monitoring with the existing settings before changing them")
                    async with db.session() as session, session.begin():
                        if row is None:
                            row = StrategyInstance(
                                account_id=runtime.id, deployment_key=KEY, symbol=symbol,
                                timeframe=dep.timeframe, status="stopped", **dep.settings(),
                            )
                            session.add(row)
                        else:
                            row = await session.get(StrategyInstance, row.id)
                            row.status, row.last_error = "stopped", None
                        row.strategy_state = {"manual_preparation": prepared.model_dump(mode="json")}
            elif row.status == "archived":
                async with db.session() as session, session.begin():
                    row = await session.get(StrategyInstance, row.id)
                    row.status, row.last_error = "stopped", None
        try:
            await runner.start(row.id, manual_start=True)
        except (OrderError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        async with db.session() as session:
            return _status(await session.get(StrategyInstance, row.id), runner)


@router.websocket("/ws/manual-trading")
async def manual_trading_socket(ws: WebSocket, account_id: int):
    accounts = ws.app.state.accounts
    runtime = accounts.get(account_id)
    runner: StrategyRunner = ws.app.state.strategy_runner
    manager = ConnectionManager()

    async def handle(msg: BuyManualOption, received_ns: int) -> dict:
        live = runner.running.get(msg.instance_id)
        if (runtime is None or accounts.get(account_id) is not runtime or live is None
                or live.account_id != account_id or not isinstance(live.strategy, ManualTrading)):
            raise OrderError("Prepare this option on the selected account before buying")
        return await live.strategy.trigger_buy(msg.revision, msg.request_id, received_ns)

    await serve(ws, TypeAdapter(BuyManualOption | Ping), handle, runtime, lambda _: manager)
