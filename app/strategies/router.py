"""Strategies app: run the strategies declared in app/strategies/deployments.py on your own
broker accounts.

Code defines each strategy's logic, parameters, size, limits and mode (a "deployment"): the
catalog. Each user chooses where it runs: add instances of a deployment on one of their broker
accounts, each with its own symbol and timeframe, change those while an instance is stopped,
start/stop them, and see their signals. Users only ever see and touch their own instances.
"""

import asyncio
import logging
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field, TypeAdapter
from sqlalchemy import func, select

from app.accounts import store
from app.accounts.dependencies import owns
from app.auth.dependencies import require_user
from app.auth.models import User
from app.brokers import OrderError
from app.core import db
from app.core.http import broker_errors, broker_or_503
from app.strategies.backtest import (
    DEFAULT_CAPITAL, DEFAULT_SIZE_PCT, DEPLOYMENT_SIZE, Backtester, BacktestCoverageError, BacktestError, Run,
)
from app.strategies.base import OPENING_EXECUTION_BROKERS
from app.strategies.builtin.manual_trading import KEY as MANUAL_TRADING_KEY
from app.strategies.builtin.nifty_crossover_arm_replay import CROSSOVER_ARM_REPLAY
from app.strategies.builtin.nifty_green_candle_option_arm import EXECUTION_BROKERS, MAX_UNITS, OPTIONS_ARM_KEY
from app.strategies.builtin.nifty_reference_breakout_launcher import NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY
from app.strategies.builtin.nifty_opening_ema_auto import (
    BREAKOUT_ENTRY_CUTOFF, BREAKOUT_FROM, BREAKOUT_STOP_POINTS, BREAKOUT_WINDOW,
)
from app.strategies.deployment import (
    EDITABLE_PARAMETERS, BacktestReference, DailyProfitPoints, DailyTradeCap, Deployment, EmaLength, ReferencePrice, TakeProfitPoints,
)
from app.strategies.instruments import option_side, search_future_instruments, search_instruments, search_option_instruments
from app.strategies.nifty_option_replay import archived_option_expiries
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_ema_basket import EXIT_AT
from app.strategies.opening_option_pairs import (
    AUTO_OPTION_PAIR_KEY, OPEN_REFERENCE_KEY, PAIR_BY_LEG, PAIR_KEYS, RETIRED_AUTO_LEGS, SELECT_AT, SIDES,
    opening_lot_settings, opening_lot_size, opening_quantity_settings,
)
from app.strategies.opening_reference_hedges import HEDGE_KEY
from app.strategies.runner import (
    RECONCILIATION_HOLD_PREFIX, RETRY_NOTE, StrategyError, StrategyRunner, signal_dict, sized_quantity,
)

router = APIRouter(prefix="/strategies", tags=["strategies"])
log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
HIDDEN = ("archived", "removed")
DEFAULT_PAGE_SIZE = 5
MAX_PAGE_SIZE = 100


def _pagination(page: int, page_size: int, total: int, **extra) -> dict:
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": (total + page_size - 1) // page_size,
        **extra,
    }


class Sizing(BaseModel):
    """Position sizing: `fixed_quantity` units per trade (None = the strategy's default), or
    `capital_per_trade` rupees' worth at entry. The strategy's code limits cap both."""
    size_mode: Literal["fixed", "capital"] | None = None
    fixed_quantity: int | None = Field(default=None, gt=0)
    capital_per_trade: Decimal | None = Field(default=None, gt=0, max_digits=14, decimal_places=2)


class InstanceSettings(Sizing):
    take_profit_points: TakeProfitPoints | None = None
    ema_length: EmaLength | None = None
    daily_profit_points: DailyProfitPoints | None = None
    daily_trade_cap: DailyTradeCap | None = None
    reference_price: ReferencePrice | None = None

    def parameter_overrides(self) -> dict:
        return self.model_dump(include=set(EDITABLE_PARAMETERS), exclude_none=True)


class InstanceCreate(InstanceSettings):
    deployment_key: str
    account_id: int
    symbol: str = Field(min_length=1, max_length=64)
    timeframe: str


class InstanceUpdate(InstanceSettings):
    symbol: str | None = Field(default=None, min_length=1, max_length=64)
    timeframe: str | None = None
    opening_lots: int | None = Field(default=None, gt=0, strict=True)


class OpeningOptionPairCreate(BaseModel):
    account_id: int
    deployment_key: str = AUTO_OPTION_PAIR_KEY
    timeframe: str | None = None
    ce_quantity: int | None = Field(default=None, gt=0, strict=True)
    pe_quantity: int | None = Field(default=None, gt=0, strict=True)
    ce_lots: int | None = Field(default=None, gt=0, strict=True)
    pe_lots: int | None = Field(default=None, gt=0, strict=True)


class LatencyMetric(BaseModel):
    samples: int
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None


class DispatchLatencyMetric(LatencyMetric):
    p99_ms: float | None


class LatencySummary(BaseModel):
    window_signals: int
    measured_signals: int
    submit: LatencyMetric
    tick_to_dispatch: DispatchLatencyMetric
    decision_to_arrow_sdk: DispatchLatencyMetric | None = None
    arrow_sdk_within_1ms: int | None = None
    acknowledgement: LatencyMetric
    fill: LatencyMetric


def _percentile(values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile, matching the production latency reports."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _latency_metric(values: list[float]) -> LatencyMetric:
    if not values:
        return LatencyMetric(samples=0, p50_ms=None, p95_ms=None, max_ms=None)
    return LatencyMetric(
        samples=len(values),
        p50_ms=round(_percentile(values, 0.50), 3),
        p95_ms=round(_percentile(values, 0.95), 3),
        max_ms=round(max(values), 3),
    )


def _signal_latency(timings: dict, stage: str) -> float | None:
    """Return trigger/exit-detection to stage latency from one monotonic execution trace."""
    exit_trace = timings.get("phase") == "exit"
    prefix = "decision" if exit_trace or "decision_to_trigger_detected_ms" in timings else "tick"
    detected = "exit_detected" if exit_trace else "trigger_detected"
    try:
        origin = float(timings[f"{prefix}_to_{detected}_ms"])
        reached = float(timings[f"{prefix}_to_{stage}_ms"])
    except (KeyError, TypeError, ValueError):
        return None
    value = reached - origin
    return value if value >= 0 else None


def _sizing(body: Sizing, current: StrategyInstance | None, limits: dict, dep: Deployment | None,
            *, timeframe: str) -> dict:
    """The sizing columns after applying `body` to `current` (None: a new instance), checked
    against the strategy's limits."""
    locked = dep.strategy.fixed_quantity_for_timeframe(timeframe) if dep else None
    if locked is not None:
        if body.size_mode not in (None, "fixed") or body.fixed_quantity not in (None, locked):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"This {timeframe} strategy uses a fixed quantity of {locked} units")
        return {"size_mode": "fixed", "fixed_quantity": locked, "capital_per_trade": None}
    mode = body.size_mode or (current.size_mode if current else "fixed")
    if mode == "capital" and dep is not None and not dep.strategy.capital_sizing:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "This strategy is sized by fixed quantity only (it trades option lots)")
    fields = body.model_fields_set
    fixed = body.fixed_quantity if "fixed_quantity" in fields else (current.fixed_quantity if current else None)
    capital = body.capital_per_trade if "capital_per_trade" in fields else (current.capital_per_trade if current else None)
    cap = min(limits["max_order_qty"], limits["max_position"])
    if mode == "fixed" and fixed is not None and fixed > cap:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"This strategy allows at most {cap} units per trade")
    if mode == "capital" and not capital:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Capital sizing needs an amount per trade")
    return {"size_mode": mode, "fixed_quantity": fixed, "capital_per_trade": capital}


def _runner(request: Request) -> StrategyRunner:
    return request.app.state.strategy_runner


async def _check_available_capital(row: StrategyInstance, sizing: dict, runner: StrategyRunner,
                                   dep: Deployment | None) -> None:
    """Reject a size that is known not to fit the account's available cash.

    For cash instruments the current quote gives a useful notional estimate. Option strategies
    choose their contract at signal time, so its premium is not known here; their broker still
    performs the authoritative margin check when each future order is submitted.
    """
    service = runner.service(row.account_id)
    if service is None or not service.connected or service.broker is None:
        return
    try:
        funds = await service.broker.get_funds()
        cash = funds.get("cash")
        if cash is None:
            return
        available = Decimal(str(cash))
        required: Decimal | None = None
        if sizing["size_mode"] == "capital":
            required = sizing["capital_per_trade"]
        elif dep is None or dep.strategy.capital_sizing:
            live = runner.running.get(row.id)
            price = live.last_price if live else None
            if not price:
                price = (await service.broker.get_quotes([row.symbol])).get(row.symbol)
            if price:
                total = sizing["fixed_quantity"] or row.quantity
                required = Decimal(total) * Decimal(str(price))
        if required is not None and required > available:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"Estimated capital required is ₹{required:,.2f}; only ₹{available:,.2f} is available",
            )
    except HTTPException:
        raise
    except OrderError:
        # An unavailable quote/funds snapshot must not make configuration impossible. The broker
        # repeats the capital/margin check before accepting the actual future order.
        return


def _instance_dict(row: StrategyInstance, runner: StrategyRunner) -> dict:
    live = runner.running.get(row.id)
    dep = runner.deployments.get(row.deployment_key)
    side = SIDES.get(row.deployment_key)
    # Strategies that trade derivative contracts expose their deployment quantity as one lot
    # (for example NIFTY: 65). Cash instruments use the broker's exchange lot, normally 1.
    lot_size = (live.lot_size if live and live.lot_size > 1 else
                row.quantity if dep and not dep.strategy.capital_sizing
                and not dep.strategy.uses_instrument_lot(row.symbol) else 1)
    if side:
        lot_size = opening_lot_size(row, live.lot_size if live else 0)
    locked = dep.strategy.fixed_quantity_for_timeframe(row.timeframe) if dep else None
    default_to_lot = bool(dep and dep.strategy.default_instrument_lot)
    total = locked if locked is not None else sized_quantity(
        row, live.last_price if live else None, lot_size if live or not default_to_lot else 0,
        default_to_lot=default_to_lot,
    )
    fixed = locked if locked is not None else row.fixed_quantity
    if row.deployment_key == MANUAL_TRADING_KEY:
        prepared = row.strategy_state["manual_preparation"]
        fixed = total = prepared["quantity"]
        lot_size = total // prepared["lots"]
    size_mode = "fixed" if locked is not None else row.size_mode
    data = {
        "id": row.id, "account_id": row.account_id, "deployment_key": row.deployment_key,
        "strategy": row.strategy, "description": dep.strategy.description if dep else None,
        "label": row.label, "symbol": row.symbol, "timeframe": row.timeframe,
        "active": runner.strategy_active(row),
        "timeframes": list(dep.strategy.timeframes) if dep else [],
        "capital_sizing": dep.strategy.capital_sizing if dep else True,
        "params": ({key: value for key, value in (row.params or {}).items()
                    if key not in dep.strategy.hidden_parameters}
                   if dep and dep.strategy.hidden_parameters else row.params),
        "status": row.status,
        "quantity": row.quantity, "max_order_qty": row.max_order_qty,
        "size_mode": size_mode, "fixed_quantity": fixed,
        "capital_per_trade": (
            float(row.capital_per_trade) if locked is None and row.capital_per_trade is not None else None
        ),
        "lot_size": lot_size,
        "lots": total // lot_size if total and total % lot_size == 0 else None,
        "total_quantity": total,
        # Units the next entry would trade at the last price (None while it has no price).
        "sized_quantity": (
            None if default_to_lot and not live and row.fixed_quantity is None else
            total if size_mode != "capital" or (live and live.last_price) else None
        ),
        "max_position": row.max_position, "max_orders_per_day": row.max_orders_per_day,
        "last_error": row.last_error,
        "position": live.position if live else None,
        "last_price": live.last_price if live else None,
        "orders_today": live.orders_today if live else None,
        "pending_order_id": live.pending_order_id if live else None,
        "dropped_ticks": live.dropped_ticks if live else None,
    }
    if side:
        state = row.strategy_state or {}
        lots = row.opening_option_lots
        if lots is None:
            if row.fixed_quantity is None:
                lots = 1
            elif row.fixed_quantity % lot_size == 0:
                lots = row.fixed_quantity // lot_size
        opening_status = getattr(live.strategy, "opening_status", None) if live else None
        data["opening_option"] = {
            "side": side, "armed": row.auto_armed, "selected_on": state.get("selection_day"),
            "deployment_key": PAIR_BY_LEG[row.deployment_key],
            "retired": row.deployment_key in RETIRED_AUTO_LEGS,
            "lots": lots, "max_lots": min(row.max_order_qty, row.max_position) // lot_size,
            "status": opening_status(db.utcnow()) if opening_status else None,
        }
    if row.deployment_key == OPTIONS_ARM_KEY:
        data["green_option_arm_units"] = (row.strategy_state or {}).get("option_arm_units", {})
    return data


async def _get(instance_id: int, user: User) -> StrategyInstance:
    """The user's instance, or 404 (also for someone else's)."""
    async with db.session() as s:
        row = await s.get(StrategyInstance, instance_id)
    if row is None or row.account_id not in await store.account_ids(user.id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such strategy instance")
    return row


def _check_timeframe(runner: StrategyRunner, deployment_key: str, timeframe: str) -> None:
    dep = runner.deployments.get(deployment_key)
    if dep is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No deployment {deployment_key!r} in code")
    try:
        dep.check_timeframe(timeframe)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e))


async def _check_symbol(
    runner: StrategyRunner, account_id: int, symbol: str, deployment_key: str,
) -> str | None:
    """Ask the account's broker whether it knows the symbol. Returns a warning if it can't be checked."""
    try:
        runner.deployments[deployment_key].strategy.check_symbol(symbol)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    service = runner.service(account_id)
    if service is None or not service.connected:
        return f"Broker account not connected; could not check {symbol!r}"
    today = datetime.now(IST).date()
    try:
        await service.broker.get_history(symbol, "D", today - timedelta(days=7), today)
    except OrderError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{symbol}: {e}")
    return None


async def _conflict(account_id: int, deployment_key: str, symbol: str, timeframe: str,
                    exclude_id: int | None = None, *, launch_key: str = ""):
    async with db.session() as s:
        row = await s.scalar(select(StrategyInstance).where(
            StrategyInstance.account_id == account_id,
            StrategyInstance.deployment_key == deployment_key,
            StrategyInstance.symbol == symbol,
            StrategyInstance.timeframe == timeframe,
            StrategyInstance.launch_key == launch_key,
        ))
    return row if row is not None and row.id != exclude_id else None


@router.get("")
async def list_strategies(request: Request, include_hidden: bool = False, account_id: int | None = None,
                          page: int = Query(1, ge=1),
                          page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
                          strategy_status: Literal["all", "running", "stopped"] = Query("all", alias="status"),
                          user: User = Depends(require_user)):
    runner = _runner(request)
    active = (StrategyInstance.status == "running") | (
        (StrategyInstance.status == "error")
        & (StrategyInstance.deployment_key.in_(runner.reconciliation_active_keys)
           | func.coalesce(StrategyInstance.last_error, "").startswith(RECONCILIATION_HOLD_PREFIX))
        & func.coalesce(StrategyInstance.last_error, "").endswith(RETRY_NOTE)
    )
    mine = await store.account_ids(user.id)
    if account_id is not None:
        mine = [account_id] if account_id in mine else []
    conditions = [StrategyInstance.account_id.in_(mine)]
    if not include_hidden:
        conditions.append(StrategyInstance.status.not_in(HIDDEN))
    filtered = list(conditions)
    if strategy_status == "running":
        filtered.append(active)
    elif strategy_status == "stopped":
        filtered.append(~active)
    query = (select(StrategyInstance).where(*filtered)
             .order_by(StrategyInstance.deployment_key, StrategyInstance.id)
             .offset((page - 1) * page_size).limit(page_size))
    async with db.session() as s:
        total = await s.scalar(select(func.count()).select_from(StrategyInstance).where(*filtered)) or 0
        all_count = await s.scalar(select(func.count()).select_from(StrategyInstance).where(*conditions)) or 0
        running_count = await s.scalar(select(func.count()).select_from(StrategyInstance).where(
            *conditions, active)) or 0
        rows = list(await s.scalars(query))
    return {
        # What code defines: for the "add an instance" form.
        "deployments": [
            {"key": d.key, "strategy": d.strategy.name, "description": d.strategy.description,
             "default_symbol": d.symbol, "default_timeframe": d.timeframe,
             "timeframes": list(d.strategy.timeframes)}
            for d in runner.deployments.values() if d.key not in SIDES and d.key not in (HEDGE_KEY, MANUAL_TRADING_KEY)
        ],
        "strategies": [_instance_dict(r, runner) for r in rows],
        "pagination": _pagination(
            page, page_size, total,
            counts={"all": all_count, "running": running_count, "stopped": all_count - running_count},
        ),
    }


# ---------- catalog: each strategy's page (description, rules, performance) ----------


def _catalog_dict(dep: Deployment) -> dict:
    strategy, values = dep.strategy, dep.params.model_dump(mode="json")
    params = [
        {"name": name, "title": f.title or name.replace("_", " ").capitalize(), "description": f.description,
         "value": values.get(name), "default": f.get_default(call_default_factory=True)}
        for name, f in strategy.Params.model_fields.items()
        if name not in strategy.hidden_parameters
    ]
    for p in params:
        p["default"] = TypeAdapter(object).dump_python(p["default"], mode="json")
    return {
        "key": dep.key, "label": dep.label or dep.key, "strategy": strategy.name,
        "description": strategy.description, "tags": list(strategy.tags),
        "rules": strategy.rules(dep.params), "params": params,
        "default_symbol": dep.symbol, "default_timeframe": dep.timeframe,
        "timeframes": list(strategy.timeframes),
        "backtest_note": strategy.backtest_note,
        "backtest_unavailable": strategy.backtest_unavailable,
        "backtest_only": False,
        "paper_only": strategy.paper_only,
        "required_execution_brokers": list(strategy.required_execution_brokers),
        "capital_sizing": strategy.capital_sizing,
        "backtest_symbol": strategy.backtest_symbol,
        "backtest_option_symbol": strategy.backtest_option_symbol,
        "backtest_initial_capital": dep.backtest_initial_capital,
        "backtest_fixed_quantity": dep.backtest_fixed_quantity,
        "backtest_reference": dep.backtest_reference,
        **({"backtest_references": list(dep.backtest_references)} if dep.backtest_reference is not None else {}),
        "backtest_timeframes": list(dep.tester_timeframes),
        **{key: value for key, value in dep.editable_parameters.items() if key not in strategy.hidden_parameters},
        "execution_quantity_locked": strategy.fixed_quantity_for_timeframe(dep.timeframe) is not None,
        "backtest_quantity_locked": strategy.fixed_backtest_quantity_for_timeframe(dep.timeframe) is not None,
        "backtest_fixed_size_only": strategy.backtest_fixed_size_only,
        "backtest_option_shorts": (hasattr(strategy, "select_backtest_short_option")
                                   or hasattr(strategy, "replay_backtest_options")),
        "backtest_option_pair": hasattr(strategy, "replay_backtest_option_pair"),
        "backtest_weekly_options": hasattr(strategy, "replay_backtest_weekly_options"),
        "backtest_spot_five_second": hasattr(strategy, "replay_backtest_spot"),
        "backtest_native_five_second": strategy.backtest_native_five_second,
        "backtest_default_market": getattr(strategy, "backtest_default_market", "spot"),
        "backtest_option_note": getattr(strategy, "backtest_option_note", None),
        "backtest_commission_per_unit": strategy.backtest_commission_per_unit,
        **{k: v for k, v in dep.settings().items() if k in
           ("quantity", "max_order_qty", "max_position", "max_orders_per_day")},
    }


def _deployment(runner: StrategyRunner, key: str) -> Deployment:
    dep = runner.deployments.get(key)
    if dep is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No strategy {key!r}")
    return dep


def _catalog_entry(runner: StrategyRunner, dep: Deployment) -> dict:
    catalog = _catalog_dict(dep)
    if dep.strategy.name == "nifty_red_candle_short" and (arm := runner.deployments.get(OPTIONS_ARM_KEY)):
        catalog["green_option_arm"] = {
            "key": arm.key, "brokers": list(EXECUTION_BROKERS), "max_units": MAX_UNITS,
            "description": arm.strategy.description,
            "rules": arm.strategy.rules(arm.params),
        }
    if dep.key != AUTO_OPTION_PAIR_KEY or (leg := runner.deployments.get(PAIR_KEYS[dep.key]["CE"])) is None:
        return catalog
    parameters = (
        ("selection_time", "Option selection (IST)", SELECT_AT.isoformat(timespec="seconds")),
        ("reference_candle", "Reference candle (IST)", BREAKOUT_WINDOW),
        ("evaluation_start", "First evaluation", f"{BREAKOUT_FROM:%H:%M:%S} IST"),
        ("entry_cutoff", "Entry cutoff (IST)", f"{BREAKOUT_ENTRY_CUTOFF:%H:%M}"),
        ("stop_offset", "Initial stop below body high (points)", BREAKOUT_STOP_POINTS),
        ("trade_target", "Trade target from entry (points)", leg.strategy.target_points),
        ("session_exit", "Session exit (IST)", EXIT_AT.isoformat(timespec="minutes")),
    )
    catalog["opening_option_details"] = {
        "description": leg.strategy.description,
        "tags": list(leg.strategy.tags),
        "rules": leg.strategy.rules(leg.params),
        "params": [dict(name=name, title=title, value=value, default=value, description=None)
                   for name, title, value in parameters],
        "tester": _catalog_dict(CROSSOVER_ARM_REPLAY),
    }
    return catalog


def _backtest_deployment(runner: StrategyRunner, key: str) -> Deployment:
    if key == CROSSOVER_ARM_REPLAY.key:
        _deployment(runner, AUTO_OPTION_PAIR_KEY)
        return CROSSOVER_ARM_REPLAY
    return _deployment(runner, key)


def _with_parameters(dep: Deployment, overrides: dict, saved: dict | None = None) -> Deployment:
    editable = dep.editable_parameters
    values = (saved or {}) | overrides
    if "reference_price" in editable and values.get("reference_price", editable["reference_price"]) is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Set a reference price for the selected instrument")
    if not overrides:
        return dep
    if overrides.keys() - editable.keys() or overrides.keys() & dep.strategy.hidden_parameters:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This strategy does not support the requested parameter changes")
    return replace(dep, params=dep.params_with_overrides(values))


async def _backtest(request: Request, user: User, key: str, account_id: int, symbol: str, timeframe: str,
                    start: date | None, end: date | None, capital: float, size_pct: float,
                    size_mode: str | None = None, quantity: int | None = None,
                    option_expiry: date | None = None, option_lots: int | None = None,
                    take_profit_points: float | None = None, ema_length: int | None = None,
                    daily_profit_points: float | None = None, daily_trade_cap: int | None = None,
                    reference_price: float | None = None,
                    backtest_reference: BacktestReference | None = None) -> Run:
    runner = _runner(request)
    dep = _backtest_deployment(runner, key)
    account = await store.get_account(account_id)
    if not owns(user, account):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such broker account")
    if dep.strategy.backtest_unavailable:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, dep.strategy.backtest_unavailable)
    settings = {"take_profit_points": take_profit_points, "ema_length": ema_length,
                "daily_profit_points": daily_profit_points, "daily_trade_cap": daily_trade_cap,
                "reference_price": reference_price}
    dep = _with_parameters(dep, {key: value for key, value in settings.items() if value is not None})
    if backtest_reference is not None:
        if dep.backtest_reference is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This strategy uses a fixed reference")
        if backtest_reference not in dep.backtest_references:
            available = ", ".join(reference.upper() for reference in dep.backtest_references)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Choose an available reference ({available}).")
        dep = replace(dep, backtest_reference=backtest_reference)
    try:
        dep.check_backtest_timeframe(timeframe)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    options_requested = option_expiry is not None or option_lots is not None
    fixed_symbol = (dep.strategy.backtest_option_symbol if options_requested else None) or dep.strategy.backtest_symbol
    if fixed_symbol is not None:
        symbol = fixed_symbol
        if symbol == "NSE:NIFTY50-INDEX" and account.broker == "zerodha":
            symbol = "NSE:NIFTY 50"
    try:
        dep.strategy.check_backtest_symbol(symbol.strip())
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    if size_mode == "fixed" and not quantity:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A fixed order size needs a quantity")
    fixed = quantity if size_mode == "fixed" else None if size_mode == "pct" else DEPLOYMENT_SIZE
    async with broker_errors():
        try:
            start, end = Backtester.check_range(start, end)
            if dep.strategy.backtest_without_broker or (dep.strategy.backtest_native_five_second and timeframe == "5s"):
                try:
                    broker = runner.accounts.five_second_history_broker(account_id)
                except OrderError:
                    broker = None
            else:
                service = runner.service(account_id)
                if service is None:
                    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Broker account not available")
                broker = broker_or_503(service)
            return await runner.backtester.run(account_id, broker, dep, symbol.strip(), timeframe, start, end,
                                               capital, size_pct, fixed,
                                               option_expiry=option_expiry, option_lots=option_lots)
        except BacktestError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e


@router.get("/catalog")
async def list_catalog(request: Request, page: int = Query(1, ge=1),
                       page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
                       user: User = Depends(require_user)):
    """Strategies defined in code, paginated for the strategy library."""
    runner = _runner(request)
    hidden = {*SIDES, HEDGE_KEY, OPEN_REFERENCE_KEY, OPTIONS_ARM_KEY, MANUAL_TRADING_KEY}
    deployments = [d for d in runner.deployments.values() if d.key not in hidden]
    start = (page - 1) * page_size
    return {
        "strategies": [_catalog_entry(runner, d) for d in deployments[start:start + page_size]],
        "pagination": _pagination(page, page_size, len(deployments)),
    }


@router.get("/instruments/search")
async def instrument_search(request: Request, account_id: int, q: str = Query(min_length=1, max_length=64),
                            limit: int = Query(12, ge=1, le=30), include_options: bool = False,
                            include_futures: bool = False,
                            user: User = Depends(require_user)):
    """Find cash instruments and optionally listed derivatives in the selected broker's symbol format."""
    if not owns(user, await store.get_account(account_id)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such broker account")
    service = _runner(request).service(account_id)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Broker account not available")
    broker = broker_or_503(service)
    async with broker_errors():
        instruments = await broker.get_instruments("NSE")
    cash = search_instruments(instruments, q, limit)
    options = []
    if include_options:
        try:
            catalogue = await broker.get_option_catalogue()
        except (OrderError, RuntimeError) as error:
            log.warning("Option suggestions unavailable for account %s: %s", account_id, error)
        else:
            options = await asyncio.to_thread(search_option_instruments, catalogue, q, datetime.now(IST).date(), limit)
    futures = []
    if include_futures:
        try:
            instruments = await broker.get_future_instruments()
        except (OrderError, RuntimeError) as error:
            log.warning("Futures suggestions unavailable for account %s: %s", account_id, error)
        else:
            futures = search_future_instruments(instruments, q, limit)
    query = q.strip().casefold()
    exact = next((item for item in futures + options
                  if query in (item.symbol.casefold(), item.symbol.partition(":")[2].casefold())), None)
    if exact:
        results = [exact, *(item for item in cash + futures + options if item != exact)]
    else:
        # Keep both derivative types visible for broad searches such as "NIFTY".
        if options and futures:
            futures = futures[:max(1, limit // 4, limit - len(cash) - len(options))]
        derivatives = futures + options
        cash_count = min(len(cash), max(limit // 2, limit - len(derivatives)))
        results = cash[:cash_count] + derivatives + cash[cash_count:]
    return [item.__dict__ for item in results[:limit]]


@router.get("/catalog/{key}")
async def get_catalog(request: Request, key: str, user: User = Depends(require_user)):
    runner = _runner(request)
    return _catalog_entry(runner, _deployment(runner, key))


@router.get("/option-expiries")
async def option_expiries(request: Request, account_id: int, symbol: str = Query(min_length=1, max_length=64),
                          as_of: date | None = None,
                          user: User = Depends(require_user)) -> list[date]:
    """Listed expiries with both legs, plus NIFTY archive coverage from an optional historical date."""
    if not owns(user, await store.get_account(account_id)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such broker account")
    service = _runner(request).service(account_id)
    underlying = symbol.strip()
    archived = set()
    if as_of is not None and underlying in ("NSE:NIFTY50-INDEX", "NSE:NIFTY 50"):
        try:
            archived = await asyncio.to_thread(archived_option_expiries, as_of)
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"Could not read archived NIFTY expiries: {exc}") from exc
    if archived and (service is None or not service.connected):
        return sorted(archived)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Broker account not available")
    broker = broker_or_503(service)
    async with broker_errors():
        try:
            contracts = await broker.get_option_contracts(underlying)
        except OrderError:
            if archived:
                return sorted(archived)
            raise
    calls = {c.expiry for c in contracts if c.kind == "CE"}
    puts = {c.expiry for c in contracts if c.kind == "PE"}
    return sorted(expiry for expiry in (calls & puts) | archived if as_of is None or expiry >= as_of)


@router.get("/catalog/{key}/performance")
async def performance(request: Request, key: str, account_id: int, symbol: str = Query(min_length=1),
                      timeframe: str = Query(), start: date | None = None, end: date | None = None,
                      capital: float = Query(DEFAULT_CAPITAL, gt=0),
                      size_pct: float = Query(DEFAULT_SIZE_PCT, gt=0, le=100, description="Order size, % of equity"),
                      size_mode: Literal["pct", "fixed"] | None = Query(
                          None, description="pct: size_pct of equity; fixed: `quantity` units (default: the strategy's)"),
                      quantity: int | None = Query(None, gt=0, description="Units per entry when size_mode=fixed"),
                      option_expiry: date | None = None,
                      option_lots: int | None = Query(None, gt=0),
                      take_profit_points: Annotated[TakeProfitPoints | None, Query()] = None,
                      ema_length: Annotated[EmaLength | None, Query()] = None,
                      daily_profit_points: Annotated[DailyProfitPoints | None, Query()] = None,
                      daily_trade_cap: Annotated[DailyTradeCap | None, Query()] = None,
                      reference_price: Annotated[ReferencePrice | None, Query()] = None,
                      backtest_reference: BacktestReference | None = None,
                      user: User = Depends(require_user)):
    """Strategy tester: backtest on one timeframe over a date range (default: the last year) of
    the account's broker history. Entries use a fixed `quantity` or `size_pct` of equity
    (`size_mode`; by default the deployment's fixed tester quantity, if it has one). Summary for all / long / short trades, every simulated trade with
    its run-up and drawdown, and buy & hold for comparison. Cached for the IST day."""
    run = await _backtest(request, user, key, account_id, symbol, timeframe, start, end, capital, size_pct,
                          size_mode, quantity, option_expiry, option_lots, take_profit_points, ema_length,
                          daily_profit_points, daily_trade_cap, reference_price=reference_price,
                          backtest_reference=backtest_reference)
    return run.report(gross_only=run.show_gross)


@router.get("/catalog/{key}/performance/matrix")
async def performance_matrix(request: Request, key: str, account_id: int, symbol: str = Query(min_length=1),
                             start: date | None = None, end: date | None = None,
                             capital: float = Query(DEFAULT_CAPITAL, gt=0),
                             size_pct: float = Query(DEFAULT_SIZE_PCT, gt=0, le=100),
                             size_mode: Literal["pct", "fixed"] | None = None,
                             quantity: int | None = Query(None, gt=0),
                             option_expiry: date | None = None,
                             option_lots: int | None = Query(None, gt=0),
                             take_profit_points: Annotated[TakeProfitPoints | None, Query()] = None,
                             ema_length: Annotated[EmaLength | None, Query()] = None,
                             daily_profit_points: Annotated[DailyProfitPoints | None, Query()] = None,
                             daily_trade_cap: Annotated[DailyTradeCap | None, Query()] = None,
                             reference_price: Annotated[ReferencePrice | None, Query()] = None,
                             backtest_reference: BacktestReference | None = None,
                             user: User = Depends(require_user)):
    """The same range on every timeframe the strategy supports: summaries only."""
    dep = _backtest_deployment(_runner(request), key)
    out = {}
    unavailable: dict[str, str] = {}
    for tf in dep.tester_timeframes:
        try:
            run = await _backtest(request, user, key, account_id, symbol, tf, start, end, capital, size_pct,
                                  size_mode, quantity, option_expiry, option_lots, take_profit_points, ema_length,
                                  daily_profit_points, daily_trade_cap, reference_price=reference_price,
                                  backtest_reference=backtest_reference)
        except HTTPException as exc:
            if not isinstance(exc.__cause__, BacktestCoverageError):
                raise
            unavailable[tf] = exc.detail
            continue
        symbol = run.symbol
        out[tf] = run.report(gross_only=run.show_gross)["summary"]["all"]
    if not out and unavailable:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, next(iter(unavailable.values())))
    return {"symbol": symbol.strip(), "timeframes": out, **({"unavailable": unavailable} if unavailable else {})}


@router.post("", status_code=status.HTTP_201_CREATED)
async def add_instance(request: Request, body: InstanceCreate, user: User = Depends(require_user)):
    """Run a code-defined deployment on one of your broker accounts, symbol and timeframe.
    Starts stopped."""
    runner = _runner(request)
    account = await store.get_account(body.account_id)
    if not owns(user, account):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such broker account")
    if body.deployment_key == MANUAL_TRADING_KEY:
        raise HTTPException(422, "Prepare this contract from Manual Trading")
    if body.deployment_key in SIDES or body.deployment_key == OPTIONS_ARM_KEY:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Add these legs using Auto CE + PE")
    if body.deployment_key == HEDGE_KEY:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The opening strategies manage this hedge instance automatically")
    symbol = body.symbol.strip()
    _check_timeframe(runner, body.deployment_key, body.timeframe)
    dep = runner.deployments[body.deployment_key]
    if dep.strategy.paper_only and account.broker != "paper":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This strategy requires a paper account")
    if dep.key == NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY and account.broker not in dep.strategy.required_execution_brokers:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This strategy requires an Arrow or FYERS account")
    warning = await _check_symbol(runner, body.account_id, symbol, body.deployment_key)

    existing = await _conflict(body.account_id, body.deployment_key, symbol, body.timeframe)
    if existing is not None and existing.status != "archived":
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"{body.deployment_key} already runs on {symbol} {body.timeframe} (#{existing.id})")
    overrides = body.parameter_overrides()
    saved = existing.params if existing else None
    configured = _with_parameters(dep, overrides, saved)
    current = dep.editable_parameters | (saved or {})
    if (existing is not None and any(current[key] != value for key, value in overrides.items())
            and await runner.has_unsettled_execution(existing)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Settle this strategy's positions and orders before changing its parameters")
    sizing = _sizing(body, None, dep.settings(), dep, timeframe=body.timeframe)
    async with db.session() as s, s.begin():
        if existing is not None:  # bring the archived one back, with its history
            row = await s.get(StrategyInstance, existing.id)
            row.status, row.last_error = "stopped", None
            if overrides:
                row.params = configured.params.model_dump(mode="json")
            for k, v in sizing.items():
                setattr(row, k, v)
        else:
            row = StrategyInstance(account_id=body.account_id, deployment_key=dep.key, symbol=symbol,
                                   timeframe=body.timeframe, status="stopped", **configured.settings(), **sizing)
            s.add(row)
    return _instance_dict(row, runner) | {"warning": warning}


@router.post("/opening-option-pair", status_code=status.HTTP_201_CREATED)
async def arm_opening_option_pair(request: Request, body: OpeningOptionPairCreate,
                                 user: User = Depends(require_user)):
    account = await store.get_account(body.account_id)
    if not owns(user, account):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such broker account")
    if account.broker not in OPENING_EXECUTION_BROKERS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Auto CE + PE requires a FYERS or Arrow account")
    runner = _runner(request)
    _deployment(runner, body.deployment_key)
    if body.deployment_key == OPTIONS_ARM_KEY:
        row = await _arm_green_options(runner, body)
        return {"strategies": [_instance_dict(row, runner)]}
    if body.deployment_key != AUTO_OPTION_PAIR_KEY:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This strategy has no auto option pair")
    if body.timeframe is not None:
        _check_timeframe(runner, body.deployment_key, body.timeframe)
    lots = {side: count for side, count in (("CE", body.ce_lots), ("PE", body.pe_lots)) if count is not None}
    quantities = {side: getattr(body, field) for side, field in (("CE", "ce_quantity"), ("PE", "pe_quantity"))
                  if field in body.model_fields_set}
    if lots.keys() & quantities.keys():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Set either lots or units per leg")
    try:
        rows = await runner.opening_options.arm_pair(body.account_id, lots, quantities, body.deployment_key, body.timeframe)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    return {"strategies": [_instance_dict(row, runner) for row in rows]}


async def _arm_green_options(runner: StrategyRunner, body: OpeningOptionPairCreate) -> StrategyInstance:
    dep = _deployment(runner, OPTIONS_ARM_KEY)
    timeframe = body.timeframe or dep.timeframe
    _check_timeframe(runner, dep.key, timeframe)
    symbol = dep.symbol
    assert symbol is not None
    service = runner.service(body.account_id)
    if service is None or service.name not in EXECUTION_BROKERS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This arm requires a FYERS or Arrow account")
    broker = broker_or_503(service)
    async with runner.opening_options.locks[body.account_id]:
        instance = await _conflict(body.account_id, dep.key, symbol, timeframe)
        if instance is not None and instance.id in runner.running:
            raise HTTPException(status.HTTP_409_CONFLICT, "This option strategy is already armed on the account")
        async with broker_errors():
            chain = await broker.get_option_contracts(symbol)
        today = datetime.now(IST).date()
        expiry = min((c.expiry for c in chain if c.expiry >= today), default=None)
        units = {}
        for side in ("ce", "pe"):
            quantity, lots = getattr(body, f"{side}_quantity"), getattr(body, f"{side}_lots")
            sizes = {c.lot for c in chain if c.expiry == expiry and c.kind == side.upper()}
            if len(sizes) != 1 or not next(iter(sizes)):
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Cannot verify the {side.upper()} lot size")
            lot = sizes.pop()
            if quantity is not None and lots is not None:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Set either lots or units per leg")
            if quantity is None and lots is not None:
                quantity = lots * lot
            if quantity is not None and (quantity > MAX_UNITS or quantity % lot):
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    f"{side.upper()} units must be a multiple of {lot} and at most {MAX_UNITS}")
            units[side] = quantity
        async with db.session() as session, session.begin():
            if instance is None:
                row = StrategyInstance(account_id=body.account_id, deployment_key=dep.key, symbol=symbol,
                                       timeframe=timeframe, status="stopped", **dep.settings())
                session.add(row)
            else:
                row = await session.get(StrategyInstance, instance.id)
                row.status, row.last_error = "stopped", None
            row.strategy_state = {**(row.strategy_state or {}), "option_arm_units": units}
            await session.flush()
        try:
            await runner.start(row.id, manual_start=True)
        except (StrategyError, ValueError, OrderError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        async with db.session() as session:
            return await session.get(StrategyInstance, row.id)


@router.post("/stop-all")
async def stop_all(request: Request, user: User = Depends(require_user)):
    """Kill switch: stop every running strategy on your accounts. Open orders are left as they are."""
    return {"stopped": await _runner(request).opening_options.stop_all(set(await store.account_ids(user.id)))}


@router.get("/{instance_id}")
async def get_instance(request: Request, instance_id: int, user: User = Depends(require_user)):
    return _instance_dict(await _get(instance_id, user), _runner(request))


@router.get("/{instance_id}/bbo")
async def second_candle_bbo(
    request: Request, response: Response, instance_id: int, user: User = Depends(require_user),
):
    """Inspect NIFTY range-breakout preselection and cached streaming books."""
    row = await _get(instance_id, user)
    if row.deployment_key not in {"nifty-second-candle-breakout-options", "nifty-0922-range-breakout-options"}:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No BBO diagnostics for this strategy")

    runner = _runner(request)
    live = runner.running.get(row.id)
    strategy = live.strategy if live is not None else None
    reference_high = getattr(strategy, "reference_high", None)
    reference_low = getattr(strategy, "reference_low", None)
    reference_ready = reference_high is not None and reference_low is not None
    entry_armed = getattr(strategy, "entry_armed", reference_ready)
    service = runner.service(row.account_id)
    broker = service.broker if service is not None else None
    legs: dict[str, dict | None] = {"CE": None, "PE": None}
    if live is not None:
        selected = getattr(getattr(strategy, "ctx", None), "selected_entry_symbols", None)
        symbols = ({live.symbol} if row.deployment_key == "nifty-0922-range-breakout-options"
                   and option_side(live.symbol) else live.preselected_option_symbols)
        if selected is not None:
            symbols = symbols & selected
        for symbol in sorted(symbols):
            kind = option_side(symbol)
            if kind not in legs:
                continue
            depth = await broker.get_stream_depth(symbol) if broker is not None else None
            legs[kind] = {
                "symbol": symbol,
                "subscription_requested": True,
                "has_two_sided_bbo": depth is not None and 0 < depth.bid <= depth.ask,
                "bid": depth.bid if depth is not None else None,
                "ask": depth.ask if depth is not None else None,
                "age_ms": depth.age_ms if depth is not None else None,
                "source": (depth.source or "stream") if depth is not None else None,
            }

    response.headers["Cache-Control"] = "no-store"
    return {
        "instance_id": row.id,
        "account_id": row.account_id,
        "deployment_key": row.deployment_key,
        "symbol": row.symbol,
        "status": row.status,
        "runtime_active": live is not None,
        "observed_at": datetime.now(IST),
        "session_day": getattr(strategy, "day", None),
        "reference_high": reference_high,
        "reference_low": reference_low,
        "long_armed": entry_armed if strategy is not None else None,
        "short_armed": entry_armed and getattr(strategy, "allow_short_entries", True) if strategy is not None else None,
        "last_price": live.last_price if live is not None else None,
        "position": live.position if live is not None else None,
        "order_pending": bool(live.pending_order_ids or live.unknown_submission_ids) if live is not None else None,
        "external_long_options": runner._external_nifty_longs.get(row.id, {}) if live is not None else {},
        "legs": legs,
    }


@router.patch("/{instance_id}")
async def update_instance(request: Request, instance_id: int, body: InstanceUpdate,
                          user: User = Depends(require_user)):
    """Change an instance's symbol, timeframe and/or position sizing.

    Symbol/timeframe changes still require a stopped strategy. Sizing changes are applied to a
    running strategy under its order lock, so only orders submitted after this request use the
    new size; existing positions, orders and signal history are never rewritten.
    """
    runner = _runner(request)
    row = await _get(instance_id, user)
    if row.deployment_key == MANUAL_TRADING_KEY:
        raise HTTPException(422, "Configure this contract from Manual Trading")
    if row.deployment_key == HEDGE_KEY:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The opening strategies manage this hedge instance automatically")
    if row.deployment_key == OPTIONS_ARM_KEY:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Use the CE + PE arm panel to configure per-leg units")
    if row.deployment_key in SIDES:
        if body.symbol is not None or body.timeframe is not None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                "Use the auto pair form to configure this leg's instrument and timeframe")
        async with runner.opening_options.locks[row.account_id]:
            return await _update_instance(runner, await _get(instance_id, user), body)
    if body.opening_lots is not None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Opening lots apply to the auto option legs")
    if body.parameter_overrides():
        async with runner.instance_start_lock(instance_id):
            return await _update_instance(runner, await _get(instance_id, user), body)
    return await _update_instance(runner, row, body)


async def _update_instance(runner: StrategyRunner, row: StrategyInstance, body: InstanceUpdate) -> dict:
    instance_id = row.id
    live = runner.running.get(instance_id)
    target_changed = (("symbol" in body.model_fields_set and body.symbol and body.symbol.strip() != row.symbol)
                      or ("timeframe" in body.model_fields_set and body.timeframe != row.timeframe))
    if runner.strategy_active(row) and target_changed:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Stop the strategy before changing its symbol or timeframe")
    if row.status in HIDDEN:
        raise HTTPException(status.HTTP_409_CONFLICT, f"This instance is {row.status}")
    symbol = (body.symbol or row.symbol).strip()
    timeframe = body.timeframe or row.timeframe
    _check_timeframe(runner, row.deployment_key, timeframe)
    dep = runner.deployments[row.deployment_key]
    overrides = body.parameter_overrides()
    configured = _with_parameters(dep, overrides, row.params)
    current = dep.editable_parameters | (row.params or {})
    parameters_changed = any(current[key] != value for key, value in overrides.items())
    if parameters_changed and (runner.strategy_active(row) or await runner.has_unsettled_execution(row)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Stop the strategy and settle its positions and orders before changing its parameters")
    if (
        dep.strategy.track_primary_entry_fill and symbol != row.symbol
        and await runner.has_unsettled_execution(row)
    ):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Close the current contract's positions and finish its orders before switching contracts",
        )
    warning = (
        await _check_symbol(runner, row.account_id, symbol, row.deployment_key)
        if symbol != row.symbol else None
    )
    other = await _conflict(
        row.account_id, row.deployment_key, symbol, timeframe, exclude_id=instance_id, launch_key=row.launch_key,
    )
    if other is not None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Instance #{other.id} ({other.status}) already uses {symbol} {timeframe}")
    sizing = _sizing(body, row, {"max_order_qty": row.max_order_qty, "max_position": row.max_position},
                     dep, timeframe=timeframe)
    if body.opening_lots is not None:
        if body.fixed_quantity is not None or body.capital_per_trade is not None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Set either lots or units per trade")
        try:
            sizing = opening_lot_settings(row, body.opening_lots, live.lot_size if live else 0)
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    elif row.deployment_key in SIDES and "fixed_quantity" in body.model_fields_set:
        try:
            sizing = opening_quantity_settings(row, body.fixed_quantity, live.lot_size if live else 0)
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    default_to_lot = bool(dep and dep.strategy.default_instrument_lot)
    lot_size = (live.lot_size if live and live.lot_size > 1 else
                row.quantity if dep and not dep.strategy.capital_sizing and not default_to_lot else 1)
    if sizing["size_mode"] == "fixed":
        total = sizing["fixed_quantity"] or (lot_size if default_to_lot else row.quantity)
        if total % lot_size:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"Quantity must be a whole number of {lot_size}-unit lots")
    if row.deployment_key not in SIDES:
        await _check_available_capital(row, sizing, runner, dep)

    # Serialize a live edit with order submission. Once the database commit completes, the
    # same values are copied into the runner's execution config before its lock is released.
    if live is not None:
        await live.lock.acquire()
    try:
        async with db.session() as s, s.begin():
            row = await s.get(StrategyInstance, instance_id)
            for k, v in sizing.items():
                setattr(row, k, v)
            if parameters_changed:
                row.params = configured.params.model_dump(mode="json")
            if target_changed and (row.symbol, row.timeframe) != (symbol, timeframe):
                # Its position history belongs to the old symbol: a different instrument now.
                row.symbol, row.timeframe, row.last_error = symbol, timeframe, None
                row.strategy_state = {}
        if live is not None:
            for k, v in sizing.items():
                setattr(live.config, k, v)
    finally:
        if live is not None:
            live.lock.release()
    return _instance_dict(row, runner) | {"warning": warning}


@router.delete("/{instance_id}")
async def archive_instance(request: Request, instance_id: int, user: User = Depends(require_user)):
    """Remove an instance from the list. Its signal history is kept; adding the same
    account, symbol and timeframe again brings it back."""
    runner = _runner(request)
    row = await _get(instance_id, user)
    if row.deployment_key in SIDES:
        try:
            await runner.opening_options.archive(row)
        except ValueError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        return _instance_dict(await _get(instance_id, user), runner)
    if instance_id in runner.running:
        raise HTTPException(status.HTTP_409_CONFLICT, "Stop the strategy before removing it")
    async with db.session() as s, s.begin():
        row = await s.get(StrategyInstance, instance_id)
        row.status = "archived"
    return _instance_dict(row, runner)


@router.post("/{instance_id}/start")
async def start_instance(request: Request, instance_id: int, user: User = Depends(require_user)):
    runner = _runner(request)
    row = await _get(instance_id, user)
    try:
        if row.deployment_key in SIDES:
            await runner.opening_options.set_armed(row, True)
        else:
            await runner.start(instance_id, manual_start=True)
    except (StrategyError, ValueError) as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    return _instance_dict(await _get(instance_id, user), runner)


@router.post("/{instance_id}/stop")
async def stop_instance(request: Request, instance_id: int, user: User = Depends(require_user)):
    runner = _runner(request)
    row = await _get(instance_id, user)
    if row.status not in HIDDEN:
        if row.deployment_key in SIDES:
            try:
                await runner.opening_options.set_armed(row, False)
            except ValueError as e:
                raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
        else:
            live = runner.running.get(row.id)
            if (live and ((row.deployment_key == OPTIONS_ARM_KEY and
                          (live.positions or live.pending_order_ids or live.unknown_submission_ids))
                         or (row.deployment_key == MANUAL_TRADING_KEY and live.strategy.busy))):
                raise HTTPException(status.HTTP_409_CONFLICT,
                                    "Wait for the protected option position and outstanding orders to close before stopping")
            await runner.stop(instance_id)
    return _instance_dict(await _get(instance_id, user), runner)


@router.get("/{instance_id}/signals")
async def list_signals(instance_id: int, limit: int = Query(default=100, ge=1, le=1000),
                       user: User = Depends(require_user)):
    await _get(instance_id, user)
    async with db.session() as s:
        rows = await s.scalars(
            select(StrategySignal).where(StrategySignal.instance_id == instance_id)
            .order_by(StrategySignal.id.desc()).limit(limit)
        )
        return [signal_dict(r) for r in rows]


@router.get("/{instance_id}/latency", response_model=LatencySummary)
async def latency_summary(instance_id: int,
                          limit: int = Query(default=100, ge=1, le=1000),
                          user: User = Depends(require_user)):
    """Execution latency percentiles from local monotonic traces."""
    await _get(instance_id, user)
    async with db.session() as s:
        rows = list(await s.scalars(
            select(StrategySignal).where(
                StrategySignal.instance_id == instance_id,
                StrategySignal.outcome == "placed",
            ).order_by(StrategySignal.id.desc()).limit(limit)
        ))

    stages = {
        "submit": "submit_started",
        "acknowledgement": "broker_response_received",
        "fill": "fill_received",
    }
    values = {
        name: [value for row in rows
               if (value := _signal_latency(dict(row.timings or {}), stage)) is not None]
        for name, stage in stages.items()
    }
    measured = sum(
        any(_signal_latency(dict(row.timings or {}), stage) is not None
            for stage in stages.values())
        for row in rows
    )
    dispatch = [value for row in rows
                if type(value := (row.timings or {}).get("tick_to_broker_dispatch_ms")) in (int, float)
                and 0 <= value < float("inf")]
    arrow_sdk = [value / 1_000_000 for row in rows
                 if (timings := row.timings or {}).get("submission_arrow_sdk_timing_origin") == "decision"
                 and type(value := timings.get("submission_signal_to_arrow_sdk_start_ns")) in (int, float)
                 and 0 <= value < float("inf")]
    return LatencySummary(
        window_signals=len(rows),
        measured_signals=measured,
        submit=_latency_metric(values["submit"]),
        tick_to_dispatch=DispatchLatencyMetric(
            **_latency_metric(dispatch).model_dump(),
            p99_ms=round(_percentile(dispatch, 0.99), 3) if dispatch else None,
        ),
        decision_to_arrow_sdk=DispatchLatencyMetric(
            **_latency_metric(arrow_sdk).model_dump(), p99_ms=round(_percentile(arrow_sdk, 0.99), 3),
        ) if arrow_sdk else None,
        arrow_sdk_within_1ms=sum(value <= 1 for value in arrow_sdk) if arrow_sdk else None,
        acknowledgement=_latency_metric(values["acknowledgement"]),
        fill=_latency_metric(values["fill"]),
    )
