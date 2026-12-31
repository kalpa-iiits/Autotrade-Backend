import re
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.strategies.base import TIMEFRAMES, Strategy

KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
TakeProfitPoints = Annotated[float, Field(ge=0.01, allow_inf_nan=False)]
EmaLength = Annotated[int, Field(ge=2, le=4500)]
DailyProfitPoints = Annotated[float, Field(ge=0, allow_inf_nan=False)]
DailyTradeCap = Annotated[int, Field(ge=0)]
ReferencePrice = Annotated[float, Field(gt=0, allow_inf_nan=False)]
BacktestReference = Literal["ema", "vwap"]
EDITABLE_PARAMETERS = ("take_profit_points", "ema_length", "daily_profit_points", "daily_trade_cap", "reference_price")


@dataclass(frozen=True)
class Deployment:
    """A strategy with its parameters, size, limits and mode, declared in code
    (app/strategies/deployments.py). The app runs it as one or more *instances*, each on its own
    symbol and timeframe, chosen in the app.

    `key` identifies it in the database across restarts: keep it stable. `symbol` is an optional
    suggestion for new instances and `timeframe` is the initial selection; after creation the
    app owns both and any editable strategy parameters. Changes to execution settings declared
    in code take effect at startup and stop affected running instances.
    """

    key: str
    strategy: type[Strategy]
    quantity: int  # default size of buy()/sell()
    symbol: str | None = None  # optional suggestion for a new instance
    params: BaseModel | dict = field(default_factory=dict)
    max_order_qty: int | None = None  # default: quantity
    max_position: int | None = None  # absolute net quantity; default: quantity
    max_orders_per_day: int = 20
    label: str | None = None
    timeframe: str | None = None  # default for the first instance; None = strategy's default
    # Optional Strategy Tester settings for ports whose source has fixed backtest properties.
    # They do not affect live trading.
    backtest_initial_capital: float | None = None
    backtest_fixed_quantity: int | None = None
    backtest_reference: BacktestReference | None = None
    backtest_references: tuple[BacktestReference, ...] = ("ema", "vwap")
    backtest_timeframes: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not KEY_PATTERN.match(self.key):
            raise ValueError(f"Deployment key {self.key!r}: use lowercase letters, digits, _ or -")
        if not (isinstance(self.strategy, type) and issubclass(self.strategy, Strategy)):
            raise TypeError(f"{self.key}: strategy must be a Strategy subclass")
        for name in ("quantity", "max_order_qty", "max_position", "max_orders_per_day"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{self.key}: {name} must be positive")
        if self.backtest_initial_capital is not None and self.backtest_initial_capital <= 0:
            raise ValueError(f"{self.key}: backtest_initial_capital must be positive")
        if self.backtest_fixed_quantity is not None and self.backtest_fixed_quantity <= 0:
            raise ValueError(f"{self.key}: backtest_fixed_quantity must be positive")
        # Validate params against the strategy's Params model (dicts are converted).
        params = self.params
        if isinstance(params, dict):
            params = self.strategy.Params(**params)
        elif not isinstance(params, self.strategy.Params):
            raise TypeError(f"{self.key}: params must be {self.strategy.__name__}.Params or a dict")
        object.__setattr__(self, "params", params)
        timeframe = self.timeframe or self.strategy.default_timeframe
        self.check_timeframe(timeframe)
        object.__setattr__(self, "timeframe", timeframe)

    def check_timeframe(self, timeframe: str) -> None:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Unknown timeframe {timeframe!r}; use one of {', '.join(TIMEFRAMES)}")
        if timeframe not in self.strategy.timeframes:
            raise ValueError(
                f"{self.strategy.name} supports {', '.join(self.strategy.timeframes)}, not {timeframe}"
            )

    @property
    def tester_timeframes(self) -> tuple[str, ...]:
        return self.backtest_timeframes or self.strategy.timeframes

    def check_backtest_timeframe(self, timeframe: str) -> None:
        if timeframe not in self.tester_timeframes:
            raise ValueError(f"Choose one of the tester timeframes: {', '.join(self.tester_timeframes)}")

    @property
    def editable_parameters(self) -> dict[str, int | float | None]:
        return self.params.model_dump(include=set(EDITABLE_PARAMETERS))

    def params_with_overrides(self, values: dict) -> BaseModel:
        overrides = {key: values[key] for key in self.editable_parameters if key in values}
        if not overrides:
            return self.params
        return self.strategy.Params.model_validate(self.params.model_dump() | overrides)

    def settings(self) -> dict:
        """Fields copied from code onto every instance of this deployment at startup.
        (Symbol and timeframe are not among them: the app owns those.)"""
        return {
            "strategy": self.strategy.name,
            "label": self.label or self.key,
            "params": self.params.model_dump(mode="json"),
            "quantity": self.quantity,
            "max_order_qty": self.max_order_qty or self.quantity,
            "max_position": self.max_position or self.quantity,
            "max_orders_per_day": self.max_orders_per_day,
        }
