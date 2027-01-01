"""The strategies this app runs. Edit this file to add, change or remove one.

Each Deployment is a strategy with its parameters, size, limits and mode. Which symbol and
timeframe it runs on is chosen in the app, where you can also add more instances of it (e.g.
the same breakout on NIFTY and BANKNIFTY). `symbol`, when present, is only a suggestion in the
deployment form; `timeframe` is its initial selection.

Changes take effect when the server restarts (with --reload, on save) and apply to every
instance; running instances come back stopped after a change. Removing a deployment here marks
its instances "removed" and keeps their signal history.

A running instance places real orders on its account's broker: there is no dry-run mode. To
try a strategy without real money, run it on a paper account.
"""

from dataclasses import replace

from app.strategies.builtin.ema5 import Ema5
from app.strategies.builtin.manual_trading import KEY as MANUAL_TRADING_KEY
from app.strategies.builtin.manual_trading import MAX_UNITS as MANUAL_MAX_UNITS
from app.strategies.builtin.manual_trading import ManualTrading
from app.strategies.builtin.nifty_0922_auto_options import Nifty0922AutoOptionBreakout
from app.strategies.builtin.nifty_adaptive_premium_reset_13l import (
    NiftyAdaptivePremiumReset13LStrategy,
)
from app.strategies.builtin.nifty_ema200_option_paper import NiftyVwapOptionArrow
from app.strategies.builtin.nifty_ema200_tp28 import NiftyEma200Tp28
from app.strategies.builtin.nifty_open_reference_futures import (
    EMA_PERIOD as OPEN_REFERENCE_EMA_PERIOD,
    REFERENCE_TIME as OPEN_REFERENCE_TIME,
    TARGET_POINTS as OPEN_REFERENCE_TARGET_POINTS,
    NiftyOpenReferenceFutures,
)
from app.strategies.builtin.nifty_open_reference_futures_tp50 import (
    TARGET_POINTS as OPEN_REFERENCE_TP50_TARGET_POINTS,
    NiftyOpenReferenceFuturesTP50,
)
from app.strategies.builtin.nifty_opening_ema_auto import NiftyAutoOpeningEmaLeg, NiftyAutoOpeningEmaLegTP50
from app.strategies.builtin.nifty_green_candle_option_arm import MAX_UNITS, OPTIONS_ARM_KEY, NiftyGreenCandleOptionArm
from app.strategies.builtin.nifty_red_candle_short import NiftyRedCandleShort
from app.strategies.opening_option_pairs import (
    LEG_KEYS, NIFTY_SPOT, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY,
    TP50_LEG_KEYS,
)
from app.strategies.opening_reference_hedges import HEDGE_KEY, ORDER_UNIT_LIMIT, OpeningReferenceHedges
from app.strategies.builtin.nifty_second_candle_itm_options import (
    NiftySecondCandleITMOptions,
)
from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
    NiftyTrailingReversalOptimizedITMOptionSeller,
)
from app.strategies.builtin.nifty_reference_breakout_launcher import (
    NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY, NiftyReferenceBreakoutLauncher,
)
from app.strategies.builtin.reference_line_breakout import REFERENCE_LINE_BREAKOUT_KEY, ReferenceLineBreakout
from app.strategies.deployment import Deployment

NIFTY_SECOND_CANDLE_BREAKOUT = Deployment(
    key="nifty-second-candle-breakout-options",
    label="NIFTY Second-Candle Breakout · 09:16/SL5/+80 Lock50/+190 Lock120/TP440 · 200+ ITM Shorts",
    strategy=NiftySecondCandleITMOptions,
    symbol="NSE:NIFTY50-INDEX",
    timeframe="1m",
    quantity=65,
    max_order_qty=1_800,
    max_position=1_800,
    # The platform ceiling allows repeated entries within the same minute.
    max_orders_per_day=100_000,
    backtest_initial_capital=500_000,
    backtest_fixed_quantity=65,
)


OPEN_REFERENCE_LABEL = f"{OPEN_REFERENCE_TIME:%H:%M} EMA({OPEN_REFERENCE_EMA_PERIOD}) Reference"
OPENING_EMA_LABEL = "NIFTY EMA 100 Crossover"
OPENING_CROSSOVER_ARM_LABEL = "NIFTY 09:16 Crossover Arm"

OPEN_REFERENCE = Deployment(
    key=OPEN_REFERENCE_KEY,
    label=f"{OPEN_REFERENCE_LABEL} · Long Only · TP {OPEN_REFERENCE_TARGET_POINTS}",
    strategy=NiftyOpenReferenceFutures,
    quantity=65,
    max_order_qty=1_800,
    max_position=1_800,
    max_orders_per_day=100_000,
)

OPEN_REFERENCE_TP50 = replace(
    OPEN_REFERENCE,
    key=OPEN_REFERENCE_TP50_KEY,
    label=f"{OPEN_REFERENCE_LABEL} · Long Only · TP {OPEN_REFERENCE_TP50_TARGET_POINTS}",
    strategy=NiftyOpenReferenceFuturesTP50,
)

NIFTY_RED_CANDLE_SHORT = Deployment(
    key="nifty-red-candle-short",
    label="NIFTY 09:25 Green-Candle Arm",
    strategy=NiftyRedCandleShort,
    symbol=NIFTY_SPOT,
    timeframe="1m",
    quantity=1,
    max_order_qty=1,
    max_position=1,
    max_orders_per_day=1_000,  # Above the possible number of orders in a one-minute session.
    backtest_fixed_quantity=65,
)

NIFTY_GREEN_OPTION_ARM = Deployment(
    key=OPTIONS_ARM_KEY,
    label="NIFTY 09:25 Green-Candle Arm · CE + PE",
    strategy=NiftyGreenCandleOptionArm,
    symbol=NIFTY_SPOT,
    quantity=1,
    max_order_qty=MAX_UNITS,
    max_position=MAX_UNITS,
    max_orders_per_day=1_000,
)

DEPLOYMENTS: list[Deployment] = [
    Deployment(
        key=MANUAL_TRADING_KEY, label="Manual Trading", strategy=ManualTrading, quantity=1,
        max_order_qty=MANUAL_MAX_UNITS, max_position=MANUAL_MAX_UNITS, max_orders_per_day=100_000,
    ),
    Deployment(
        key=HEDGE_KEY,
        label="NIFTY 09:16 Opening Reference Hedges",
        strategy=OpeningReferenceHedges,
        symbol=NIFTY_SPOT,
        quantity=1,
        max_order_qty=ORDER_UNIT_LIMIT,
        max_position=ORDER_UNIT_LIMIT,
        max_orders_per_day=100_000,
    ),
    OPEN_REFERENCE,
    # Keep the retired legs available for reconciliation and exits on existing positions.
    *[replace(OPEN_REFERENCE, key=key, strategy=NiftyAutoOpeningEmaLeg,
              label=f"{OPENING_EMA_LABEL} · Retired Pair 2 · {side}") for side, key in LEG_KEYS.items()],
    OPEN_REFERENCE_TP50,
    *[replace(OPEN_REFERENCE_TP50, key=key, strategy=NiftyAutoOpeningEmaLegTP50,
              label=f"{OPENING_CROSSOVER_ARM_LABEL} · {side}")
      for side, key in TP50_LEG_KEYS.items()],
    NIFTY_SECOND_CANDLE_BREAKOUT,
    NIFTY_RED_CANDLE_SHORT,
    NIFTY_GREEN_OPTION_ARM,
    replace(
        NIFTY_SECOND_CANDLE_BREAKOUT,
        key="nifty-0922-range-breakout-options",
        label="NIFTY 09:22 Auto Option Premium Breakout · Buy Only · SL5/+80 Lock50/+150 Lock100/TP440",
        strategy=Nifty0922AutoOptionBreakout,
        params=Nifty0922AutoOptionBreakout.Params(),
    ),
    Deployment(
        key="nifty-percentage-reversal-optimized-option-seller",
        label="NIFTY Adaptive Premium Reset Seller",
        strategy=NiftyTrailingReversalOptimizedITMOptionSeller,
        symbol="NSE:NIFTY50-INDEX",
        timeframe="5m",
        params=NiftyTrailingReversalOptimizedITMOptionSeller.Params(
            itm_points=900,
        ),
        quantity=65,
        # Keep the default at one NIFTY lot while allowing larger fixed-size deployments.
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100,
        backtest_initial_capital=1_000_000,
        backtest_fixed_quantity=65,
    ),
    # The experimental candidate reuses the adaptive seller's complete option execution path.
    # Its isolated class changes the initial NIFTY stop to 0.10%; sizing remains frontend-editable
    # in whole NIFTY lots, with the same limits as the source strategy.
    Deployment(
        key="nifty-adaptive-premium-reset-13l",
        label="13 L strategy",
        strategy=NiftyAdaptivePremiumReset13LStrategy,
        symbol="NSE:NIFTY50-INDEX",
        timeframe="5m",
        params=NiftyAdaptivePremiumReset13LStrategy.Params(
            itm_points=900,
        ),
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=200,
        backtest_initial_capital=1_000_000,
        backtest_fixed_quantity=65,
    ),
    Deployment(
        key="nifty-ema200-tp28",
        label="NIFTY EMA · Long Only · Intrabar TP",
        strategy=NiftyEma200Tp28,
        symbol=NIFTY_SPOT,
        quantity=1,
        max_orders_per_day=9_000,
        backtest_fixed_quantity=65,
        backtest_reference="ema",
        backtest_timeframes=(*NiftyEma200Tp28.timeframes, "10m", "15m", "30m", "60m"),
    ),
    Deployment(
        key="nifty-vwap-15m-options-arrow",
        label="NIFTY 15m VWAP · Long Only",
        strategy=NiftyVwapOptionArrow,
        symbol=NIFTY_SPOT,
        quantity=NiftyVwapOptionArrow.execution_lot,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=1_000,
        backtest_initial_capital=500_000,
        backtest_fixed_quantity=65,
        backtest_reference="vwap",
        backtest_references=("vwap",),
    ),
    Deployment(
        key="5-ema",
        label="5 EMA",
        strategy=Ema5,
        quantity=1,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100_000,
    ),
    Deployment(
        key=REFERENCE_LINE_BREAKOUT_KEY,
        label="Reference Line Breakout",
        strategy=ReferenceLineBreakout,
        quantity=1,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100,
    ),
    Deployment(
        key=NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY,
        label="NIFTY Reference Breakout Launcher",
        strategy=NiftyReferenceBreakoutLauncher,
        symbol=NIFTY_SPOT,
        quantity=1,
        max_order_qty=1_800,
        max_position=1_800,
    ),
]
