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

from app.strategies.builtin.intraday_breakout import IntradayBreakout
from app.strategies.builtin.intraday_breakout_options import IntradayBreakoutOptions
from app.strategies.builtin.nifty_0922_auto_options import Nifty0922AutoOptionBreakout
from app.strategies.builtin.nifty_1100_ce_pe_breakout import Nifty1100CEPEBreakout
from app.strategies.builtin.nifty_adaptive_premium_reset_13l import (
    NiftyAdaptivePremiumReset13LStrategy,
)
from app.strategies.builtin.nifty_immediate_100_reversal_atm_options import NiftyImmediate100ReversalATMOptions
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
from app.strategies.opening_option_pairs import (
    LEG_KEYS, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, PREVIOUS_BODY_KEY, PREVIOUS_BODY_LEG_KEYS, TP50_LEG_KEYS,
)
from app.strategies.opening_reference_hedges import HEDGE_KEY, ORDER_UNIT_LIMIT, OpeningReferenceHedges
from app.strategies.builtin.nifty_opening_close_reversal_atm_options import (
    NIFTY_SPOT,
    NiftyOpeningCloseReversalATMOptions,
)
from app.strategies.builtin.nifty_previous_candle_reversal_atm_options import (
    NiftyPreviousCandleReversalATMOptions,
)
from app.strategies.builtin.nifty_second_candle_itm_options import (
    NiftySecondCandleITMOptions,
)
from app.strategies.builtin.nifty_trailing_reversal_hedged_futures import (
    NiftyTrailingReversalHedgedFutures,
    NiftyTrailingReversalOptimizedHedgedFutures,
)
from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
    NiftyTrailingReversalOptimizedITMOptionSeller,
)
from app.strategies.builtin.previous_body_breakout import (
    PREVIOUS_BODY_SINGLE_OPTION_KEY, PreviousBodyBreakout, PreviousBodyBreakoutOptionLeg,
    PreviousBodyBreakoutSingleOption,
)
from app.strategies.builtin.smart_money_concepts_options import InternalChoch3RCalls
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
OPENING_CROSSOVER_ARM_LABEL = "NIFTY 09:22 Crossover Arm"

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

PREVIOUS_BODY_BREAKOUT = Deployment(
    key=PREVIOUS_BODY_KEY,
    label="Previous Body Breakout | Two-Way Stop Reversal",
    strategy=PreviousBodyBreakout,
    quantity=1,
    max_order_qty=3_600,
    max_position=1_800,
    max_orders_per_day=100_000,
    backtest_fixed_quantity=1,
)

DEPLOYMENTS: list[Deployment] = [
    PREVIOUS_BODY_BREAKOUT,
    replace(PREVIOUS_BODY_BREAKOUT, key=PREVIOUS_BODY_SINGLE_OPTION_KEY, strategy=PreviousBodyBreakoutSingleOption,
            label="Previous Body Breakout · Single Option"),
    *[replace(PREVIOUS_BODY_BREAKOUT, key=key, strategy=PreviousBodyBreakoutOptionLeg,
              symbol=NIFTY_SPOT, quantity=65, label=f"Previous Body Breakout · Auto {side}")
      for side, key in PREVIOUS_BODY_LEG_KEYS.items()],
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
    Deployment(
        key="nifty-1100-ce-pe-breakout",
        label="NIFTY 11:00 CE/PE Breakout",
        strategy=Nifty1100CEPEBreakout,
        symbol=NIFTY_SPOT,
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=200,
    ),
    Deployment(
        key="nifty-opening-close-reversal-atm-options",
        label="NIFTY Opening-Close Reversal · ATM Options",
        strategy=NiftyOpeningCloseReversalATMOptions,
        symbol=NIFTY_SPOT,
        timeframe="1m",
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        # Platform ceiling only. The signal has no daily trade cap, and the paper feed
        # cannot approach this many orders within one session at its normal cadence.
        max_orders_per_day=100_000,
        backtest_fixed_quantity=65,
    ),
    Deployment(
        key="nifty-immediate-100-reversal-atm-options",
        label="NIFTY Opening-Close Reversal · Immediate ±100 · ATM Options",
        strategy=NiftyImmediate100ReversalATMOptions,
        symbol=NIFTY_SPOT,
        timeframe="1m",
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100_000,
        backtest_fixed_quantity=65,
    ),
    Deployment(
        key="nifty-previous-candle-reversal-atm-options",
        label="NIFTY Previous-Candle Reversal · ATM Options",
        strategy=NiftyPreviousCandleReversalATMOptions,
        symbol="NSE:NIFTY50-INDEX",
        timeframe="1m",
        params=NiftyPreviousCandleReversalATMOptions.Params(
            max_quote_age_ms=250,
            max_spread_pct=2,
            max_close_seconds=5,
        ),
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=1_000,
        backtest_fixed_quantity=65,
    ),
    NIFTY_SECOND_CANDLE_BREAKOUT,
    replace(
        NIFTY_SECOND_CANDLE_BREAKOUT,
        key="nifty-0922-range-breakout-options",
        label="NIFTY 09:22 Auto Option Premium Breakout · Buy Only · SL5/+80 Lock50/+150 Lock100/TP440",
        strategy=Nifty0922AutoOptionBreakout,
        params=Nifty0922AutoOptionBreakout.Params(),
    ),
    # Hedged current-month futures: buy the 500-point OTM option before opening/reversing the
    # future, so the broker can apply the lower hedged margin. Update the future at monthly roll.
    Deployment(
        key="nifty-percentage-reversal",
        label="NIFTY Percentage Trailing Reversal · Hedged Current-Month Futures",
        strategy=NiftyTrailingReversalHedgedFutures,
        symbol="NSE:NIFTY26NOVFUT",
        timeframe="5m",
        params=NiftyTrailingReversalHedgedFutures.Params(hedge_points=500),
        quantity=65,
        # Capital sizing may target up to 1,800 units. A net reversal order can be twice the
        # position size because it closes the old side and opens the new side in one order.
        max_order_qty=10_000,
        max_position=1_800,
        max_orders_per_day=100,
        backtest_initial_capital=1_000_000,
    ),
    # Same current-month future execution with the optimized 0.4% initial protective stop.
    Deployment(
        key="nifty-percentage-reversal-optimized",
        label="NIFTY Percentage Trailing Reversal · Hedged Current-Month Futures · Optimized",
        strategy=NiftyTrailingReversalOptimizedHedgedFutures,
        symbol="NSE:NIFTY26NOVFUT",
        timeframe="5m",
        params=NiftyTrailingReversalOptimizedHedgedFutures.Params(hedge_points=500),
        quantity=65,
        max_order_qty=10_000,
        max_position=1_800,
        max_orders_per_day=100,
        backtest_initial_capital=1_000_000,
    ),
    # Same optimized NIFTY trigger engine, but the execution leg is one current-week option
    # short. It is separate from the futures deployment so existing live instances are not
    # silently converted to a materially different instrument.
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
    # Intraday breakout (ported from the TradingView script). By default an instance trades one
    # futures lot (65); users can pick another fixed quantity or capital per trade in the app,
    # up to 5,000 units per order and 1,800 units per position (room for capital sizing on stocks,
    # e.g. ₹5L of
    # a ₹100 share). Strategy Tester sizes entries from its own capital / order-size settings.
    # The user chooses the instrument and timeframe for each instance in the app.
    # 8 trades/day = up to 16 orders plus square-off, so the order cap is 20.
    Deployment(
        key="nifty-1m-breakout",
        label="Intraday Breakout",
        strategy=IntradayBreakout,
        timeframe="5m",
        params=IntradayBreakout.Params(
            lookback=5, max_width=0.4, avg_days=14,
            stop_k=0.25, trail_k=0.40, max_trades_per_day=8,
            entries_from="10:30", entries_until="14:45", square_off="15:15",
        ),
        quantity=65,
        max_order_qty=5_000,
        max_position=1_800,
        max_orders_per_day=20,
    ),
    # The same breakout signals on the NIFTY 50 index, traded with options 300 points in the
    # money: a CE on a long signal, a PE on a short one, sold when the index trade exits. Sized in
    # option lots (65 units = 1 NIFTY lot), up to the shared 1,800-unit position ceiling.
    Deployment(
        key="nifty-options-breakout",
        label="Intraday Breakout · NIFTY options",
        strategy=IntradayBreakoutOptions,
        symbol="NSE:NIFTY50-INDEX",
        timeframe="5m",
        params=IntradayBreakoutOptions.Params(
            lookback=5, max_width=0.4, avg_days=14,
            stop_k=0.25, trail_k=0.40, max_trades_per_day=8,
            entries_from="10:30", entries_until="14:45", square_off="15:15",
            itm_points=300,
        ),
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=20,
        backtest_fixed_quantity=65,  # one lot, like live (the tester trades index points)
    ),
    Deployment(
        key="smart-money-concepts",
        label="Internal CHoCH 25% 3R · 500 ITM Calls",
        strategy=InternalChoch3RCalls,
        symbol="NSE:NIFTY50-INDEX",
        timeframe="5m",
        params=InternalChoch3RCalls.Params(itm_points=500),
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100,
        backtest_initial_capital=200_000,
        backtest_fixed_quantity=65,
    ),
]
