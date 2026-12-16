"""50-point target variants of the opening-reference strategies."""

from app.strategies.builtin.nifty_open_reference_futures import (
    EMA_PERIOD,
    NiftyOpenReferenceFutures,
    NiftyPreopenOptionReference,
)

TARGET_POINTS = 50


class NiftyOpenReferenceFuturesTP50(NiftyOpenReferenceFutures):
    name = "nifty_open_reference_futures_tp50"
    target_points = TARGET_POINTS
    description = (
        f"Buy a selected futures or options contract above its 1-minute EMA({EMA_PERIOD}) "
        f"with a {TARGET_POINTS}-point target."
    )


class NiftyPreopenOptionReferenceTP50(NiftyPreopenOptionReference):
    name = "nifty_preopen_option_reference_tp50"
    target_points = TARGET_POINTS
