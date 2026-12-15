"""50-point target variants of the opening-reference strategies."""

from app.strategies.builtin.nifty_open_reference_futures import (
    NiftyOpenReferenceFutures,
    NiftyPreopenOptionReference,
)

TARGET_POINTS = 50


class NiftyOpenReferenceFuturesTP50(NiftyOpenReferenceFutures):
    name = "nifty_open_reference_futures_tp50"
    target_points = TARGET_POINTS
    description = (
        "Buy a selected futures or options contract above its 09:15 open "
        f"with a one-point stop and a {TARGET_POINTS}-point target."
    )


class NiftyPreopenOptionReferenceTP50(NiftyPreopenOptionReference):
    name = "nifty_preopen_option_reference_tp50"
    target_points = TARGET_POINTS
    reference_shift_points = 20
