"""Schedule full Python collections away from the pinned order path."""

import asyncio
import gc
import logging
import sys
from contextlib import asynccontextmanager, suppress

from app.core.config import Settings
from app.core.market import seconds_until_market_hours

log = logging.getLogger("uvicorn.error")
MARKET_CHECK_SECONDS = 30
FULL_COLLECTION_THRESHOLD = 10_000


async def _collect_after_market_hours() -> None:
    while True:
        until_open = seconds_until_market_hours()
        if until_open > MARKET_CHECK_SECONDS:
            collected = gc.collect(2)
            log.info("Off-hours full garbage collection reclaimed %d objects", collected)
        await asyncio.sleep(until_open or MARKET_CHECK_SECONDS)


@asynccontextmanager
async def execution_gc(settings: Settings):
    """Keep younger collections enabled and collect generation 2 after the configured session."""
    # Use the three-generation thresholds of the CPython versions used by this release.
    if (settings.arrow_placement_cpu is None or not settings.background_hours
            or sys.implementation.name != "cpython" or not (3, 11) <= sys.version_info[:2] <= (3, 13)
            or not gc.isenabled()):
        yield
        return

    thresholds = gc.get_threshold()
    gc.set_threshold(*thresholds[:2], max(thresholds[2], FULL_COLLECTION_THRESHOLD))
    task = asyncio.create_task(_collect_after_market_hours(), name="off-hours-full-gc")
    try:
        yield
    finally:
        task.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await task
        finally:
            gc.set_threshold(*thresholds)
