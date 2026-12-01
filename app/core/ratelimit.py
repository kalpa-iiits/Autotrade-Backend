import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any


class RateLimiter:
    """Token bucket: at most `rate` acquisitions per second, bursts up to `burst`. Callers over
    the limit wait instead of failing. Protective callers may borrow explicitly reserved future
    capacity so they do not sit behind a normal caller's timer; that debt is repaid before later
    normal traffic proceeds.

    ``snapshot()`` exposes monotonic wait telemetry without putting logging or a metrics backend
    on this low-level primitive.  In particular, it separates token throttling from lock
    contention and reports the age of the oldest pending acquisition.  Callers can sample this
    for health/metrics without adding work to the successful hot path.
    """

    def __init__(
        self,
        rate: float,
        burst: int | None = None,
        *,
        priority_borrow: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.rate = rate
        self.burst = burst or max(1, int(rate))
        self.priority_borrow = max(0.0, float(priority_borrow))
        self._tokens = float(self.burst)
        self._clock = clock
        self._sleep = sleep
        self._updated = clock()
        self._lock = asyncio.Lock()

        self._pending: dict[object, float] = {}
        self._max_pending = 0
        self._acquisitions = 0
        self._contended_acquisitions = 0
        self._throttled_acquisitions = 0
        self._cancelled_acquisitions = 0
        self._priority_acquisitions = 0
        self._total_wait_seconds = 0.0
        self._max_wait_seconds = 0.0
        self._last_wait_seconds = 0.0

    def snapshot(self) -> dict[str, Any]:
        """Return a side-effect-free, JSON-serialisable view of limiter pressure.

        Wait durations include both time queued behind another caller and time waiting for a
        token. ``oldest_pending_seconds`` is calculated from the injected monotonic clock, so it
        is not affected by wall-clock corrections.
        """
        now = self._clock()
        oldest = max((now - started for started in self._pending.values()), default=0.0)
        return {
            "rate": self.rate,
            "burst": self.burst,
            "priority_borrow": self.priority_borrow,
            "pending": len(self._pending),
            "max_pending": self._max_pending,
            "oldest_pending_seconds": max(0.0, oldest),
            "acquisitions": self._acquisitions,
            "contended_acquisitions": self._contended_acquisitions,
            "throttled_acquisitions": self._throttled_acquisitions,
            "cancelled_acquisitions": self._cancelled_acquisitions,
            "priority_acquisitions": self._priority_acquisitions,
            "total_wait_seconds": self._total_wait_seconds,
            "max_wait_seconds": self._max_wait_seconds,
            "last_wait_seconds": self._last_wait_seconds,
            "average_wait_seconds": (
                self._total_wait_seconds / self._acquisitions if self._acquisitions else 0.0
            ),
        }

    async def acquire(self, priority: bool = False) -> None:
        started = self._clock()
        ticket = object()
        self._pending[ticket] = started
        self._max_pending = max(self._max_pending, len(self._pending))
        contended = self._lock.locked()
        throttled = False
        acquired = False
        try:
            if self.rate <= 0:
                acquired = True
                return  # unlimited
            while True:
                async with self._lock:
                    now = self._clock()
                    self._tokens = min(
                        self.burst, self._tokens + (now - self._updated) * self.rate
                    )
                    self._updated = now
                    # A protective order may borrow a small, explicitly configured fraction
                    # of the next token. Debt is retained in `_tokens`, so this improves the
                    # immediate exit without increasing the sustained request rate.
                    floor = -self.priority_borrow if priority else 0.0
                    if self._tokens >= 1 or (
                        priority and self.priority_borrow and self._tokens - 1 >= floor
                    ):
                        self._tokens -= 1
                        acquired = True
                        return
                    throttled = True
                    threshold = 1 - self.priority_borrow if priority else 1
                    delay = max(0.0, threshold - self._tokens) / self.rate
                # Never hold the lock while sleeping: a protective acquisition can use its
                # reserved token immediately instead of queuing behind an entry's timer.
                await self._sleep(delay)
        finally:
            self._pending.pop(ticket, None)
            waited = max(0.0, self._clock() - started)
            if acquired:
                self._acquisitions += 1
                self._contended_acquisitions += int(contended)
                self._throttled_acquisitions += int(throttled)
                self._priority_acquisitions += int(priority)
                self._total_wait_seconds += waited
                self._max_wait_seconds = max(self._max_wait_seconds, waited)
                self._last_wait_seconds = waited
            else:
                self._cancelled_acquisitions += 1
