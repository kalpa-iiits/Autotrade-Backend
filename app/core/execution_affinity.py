import logging
import os
import sys
from contextlib import contextmanager
from threading import current_thread, get_native_id

from app.core.config import Settings

log = logging.getLogger("uvicorn.error")


def validate_execution_affinity(settings: Settings) -> set[int] | None:
    event_loop_cpu = settings.event_loop_cpu
    placement_cpu = settings.arrow_placement_cpu
    if event_loop_cpu is None and placement_cpu is None:
        return None
    if event_loop_cpu is None or placement_cpu is None or event_loop_cpu == placement_cpu:
        raise RuntimeError("AUTOTRADE_EVENT_LOOP_CPU and AUTOTRADE_ARROW_PLACEMENT_CPU must specify distinct CPUs")
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Separate event-loop and Arrow placement CPUs require Linux thread affinity")
    allowed = os.sched_getaffinity(0)
    if not {event_loop_cpu, placement_cpu}.issubset(allowed):
        raise RuntimeError(f"Event-loop and Arrow placement CPUs must be in the allowed CPU set {sorted(allowed)}")
    return allowed


def pin_arrow_placement_worker(cpu: int) -> None:
    # The worker inherits the event-loop affinity. Change affinity for this thread only.
    os.sched_setaffinity(0, {cpu})
    log.info("Arrow placement worker %s tid=%d cpus=%s",
             current_thread().name, get_native_id(), sorted(os.sched_getaffinity(0)))


@contextmanager
def execution_tuning(settings: Settings):
    allowed = validate_execution_affinity(settings)
    interval_ms = settings.python_thread_switch_interval_ms
    previous_interval = sys.getswitchinterval()
    try:
        if allowed is not None:
            os.sched_setaffinity(0, {settings.event_loop_cpu})
        if interval_ms is not None:
            sys.setswitchinterval(interval_ms / 1000)
        if allowed is not None or interval_ms is not None:
            log.info("Execution tuning event_loop_tid=%d event_loop_cpus=%s python_switch_ms=%.3f",
                     get_native_id(), sorted(os.sched_getaffinity(0)) if allowed is not None else "default",
                     sys.getswitchinterval() * 1000)
        yield
    finally:
        if interval_ms is not None:
            sys.setswitchinterval(previous_interval)
        if allowed is not None:
            os.sched_setaffinity(0, allowed)
