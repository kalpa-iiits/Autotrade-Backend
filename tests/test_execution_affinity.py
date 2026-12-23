import asyncio
import os
import sys

import pytest

from app.core.config import Settings
from app.core import execution_gc as gc_tuning
from app.core.execution_affinity import execution_tuning, validate_execution_affinity


def test_tuning_pins_the_loop_and_restores_settings_after_startup_failure(monkeypatch):
    allowed = {0, 1}

    def set_affinity(thread_id, cpus):
        assert thread_id == 0
        nonlocal allowed
        allowed = cpus

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: allowed, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)
    settings = Settings(_env_file=None, event_loop_cpu=0, arrow_placement_cpu=1,
                        python_thread_switch_interval_ms=0.1)
    previous_interval = sys.getswitchinterval()

    with pytest.raises(ValueError, match="startup failure"), execution_tuning(settings):
        assert allowed == {0}
        assert sys.getswitchinterval() == pytest.approx(0.0001)
        raise ValueError("startup failure")

    assert allowed == {0, 1}
    assert sys.getswitchinterval() == previous_interval


@pytest.mark.parametrize(("placement_cpu", "error"), [(None, "distinct CPUs"), (0, "distinct CPUs"),
                                                       (2, "allowed CPU set")])
def test_validate_rejects_invalid_cpu_pairs(monkeypatch, placement_cpu, error):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    settings = Settings(_env_file=None, event_loop_cpu=0, arrow_placement_cpu=placement_cpu)
    with pytest.raises(RuntimeError, match=error):
        validate_execution_affinity(settings)


@pytest.mark.parametrize(("until_open", "collections"), [(0, []), (10, []), (300, [2])])
def test_pinned_execution_collects_generation_two_outside_market_hours(monkeypatch, until_open, collections):
    thresholds = (700, 10, 10)
    collected = []

    def set_threshold(*values):
        nonlocal thresholds
        thresholds = values

    monkeypatch.setattr(gc_tuning.gc, "get_threshold", lambda: thresholds)
    monkeypatch.setattr(gc_tuning.gc, "set_threshold", set_threshold)
    monkeypatch.setattr(gc_tuning.gc, "collect", lambda generation: collected.append(generation) or 0)
    monkeypatch.setattr(gc_tuning.gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc_tuning, "seconds_until_market_hours", lambda: until_open)
    settings = Settings(_env_file=None, event_loop_cpu=0, arrow_placement_cpu=1)

    async def scenario():
        with pytest.raises(ValueError, match="startup failure"):
            async with gc_tuning.execution_gc(settings):
                assert thresholds == (700, 10, gc_tuning.FULL_COLLECTION_THRESHOLD)
                await asyncio.sleep(0)
                assert collected == collections

                raise ValueError("startup failure")
        assert thresholds == (700, 10, 10)

    asyncio.run(scenario())
