import os
import sys

import pytest

from app.core.config import Settings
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
