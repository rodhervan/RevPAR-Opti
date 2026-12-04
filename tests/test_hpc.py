"""revpar.hpc.init_ray_for_slurm: no-op outside Slurm; retries Ray startup inside Slurm."""

import sys
import types

import pytest

from revpar import hpc


class FakeRay(types.ModuleType):
    def __init__(self, fail_times):
        super().__init__("ray")
        self.fail_times, self.calls, self.up = fail_times, [], False

    def is_initialized(self):
        return self.up

    def init(self, **kw):
        self.calls.append(kw)
        if len(self.calls) <= self.fail_times:
            raise Exception("The current node timed out during startup.")
        self.up = True

    def shutdown(self):
        self.up = False


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(hpc.time, "sleep", lambda s: None)

    def install(fail_times):
        r = FakeRay(fail_times)
        monkeypatch.setitem(sys.modules, "ray", r)
        return r
    return install


def test_noop_outside_slurm(fake, monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    r = fake(0)
    hpc.init_ray_for_slurm()
    assert r.calls == []


def test_retries_then_starts(fake, monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "5")
    r = fake(2)
    hpc.init_ray_for_slurm()
    assert len(r.calls) == 3 and r.up and r.calls[-1]["num_cpus"] == 5


def test_gives_up_after_attempts(fake, monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "5")
    r = fake(10)
    with pytest.raises(Exception, match="timed out"):
        hpc.init_ray_for_slurm(attempts=3)
    assert len(r.calls) == 3


def test_patient_get_node_waits_for_slow_registration(monkeypatch):
    monkeypatch.setattr(hpc.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def get_node(*a, **k):
        calls["n"] += 1
        if calls["n"] < 50:          # registers only after many polls (> Ray's 30 s)
            raise RuntimeError("node info not available")
        return {"node_id": "x"}
    assert hpc._patient_get_node(get_node)("gcs", "x") == {"node_id": "x"}
    assert calls["n"] == 50


def test_patient_get_node_gives_up(monkeypatch):
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr(hpc.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(hpc.time, "sleep", lambda s: None)

    def never(*a, **k):
        raise RuntimeError("node info not available")
    with pytest.raises(RuntimeError):
        hpc._patient_get_node(never, register_wait_s=300)("gcs", "x")
