"""Cluster (Slurm) helpers. No-ops outside a Slurm job, so local/WSL runs are unchanged."""
from __future__ import annotations

import os
import random
import time


def init_ray_for_slurm(attempts: int = 4) -> None:
    """Start Ray sized to the Slurm allocation instead of the whole node.

    Ray detects CPUs from the node (40-48 on Hypatia), not the job's cgroup, and
    prestarts that many workers inside a 4-core job, which hang on startup.
    Object-store sizing is handled by HPC/cluster/ray_slurm_env.sh.

    On a busy node Ray's own startup can time out ("The current node timed out during
    startup"), as seen on nodei-9 when several jobs started there at once (campaign hpc30,
    2026-10-09). Startup is retried after a random pause; it happens before any training,
    so results are unaffected.

    The timeout itself is Ray's: the raylet must register with the GCS within a hard-coded
    30 s (ray/_private/node.py). On saturated nodes it often needs longer (§16 campaigns,
    2026-10-20/21: 15 of 77 jobs in one day), so registration is given up to
    `register_wait_s` while Ray starts (`_patient_get_node`).
    """
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if not cpus:
        return
    import ray  # noqa: PLC0415
    try:
        import ray._private.services as services  # noqa: PLC0415
        original = services.get_node
        services.get_node = _patient_get_node(original)
    except (ImportError, AttributeError):   # other Ray layouts (and the test double)
        services = None
    try:
        for attempt in range(1, attempts + 1):
            if ray.is_initialized():
                return
            try:
                ray.init(num_cpus=int(cpus), include_dashboard=False)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == attempts:
                    raise
                wait = random.uniform(20, 90)
                print(f"ray.init failed (attempt {attempt}/{attempts}: {e}); retrying in {wait:.0f} s", flush=True)
                try:
                    ray.shutdown()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(wait)
    finally:
        if services is not None:
            services.get_node = original


def _patient_get_node(get_node, register_wait_s: float = 300.0, poll_s: float = 1.0):
    """Wrap ray._private.services.get_node so a node that is slow to register is waited for."""
    def patient(*args, **kwargs):
        start = time.monotonic()
        while True:
            try:
                return get_node(*args, **kwargs)
            except RuntimeError:
                if time.monotonic() - start > register_wait_s:
                    raise
                time.sleep(poll_s)
    return patient
