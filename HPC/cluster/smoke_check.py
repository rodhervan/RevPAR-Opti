"""Environment diagnostics printed at the start of an HPC job (see smoke_test.sh)."""
import os
import platform
import sys

print("host", platform.node(), "| python", sys.version.split()[0], "|", sys.prefix)
for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
          "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_CPU", "SLURM_JOB_NODELIST", "OMP_NUM_THREADS", "RAY_TMPDIR"):
    print(f"  {k}={os.environ.get(k)}")
print("  os.cpu_count()", os.cpu_count(), "| usable (affinity)", len(os.sched_getaffinity(0)))

import gymnasium, numpy, pandas, torch, ray  # noqa: E402
import revpar  # noqa: E402,F401

print("torch", torch.__version__, "threads", torch.get_num_threads(), "| ray", ray.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
from revpar.hpc import init_ray_for_slurm  # noqa: E402

init_ray_for_slurm()
print("ray sees CPUs:", ray.cluster_resources().get("CPU"), flush=True)
ray.shutdown()
print("SMOKE_CHECK_OK")
