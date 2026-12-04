# Source this INSIDE a Slurm job before running anything that uses Ray/RLlib:
#   source HPC/cluster/ray_slurm_env.sh
# Loads the Python env and makes Ray behave inside a Slurm allocation.
#
# Why: Ray sizes its shared-memory object store as 30% of the *node's* RAM
# (256 GB-1 TB on Hypatia) because it reads the root cgroup, not the job's.
# Slurm's memory cgroup then refuses the mmap and the raylet dies with
# "PlasmaAllocator initialization failed" / "node timed out during startup".
# Fix: express the proportion relative to node RAM so the store gets
# RAY_OBJSTORE_FRAC (default 25%) of the job's allocation.

module load python/3.11
source "$HOME/envs/revpar/bin/activate"

# One BLAS/torch thread per process: Ray already parallelises across env runners.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAY_DEDUP_LOGS=0 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1

_alloc_mb=${SLURM_MEM_PER_NODE:-$(( ${SLURM_CPUS_PER_TASK:-1} * ${SLURM_MEM_PER_CPU:-2048} ))}
_node_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=$(awk -v a="$_alloc_mb" -v n="$_node_kb" -v f="${RAY_OBJSTORE_FRAC:-0.25}" \
    'BEGIN {printf "%.6f", a * 1024 * f / n}')

# Per-job Ray temp dir on node-local /tmp, so jobs sharing a node never attach
# to each other's Ray instance (and socket paths stay short).
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"
_ray_cleanup() {
    local rc=$?
    if [ "$rc" -ne 0 ] && [ -d "$RAY_TMPDIR/ray/session_latest/logs" ]; then
        local keep="$HOME/ray_failed_logs/${SLURM_JOB_ID}"
        mkdir -p "$keep" && cp "$RAY_TMPDIR"/ray/session_latest/logs/{raylet,gcs_server}.* "$keep"/ 2>/dev/null
        echo "Ray logs kept in $keep (exit $rc)"
    fi
    rm -rf "$RAY_TMPDIR"
}
trap _ray_cleanup EXIT
echo "ray env: alloc ${_alloc_mb} MB, object store proportion ${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION} of node RAM, tmp ${RAY_TMPDIR}"
