#!/bin/bash -l
# One DIaL3 node job: runs N single-core task-pool workers (mightee_pool.py work) on the node
# and waits for all of them. Submitted by submit_mightee_pool_dial.sh; not meant to be run by hand.
# Usage: sbatch ... mightee_node_dial.sh POOL_DIR PYTHON N_WORKERS
pool="$1"
py="$2"
n="${3:-128}"
cd "$SLURM_SUBMIT_DIR" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# every task is a single process: never initialise MPI (see esr/fitting/parallel.py)
export ESR_NO_MPI=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# node-local temporary space (DIaL3: 100 GB in $TMPDIR, cleaned at the end of the job)
base="${TMPDIR:-/tmp}/mightee_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
log="$pool/slurm/workers_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$base" "$log"
trap 'rm -rf "$base"' EXIT
echo "$(date) $(hostname): starting $n workers"
for i in $(seq 1 "$n"); do
    mkdir -p "$base/w$i"
    TMPDIR="$base/w$i" MPLCONFIGDIR="$base/w$i" "$py" mightee_pool.py work --pool "$pool" \
        > "$log/w$i.out" 2>&1 &
    sleep 0.2   # stagger the start-up (Python/JAX imports from the shared file system)
done
wait
echo "$(date) $(hostname): all workers finished"
