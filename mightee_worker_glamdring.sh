#!/bin/bash -l
# One task-pool worker (one Slurm array task, one core): claims and runs tasks from
# POOL_DIR until none are left (see mightee_pool.py). Submitted by
# submit_mightee_pool_glamdring.sh; not meant to be run by hand.
# Usage: sbatch ... mightee_worker_glamdring.sh POOL_DIR PYTHON
pool="$1"
py="$2"
cd "$SLURM_SUBMIT_DIR" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# every task is a single process: never initialise MPI (see esr/fitting/parallel.py)
export ESR_NO_MPI=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# venvs built on Glamdring's shared Python need its libpython
export LD_LIBRARY_PATH=/usr/local/shared/python/3.11.4/lib:${LD_LIBRARY_PATH:-}
# per-job temporary directory on the shared filesystem (never the node's /tmp)
tmp="$SLURM_SUBMIT_DIR/fitting/tmp/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_$$"
mkdir -p "$tmp"
export TMPDIR="$tmp" MPLCONFIGDIR="$tmp"
trap 'rm -rf "$tmp"' EXIT
"$py" mightee_pool.py work --pool "$pool"
