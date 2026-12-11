#!/bin/bash
# Comp 9 (or any comp) rhoFalse with f, on the cluster: one addqueue job per galaxy with CORES MPI
# ranks, at most MAX of these jobs at the same time (so the run does not take the whole queue).
# Same run as CSD3 submit_mightee_comp.sh with COMP=9 USE_PHYSICAL_SCALE=0 FIT_ML=1:
# outputs in fitting/output/output_mightee_fml_rhoFalse/<galaxy>/comp9/.
#
# Run from the repo directory, inside screen/tmux (it waits while jobs run):
#   screen -S comp9
#   COMP=9 MAX=16 CORES=64 bash submit_comp_rhofalse_throttled.sh
#   (Ctrl-a d to detach; screen -r comp9 to come back)
# Test one galaxy first:  ONLY=<galaxy> COMP=9 bash submit_comp_rhofalse_throttled.sh
#
# Settings: COMP (required), MAX (16), CORES (64), MEM_GB per core (6), QUEUE (redwood),
#   GALAXY_FILE (galaxy_names.txt), PYTHON_BIN (python3),
#   ESR_FUNCTION_LIBRARY_DIR (full library), ONLY, RERUN=1.
# A galaxy with results_pretty_<COMP>.txt is skipped by run_esr_mightee.py; the fitting stage
# checkpoints, so a job killed at the time limit resumes if the galaxy is resubmitted with the
# SAME number of cores (just run this script again).
#
# Throttle: counts YOUR jobs in squeue with >= CORES cpus (1-core jobs, e.g. the verify run,
# are not counted).

if [ "${1:-}" = "job" ]; then
    # ---------------- inside the job (one copy per MPI rank) ----------------
    cd "$2" || exit 1
    shift 2
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    exec "$@"
fi

set -u
COMP="${COMP:-}"; [ -n "$COMP" ] || { echo "Error: set COMP"; exit 1; }
MAX="${MAX:-16}"; CORES="${CORES:-64}"; MEM_GB="${MEM_GB:-6}"; QUEUE="${QUEUE:-redwood}"
GALAXY_FILE="${GALAXY_FILE:-galaxy_names.txt}"
PY="${PYTHON_BIN:-$HOME/DM_esr/esr_WL_env/bin/python3}"
LIBDIR="${ESR_FUNCTION_LIBRARY_DIR:?set ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths}"
ONLY="${ONLY:-}"; RERUN="${RERUN:-0}"
OUT="fitting/output/output_mightee_fml_rhoFalse"
[ -f "$GALAXY_FILE" ] || { echo "Error: $GALAXY_FILE not found"; exit 1; }
[ -x "$PY" ] || { echo "Error: $PY not found"; exit 1; }
[ -d "$LIBDIR/compl_$COMP" ] || { echo "Error: $LIBDIR/compl_$COMP not found"; exit 1; }

running() { squeue -u "$USER" -h -o "%C" 2>/dev/null | awk -v c="$CORES" '$1 >= c' | wc -l; }

n=0
while IFS= read -r g || [ -n "$g" ]; do
    g="${g// /}"; [ -z "$g" ] && continue
    [ -n "$ONLY" ] && [ "$g" != "$ONLY" ] && continue
    if [ "$RERUN" != "1" ] && [ -f "$OUT/$g/comp$COMP/results_pretty_$COMP.txt" ]; then
        echo "skip $g (done)"; continue
    fi
    while [ "$(running)" -ge "$MAX" ]; do sleep 120; done
    args=(--galaxy "$g" --comp "$COMP" --run-name mightee --fn-library-dir "$LIBDIR"
          --no-physical-scale --fit-ml)
    [ "$RERUN" = "1" ] && args+=(--rerun)
    echo "$(date '+%a %H:%M')  submitting $g"
    addqueue -q "$QUEUE" -n "$CORES" -m "$MEM_GB" --group "mightee_fml_comp${COMP}_rhoFalse" \
        /bin/bash "$PWD/$(basename "$0")" job "$PWD" "$PY" run_esr_mightee.py "${args[@]}"
    n=$((n + 1))
    sleep 20          # let squeue see the new job before counting again
done < "$GALAXY_FILE"
echo "Submitted $n galaxies (comp $COMP, rhoFalse, f, $CORES cores, max $MAX at once)."
