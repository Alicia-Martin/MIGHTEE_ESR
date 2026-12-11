#!/bin/bash
# Verify run: re-fit the best MIGHTEE functions (library from make_mightee_best_library.py)
# with a larger optimiser budget (run_esr_mightee.py --opt-scale), the full pipeline
# test_all -> Fisher -> match -> combine for every galaxy, so match.py recomputes the
# codelen at the new fits. One addqueue job per galaxy; it runs the comps in turn.
#
# Submit (from the repo directory, with bash, NOT addqueue):
#   LIB=mightee_best_library/core_maths COMPS=6,7,8,9 bash verify_mightee_glamdring.sh
#
# Settings (env vars at submit time; they are passed to the jobs as arguments):
#   LIB         best-functions library (required)
#   COMPS       comps to run, comma-separated (the ones with functions in LIB; required)
#   OPT_SCALE   optimiser budget multiplier (default 3; 1 = production settings)
#   RUN_NAME    base run name (default mightee_verify; with --fit-ml the outputs go to
#               fitting/output/output_mightee_verify_fml_rhoTrue/), never the production run
#   QUEUE / MEM_GB / GALAXY_FILE / PYTHON_BIN   default redwood / 10 / galaxy_names.txt /
#               python3
#   ONLY        optional: run only this galaxy (e.g. to test one first)
# Always rhoTrue with f (the mightee_fml run). A finished galaxy/comp is skipped unless RERUN=1.

if [ "${1:-}" != "job" ]; then
    # ---------------- submit mode ----------------
    set -u
    LIB="${LIB:-}"; COMPS="${COMPS:-}"
    [ -n "$LIB" ] && [ -n "$COMPS" ] || { echo "Error: set LIB and COMPS."; exit 1; }
    LIB=$(cd "$LIB" && pwd) || { echo "Error: $LIB not found"; exit 1; }
    for c in ${COMPS//,/ }; do
        [ -s "$LIB/compl_$c/unique_equations_$c.txt" ] || { echo "Error: no functions in $LIB/compl_$c"; exit 1; }
    done
    OPT_SCALE="${OPT_SCALE:-3}"; RUN_NAME="${RUN_NAME:-mightee_verify}"
    [ "$RUN_NAME" = "mightee" ] && { echo "Error: RUN_NAME=mightee would write into the production run."; exit 1; }
    QUEUE="${QUEUE:-redwood}"; MEM_GB="${MEM_GB:-10}"; GALAXY_FILE="${GALAXY_FILE:-galaxy_names.txt}"
    PY="${PYTHON_BIN:-$HOME/DM_esr/esr_WL_env/bin/python3}"
    RERUN="${RERUN:-0}"; ONLY="${ONLY:-}"
    [ -f "$GALAXY_FILE" ] || { echo "Error: $GALAXY_FILE not found"; exit 1; }
    n=0
    while IFS= read -r g || [ -n "$g" ]; do
        g="${g// /}"; [ -z "$g" ] && continue
        [ -n "$ONLY" ] && [ "$g" != "$ONLY" ] && continue
        addqueue -q "$QUEUE" -n 1 -m "$MEM_GB" --group "${RUN_NAME}_fml" \
            /bin/bash "$PWD/$(basename "$0")" job "$g" "$LIB" "$COMPS" "$OPT_SCALE" "$RUN_NAME" "$PY" "$RERUN" "$PWD"
        n=$((n + 1))
    done < "$GALAXY_FILE"
    echo "Submitted $n galaxy jobs: comps $COMPS, OPT_SCALE=$OPT_SCALE, library $LIB, run ${RUN_NAME}_fml_rhoTrue"
    exit 0
fi

# ---------------- job mode ----------------
GALAXY="$2"; LIB="$3"; COMPS="$4"; OPT_SCALE="$5"; RUN_NAME="$6"; PY="$7"; RERUN="$8"; WORKDIR="$9"
cd "$WORKDIR" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# Several python runs in one addqueue job: start each as a standalone (singleton) MPI
# process, without the scheduler's PMI/Slurm variables (see postprocess_mightee_glamdring.sh).
MPI_CLEAN=$(env | grep -oE '^(PMIX|PMI|OMPI|SLURM)[A-Za-z0-9_]*' | sed 's/^/-u /' | tr '\n' ' ')
status=0
for comp in ${COMPS//,/ }; do
    echo "######## $GALAXY comp $comp  OPT_SCALE=$OPT_SCALE  ($(date))"
    args=(--galaxy "$GALAXY" --comp "$comp" --run-name "$RUN_NAME" --fn-library-dir "$LIB"
          --use-physical-scale --fit-ml --opt-scale "$OPT_SCALE")
    [ "$RERUN" = "1" ] && args+=(--rerun)
    env $MPI_CLEAN "$PY" run_esr_mightee.py "${args[@]}" || { echo "######## FAILED comp $comp"; status=1; }
done
echo "######## done $GALAXY ($(date)), status $status"
exit $status
