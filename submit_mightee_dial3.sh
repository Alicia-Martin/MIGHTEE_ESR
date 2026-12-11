#!/bin/bash -l
# submit_mightee_dial3.sh -- DIaL3 (DiRAC Leicester, Slurm) version, for long
# complexities (comp 10) that do not fit in one 3-day job.
#
# Each galaxy runs on one whole node, in two jobs:
#   job A: test_all + test_all_Fisher   (the fits; checkpointed every 200 functions)
#   job B: match + combine_DL           (starts for a galaxy as soon as its job A succeeds)
# Run it with bash (not sbatch) from the MIGHTEE_ESR directory; it submits both
# job arrays, one task per line of galaxy_names.txt:
#
#   COMP=10 USE_PHYSICAL_SCALE=1 FIT_ML=1 \
#   ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths \
#   bash submit_mightee_dial3.sh
#
# Settings (environment variables):
#   COMP                      complexity (required)
#   USE_PHYSICAL_SCALE        1 = rho0 * f(r/rs) (rhoTrue), 0 = f(r) only (rhoFalse). Default 1.
#   FIT_ML                    1 = also fit the stellar M/L factor f. Default 0.
#   ESR_FUNCTION_LIBRARY_DIR  ESR function library (.../function_library/core_maths). Required.
#   NP                        MPI ranks per galaxy (one node). Default 128.
#   VENV                      Python virtualenv. Default ../esr_WL_env.
#   GALAXY_FILE               galaxy list. Default galaxy_names.txt.
#   ARRAY                     which lines of GALAXY_FILE to run, Slurm syntax (0-based).
#                             Default: all of them. E.g. ARRAY=0 to test one galaxy.
#   ONLY=A or ONLY=B          submit only the fits (A) or only match+combine (B).
#   RERUN=1                   redo galaxies that already have results.
#
# If a job A runs out of time, resubmit with ONLY=A and the SAME NP: test_all
# resumes from its checkpoints (they only match the same number of ranks).
# Its job B will then never start (its dependency failed): cancel it and submit
# ONLY=B once job A has finished.
#
# Python environment: mpi4py must be built against DIaL3's MPI, inside the venv:
#   module load <the same modules as below>
#   python3 -m venv ../esr_WL_env && source ../esr_WL_env/bin/activate
#   pip install -r requirements.txt && pip install --no-binary mpi4py --force-reinstall mpi4py
#
# Outputs: fitting/output/output_mightee[_fml]_<rhoTrue|rhoFalse>/<galaxy>/comp<N>/
# Logs:    logs/mightee_c<COMP>_<A|B>_<jobid>_<task>.out

# ---------------- site settings: CHECK THESE FOR DIaL3 ----------------
ACCOUNT="${ACCOUNT:-dpXXX}"           # TODO: your DiRAC project on DIaL3 (sbatch -A)
PARTITION="${PARTITION:-slurm}"       # TODO: DIaL3 partition name
TIME_A="${TIME_A:-72:00:00}"          # DIaL3 limit is 3 days
TIME_B="${TIME_B:-72:00:00}"
load_modules() {                      # TODO: modules for Python + MPI on DIaL3
    module purge
    module load gcc openmpi python    # placeholder names
}
# -----------------------------------------------------------------------

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # ---------- submit mode (run with bash on the login node) ----------
    set -u
    [ -n "${COMP:-}" ] || { echo "Error: COMP not set."; exit 1; }
    [ -n "${ESR_FUNCTION_LIBRARY_DIR:-}" ] || { echo "Error: ESR_FUNCTION_LIBRARY_DIR not set."; exit 1; }
    [ -d "$ESR_FUNCTION_LIBRARY_DIR/compl_$COMP" ] || { echo "Error: $ESR_FUNCTION_LIBRARY_DIR/compl_$COMP not found."; exit 1; }
    GALAXY_FILE="${GALAXY_FILE:-galaxy_names.txt}"
    [ -f "$GALAXY_FILE" ] || { echo "Error: $GALAXY_FILE not found."; exit 1; }
    n_gal=$(grep -cve '^[[:space:]]*$' "$GALAXY_FILE")
    ARRAY="${ARRAY:-0-$((n_gal - 1))}"
    NP="${NP:-128}"
    mkdir -p logs
    common=(-A "$ACCOUNT" -p "$PARTITION" --nodes 1 --ntasks "$NP" --exclusive --array "$ARRAY")
    jobA=""
    if [ "${ONLY:-}" != "B" ]; then
        jobA=$(sbatch --parsable "${common[@]}" -t "$TIME_A" -J "m${COMP}A" \
               -o "logs/mightee_c${COMP}_A_%A_%a.out" --export ALL,NP="$NP",GALAXY_FILE="$GALAXY_FILE",STAGE=A "$0") || exit 1
        echo "job A (test_all + Fisher): $jobA  array $ARRAY, $NP ranks per galaxy"
    fi
    if [ "${ONLY:-}" != "A" ]; then
        dep=(); [ -n "$jobA" ] && dep=(--dependency "aftercorr:$jobA")
        jobB=$(sbatch --parsable "${common[@]}" ${dep[@]+"${dep[@]}"} -t "$TIME_B" -J "m${COMP}B" \
               -o "logs/mightee_c${COMP}_B_%A_%a.out" --export ALL,NP="$NP",GALAXY_FILE="$GALAXY_FILE",STAGE=B "$0") || exit 1
        echo "job B (match + combine):   $jobB  ${jobA:+each task starts when its job A task succeeds}"
    fi
    exit 0
fi

# ---------- job mode (inside Slurm) ----------
load_modules
source "${VENV:-../esr_WL_env}/bin/activate"

USE_PHYSICAL_SCALE="${USE_PHYSICAL_SCALE:-1}"
if [ "$USE_PHYSICAL_SCALE" = "1" ] || [ "$USE_PHYSICAL_SCALE" = "true" ]; then
    PHYS_FLAG="--use-physical-scale"
else
    PHYS_FLAG="--no-physical-scale"
fi
GALAXY=$(grep -ve '^[[:space:]]*$' "$GALAXY_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$GALAXY" ] || { echo "Error: no galaxy at line $((SLURM_ARRAY_TASK_ID + 1)) of $GALAXY_FILE"; exit 1; }

PY_ARGS=(--galaxy "$GALAXY" --comp "$COMP" --run-name "mightee" "$PHYS_FLAG"
         --fn-library-dir "$ESR_FUNCTION_LIBRARY_DIR")
[ "${FIT_ML:-0}" = "1" ] && PY_ARGS+=(--fit-ml)
[ "${RERUN:-0}" = "1" ] && PY_ARGS+=(--rerun)
if [ "$STAGE" = "A" ]; then
    PY_ARGS+=(--start-from test_all --stop-after fisher)
else
    PY_ARGS+=(--start-from match --stop-after combine)
fi

echo "job $STAGE task $SLURM_ARRAY_TASK_ID: galaxy=$GALAXY comp=$COMP $PHYS_FLAG fit_ml=${FIT_ML:-0} ranks=$NP  ($(date))"
# One thread per rank, so NP ranks don't oversubscribe the node.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mpirun -np "$NP" python3 run_esr_mightee.py "${PY_ARGS[@]}"
status=$?
echo "finished with status $status ($(date))"
exit $status
