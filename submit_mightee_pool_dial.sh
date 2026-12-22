#!/bin/bash
# submit_mightee_pool_dial.sh
# Task-pool run of every galaxy in galaxy_names.txt at one complexity on DiRAC DIaL3.
# DIaL3 allocates whole nodes (128 cores), so each Slurm job takes one node and runs
# WORKERS_PER_NODE single-core pool workers on it (mightee_node_dial.sh), instead of the
# one-core array used on Glamdring. Tasks, outputs and resume behaviour are those of
# submit_mightee_pool_glamdring.sh / mightee_pool.py.
#
# Usage (from the repo, which should live on /scratch/<project>/<user>, not /home):
#     ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths PYTHON_BIN=$(which python3) \
#     ACCOUNT=<DiRAC account> PARTITION=<partition> COMP=9 NODES=33 \
#         bash submit_mightee_pool_dial.sh
#
# Resume / next wave after the walltime: run the same command again. Finished tasks are skipped,
# tasks of killed workers are taken over after 15 min without a heartbeat, fit blocks resume
# from their checkpoints. Do not delete the pool's claims directory while workers are running.
#
# Progress:  $PYTHON_BIN mightee_pool.py status --pool <pool dir printed below>
#
# Variables (defaults in brackets):
#   COMP (required), ESR_FUNCTION_LIBRARY_DIR (required), ACCOUNT (required), PARTITION (required)
#   NODES [33]            node jobs (33 x 128 = 4224 workers)
#   WORKERS_PER_NODE [128] lower it if a node runs out of memory (check sacct -o MaxRSS)
#   WALLTIME [36:00:00]   per node job; must not exceed the partition limit (sinfo)
#   USE_PHYSICAL_SCALE [1] 1 = rho0, rs fitted (rhoTrue, the production run); 0 = rhoFalse
#   FIT_ML [1]            stellar M/L factor fitted (_fml)
#   RUN_NAME [mightee], FUNCS_PER_BLOCK [300]
#   ROWS_PER_BLOCK [1000]  all_equations rows per match task; a match process grows in memory with
#                         the rows it handles (20000 rows ran out of 8 GB), and a node has ~4 GB per core
#   GALAXY_FILE [galaxy_names.txt], DATA_FILE [the catalogue], PYTHON_BIN [python3 on PATH]
#   RERUN=1               start these galaxies from scratch (only while no workers are running)
set -u

comp="${COMP:?COMP not set}"
fn_library_dir="${ESR_FUNCTION_LIBRARY_DIR:?ESR_FUNCTION_LIBRARY_DIR not set (path to function_library/core_maths)}"
account="${ACCOUNT:?ACCOUNT not set (DiRAC project account for -A)}"
partition="${PARTITION:?PARTITION not set (see sinfo)}"
python_bin="${PYTHON_BIN:-$(command -v python3)}"
[ -n "$python_bin" ] || { echo "Error: set PYTHON_BIN=/full/path/to/python3"; exit 1; }
galaxy_file="${GALAXY_FILE:-galaxy_names.txt}"
data_file="${DATA_FILE:-ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt}"
run_name="${RUN_NAME:-mightee}"
nodes="${NODES:-33}"
per_node="${WORKERS_PER_NODE:-128}"
walltime="${WALLTIME:-36:00:00}"

if [ "${USE_PHYSICAL_SCALE:-1}" = "1" ] || [ "${USE_PHYSICAL_SCALE:-1}" = "true" ]; then
    phys_flag=--use-physical-scale; rho_tag=rhoTrue
else
    phys_flag=--no-physical-scale; rho_tag=rhoFalse
fi
ml_flag=""; ml_tag=""
if [ "${FIT_ML:-1}" = "1" ] || [ "${FIT_ML:-1}" = "true" ]; then ml_flag=--fit-ml; ml_tag=_fml; fi
group="${run_name}${ml_tag}_comp${comp}_${rho_tag}"
pool="$PWD/fitting/pools/$group"

[ -f "$galaxy_file" ] || { echo "Error: '$galaxy_file' not found."; exit 1; }
echo "Run: $group  (USE_PHYSICAL_SCALE=${USE_PHYSICAL_SCALE:-1}, FIT_ML=${FIT_ML:-1})"

if [ "${RERUN:-0}" = "1" ]; then
    echo "RERUN=1: removing previous state of $group (make sure no workers are running)"
    while IFS= read -r g || [ -n "$g" ]; do
        [ -z "${g// }" ] && continue
        "$python_bin" run_esr_mightee.py --clean --galaxy "$g" --comp "$comp" --run-name "$run_name" \
            --data-file "$data_file" --fn-library-dir "$fn_library_dir" $phys_flag $ml_flag || exit 1
    done < "$galaxy_file"
    rm -rf "$pool"/{done,failed,claims}
fi

"$python_bin" mightee_pool.py make-tasks --pool "$pool" --comp "$comp" --galaxy-file "$galaxy_file" \
    --data-file "$data_file" --run-name "$run_name" --fn-library-dir "$fn_library_dir" \
    --python "$python_bin" $phys_flag $ml_flag \
    --funcs-per-block "${FUNCS_PER_BLOCK:-300}" --rows-per-block "${ROWS_PER_BLOCK:-1000}" || exit 1

mkdir -p "$pool/slurm"
sbatch --array="1-${nodes}" -p "$partition" -A "$account" --nodes=1 --exclusive --mem=0 \
    -t "$walltime" -J "$group" -o "$pool/slurm/node_%A_%a.out" \
    mightee_node_dial.sh "$pool" "$python_bin" "$per_node"

echo "Pool: $pool"
echo "Progress: $python_bin mightee_pool.py status --pool $pool"
