#!/bin/bash
# submit_mightee_pool_glamdring.sh
# Run every galaxy in galaxy_names.txt at one complexity on as many single-core
# workers as Glamdring will give, instead of one job per galaxy
# (submit_mightee_comp_glamdring.sh, which still works as before).
#
# Each galaxy is split into blocks: "fit" blocks (test_all + Fisher on ~FUNCS_PER_BLOCK
# unique functions), a merge, "match" blocks (~ROWS_PER_BLOCK all_equations rows) and a
# final merge + combine_DL. The task list goes to a pool directory, and WORKERS Slurm
# array tasks (one core each) claim and run tasks until none are left: they start as
# cores free up, so the run begins at once with whatever is idle and speeds up as more
# becomes available. Outputs are exactly those of the one-job-per-galaxy run, in the
# same folders (fitting/output/output_<RUN_NAME>[_fml]_<rhoTag>/<galaxy>/comp<N>/).
#
# Usage (from this directory, same env variables as submit_mightee_comp_glamdring.sh):
#     ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths \
#     COMP=9 USE_PHYSICAL_SCALE=0 FIT_ML=1 RUN_NAME=mightee WORKERS=200 \
#         bash submit_mightee_pool_glamdring.sh
#
# Resume / add capacity: run the same command again. Finished tasks are skipped, tasks
# of killed or preempted workers are taken over (after 15 min without a heartbeat), and
# an interrupted fit block resumes from its checkpoint -- with any number of workers.
# Extra workers can be added this way while others are still running.
#
# Progress:  $PYTHON_BIN mightee_pool.py status --pool <pool dir printed below>
#
# Other variables:
#   PARTITIONS   Slurm partitions, comma list (default redwood). Workers are preemptible-
#                safe, so e.g. PARTITIONS=redwood,cmb,berg widens the pool of cores.
#   WORKERS      number of workers (array size, max 1001 per submission; default 100)
#   MAX_RUNNING  at most this many running at once (default: no limit)
#   MEM_GB       memory per worker (default 8)
#   FUNCS_PER_BLOCK (default 1000), ROWS_PER_BLOCK (default 2000): block sizes (a match process
#                grows in memory with its rows: 20000 rows ran out of 8 GB)
#   GALAXY_FILE (default galaxy_names.txt), DATA_FILE (default: the catalogue), PYTHON_BIN
#   RERUN=1      start these galaxies from scratch (removes their markers, checkpoints and
#                partial files, and the pool's records) -- only while no workers are running.
set -u

comp="${COMP:?COMP not set}"
fn_library_dir="${ESR_FUNCTION_LIBRARY_DIR:?ESR_FUNCTION_LIBRARY_DIR not set (path to function_library/core_maths)}"
python_bin="${PYTHON_BIN:-$(command -v python3)}"
[ -n "$python_bin" ] || { echo "Error: set PYTHON_BIN=/full/path/to/python3"; exit 1; }
galaxy_file="${GALAXY_FILE:-galaxy_names.txt}"
data_file="${DATA_FILE:-ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt}"
run_name="${RUN_NAME:-mightee}"
partitions="${PARTITIONS:-redwood}"
workers="${WORKERS:-100}"
mem_gb="${MEM_GB:-8}"
sbatch=/usr/local/shared/slurm/bin/sbatch

if [ "${USE_PHYSICAL_SCALE:-1}" = "1" ] || [ "${USE_PHYSICAL_SCALE:-1}" = "true" ]; then
    phys_flag=--use-physical-scale; rho_tag=rhoTrue
else
    phys_flag=--no-physical-scale; rho_tag=rhoFalse
fi
ml_flag=""; ml_tag=""
if [ "${FIT_ML:-0}" = "1" ] || [ "${FIT_ML:-0}" = "true" ]; then ml_flag=--fit-ml; ml_tag=_fml; fi
group="${run_name}${ml_tag}_comp${comp}_${rho_tag}"
pool="$PWD/fitting/pools/$group"

[ -f "$galaxy_file" ] || { echo "Error: '$galaxy_file' not found."; exit 1; }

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
    --funcs-per-block "${FUNCS_PER_BLOCK:-1000}" --rows-per-block "${ROWS_PER_BLOCK:-2000}" || exit 1

mkdir -p "$pool/slurm"
array="1-${workers}"
[ -n "${MAX_RUNNING:-}" ] && array="${array}%${MAX_RUNNING}"
"$sbatch" --array="$array" -p "$partitions" -n 1 -c 1 --mem="${mem_gb}G" -J "$group" \
    -o "$pool/slurm/worker_%A_%a.out" mightee_worker_glamdring.sh "$pool" "$python_bin"

echo "Pool: $pool"
echo "Progress: $python_bin mightee_pool.py status --pool $pool"
