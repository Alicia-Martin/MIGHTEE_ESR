#!/bin/bash -l
# submit_mightee_comp.sh -- DiRAC (CSD3 cclake, Slurm) version.
# One array task per MIGHTEE galaxy at a given complexity. Each task runs the
# full pipeline (test_all -> test_all_Fisher -> match -> combine_DL) for one
# galaxy through run_esr_mightee.py, on one whole node with NP MPI ranks.
#
# Run from the MIGHTEE_ESR directory (with galaxy_names.txt, the catalogue
# ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt and,
# for FIT_ML=1, RAR_MIGHTEE_total_ml_ratios_direct.txt):
#
#   sbatch --export=ALL,COMP=9,USE_PHYSICAL_SCALE=0,FIT_ML=1,ESR_FUNCTION_LIBRARY_DIR=/path/to/core_maths \
#          submit_mightee_comp.sh
#
# Settings (all passed through --export):
#   COMP                      complexity (required)
#   USE_PHYSICAL_SCALE        1 = rho0 * f(r/rs) (rhoTrue), 0 = f(r) only (rhoFalse). Default 1.
#   FIT_ML                    1 = also fit the stellar M/L factor f. Default 0.
#   ESR_FUNCTION_LIBRARY_DIR  ESR function library (.../function_library/core_maths). Required.
#   NP                        MPI ranks per galaxy. Default 28 (about 6 GB per rank
#                             during the fits, and a cclake node has ~190 GB).
#   VENV                      Python virtualenv. Default ../esr_WL_env.
#   RERUN=1                   redo galaxies that already have results.
#   START_FROM=fisher|match|combine   rerun only the later stages.
# A galaxy that already has results_pretty_<COMP>.txt is skipped, so
# resubmitting the same command only redoes unfinished galaxies. The fitting
# stage checkpoints every 200 functions per rank and resumes if resubmitted
# with the same NP.
#
# Outputs: fitting/output/output_mightee[_fml]_<rhoTrue|rhoFalse>/<galaxy>/comp<N>/
#SBATCH --ntasks 1
#SBATCH --job-name=mightee
#SBATCH -p cclake
#SBATCH -A dirac-dp016-CPU
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH --array=0-128
#SBATCH -o logs/mightee_%A_%a.out
#SBATCH -e logs/mightee_%A_%a.err

. /etc/profile.d/modules.sh                # enables the module command
module purge
# `module purge` does not clear a sticky intel-oneapi-compilers/2023.2.4
# module on this system, which conflicts with the 2022.1.0 build that
# rhel8/default-icl needs. Unload it explicitly; no-op if it isn't loaded.
module unload intel-oneapi-compilers/2023.2.4/gcc/4lbvg4hv 2>/dev/null || true
module load rhel8/default-icl              # basic environment

source "${VENV:-../esr_WL_env}/bin/activate"
mkdir -p logs

if [ -z "${COMP:-}" ]; then
    echo "Error: COMP not set. Submit with: sbatch --export=ALL,COMP=<n>,... submit_mightee_comp.sh"
    exit 1
fi
if [ -z "${ESR_FUNCTION_LIBRARY_DIR:-}" ]; then
    echo "Error: ESR_FUNCTION_LIBRARY_DIR not set (path to function_library/core_maths)."
    exit 1
fi

USE_PHYSICAL_SCALE="${USE_PHYSICAL_SCALE:-1}"
if [ "$USE_PHYSICAL_SCALE" = "1" ] || [ "$USE_PHYSICAL_SCALE" = "true" ]; then
    PHYS_FLAG="--use-physical-scale"
else
    PHYS_FLAG="--no-physical-scale"
fi
NP="${NP:-28}"

GALAXY=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" galaxy_names.txt)
if [ -z "$GALAXY" ]; then
    echo "Error: no galaxy at line $((SLURM_ARRAY_TASK_ID + 1)) of galaxy_names.txt"
    exit 1
fi

PY_ARGS=(--galaxy "$GALAXY" --comp "$COMP" --run-name "mightee" "$PHYS_FLAG"
         --fn-library-dir "$ESR_FUNCTION_LIBRARY_DIR")
if [ "${FIT_ML:-0}" = "1" ] || [ "${FIT_ML:-0}" = "true" ]; then
    PY_ARGS+=(--fit-ml)
fi
if [ "${RERUN:-0}" = "1" ] || [ "${RERUN:-0}" = "true" ]; then
    PY_ARGS+=(--rerun)
fi
if [ -n "${START_FROM:-}" ]; then
    PY_ARGS+=(--start-from "$START_FROM")
fi

echo "Array task $SLURM_ARRAY_TASK_ID: galaxy=$GALAXY comp=$COMP $PHYS_FLAG fit_ml=${FIT_ML:-0} ranks=$NP"
# One thread per rank, so NP ranks don't oversubscribe the node.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mpirun -np "$NP" python3 run_esr_mightee.py "${PY_ARGS[@]}"
