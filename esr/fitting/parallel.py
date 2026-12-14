"""How a pipeline stage is split, and merging the per-part files.

Two ways to split the work of one galaxy/complexity:

  * MPI (``mpirun -np N python run_esr_mightee.py ...``): as before, rank r of N
    takes block r, and rank 0 merges the per-rank files at the end of the stage.
  * Independent blocks (``run_esr_mightee.py --block k --nblocks K``, used by the
    Slurm-array scripts): this process is block k of K, there are no barriers, and
    the per-block files stay in temp_dir until a separate ``--stage merge-*``
    call merges them (merge_fit / merge_match below).

ESR_BLOCK / ESR_NBLOCKS are set by run_esr_mightee.py (--stage fit/match) before the
stage modules are imported, so ``rank``/``size`` below are fixed for the life of the
process.
"""
import os

import numpy as np


class _NoComm:
    def Barrier(self):
        pass


# Independent-block mode is set by ESR_BLOCK being present (also with one block, whose
# output must then still wait for the separate merge step).
BLOCKED = "ESR_BLOCK" in os.environ
NBLOCKS = int(os.environ.get("ESR_NBLOCKS", "1"))

# ESR_NO_MPI=1 (set by the pool workers): never initialise MPI. Inside a Slurm job,
# MPI_Init without mpirun/srun fails for a pip-installed mpi4py ("direct launched
# using srun ... not built with SLURM's PMI support").
NO_MPI = os.environ.get("ESR_NO_MPI", "0") == "1"

if BLOCKED:
    comm, rank, size = _NoComm(), int(os.environ["ESR_BLOCK"]), NBLOCKS
    if not 0 <= rank < size:
        raise ValueError(f"ESR_BLOCK={rank} outside 0..{size - 1}")
elif NO_MPI:
    comm, rank, size = _NoComm(), 0, 1
else:
    try:
        import mpi4py.MPI as MPI
        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    except ImportError:
        comm, rank, size = _NoComm(), 0, 1

MERGE_AT_STAGE_END = not BLOCKED and rank == 0  # rank 0 of an MPI (or serial) run


MAX_FAIL_FRAC = float(os.environ.get("ESR_MAX_FAIL_FRAC", "0.05"))
CLEAR_JAX_RSS_GB = float(os.environ.get("ESR_CLEAR_JAX_RSS_GB", "4"))


def clear_jax_if_large():
    """Clear JAX's compile caches when this process uses more than CLEAR_JAX_RSS_GB of
    memory (ESR_CLEAR_JAX_CACHES=0: never). Does not change any result."""
    if os.environ.get("ESR_CLEAR_JAX_CACHES", "1") == "0":
        return
    import psutil
    if psutil.Process().memory_info().rss > CLEAR_JAX_RSS_GB * 2**30:
        import jax
        jax.clear_caches()


def check_failures(stage, n_fail, n_tried):
    """Fail the stage (after its outputs are written) when more than MAX_FAIL_FRAC of
    the attempted rows raised: a few unfittable functions are expected, a systematic
    error is not, and it must not end up as a finished-looking galaxy of NaNs."""
    print(f"rank {rank}: {stage}: {n_fail} of {n_tried} rows raised an exception", flush=True)
    if n_tried and n_fail > max(2, MAX_FAIL_FRAC * n_tried):
        if not BLOCKED and size > 1:  # other ranks would wait forever at the next Barrier
            print(f"{stage}: too many failures on rank {rank}; aborting all ranks", flush=True)
            comm.Abort(1)
        raise RuntimeError(f"{stage}: {n_fail} of {n_tried} rows raised (limit "
                           f"{MAX_FAIL_FRAC:.0%}); see the WARNING lines above")


def block_range(n, k, nblocks):
    """[start, end) of block k of nblocks over n items; sizes differ by at most one."""
    return k * n // nblocks, (k + 1) * n // nblocks


def merge_parts(temp_dir, name, nparts, out_path, remove=True):
    """Concatenate temp_dir/name.format(k) for k = 0..nparts-1 into out_path.

    Every part must exist (a missing part means a block did not finish, which
    must not be silently merged into a shorter file). The result is written to
    a temporary file and renamed into place, and the parts are removed only
    after that succeeded. Returns the number of lines written.
    """
    paths = [os.path.join(temp_dir, name.format(k)) for k in range(nparts)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {nparts} parts missing, e.g. {missing[0]}")
    tmp = out_path + ".tmp"
    nlines = 0
    with open(tmp, "w") as out:
        for p in paths:
            with open(p) as f:
                txt = f.read()
            if txt and not txt.endswith("\n"):
                txt += "\n"
            nlines += txt.count("\n")
            out.write(txt)
    os.replace(tmp, out_path)
    if remove:
        for p in paths:
            os.remove(p)
    return nlines


def _check_rows(path, expected):
    n = int(np.atleast_2d(np.loadtxt(path, ndmin=2)).shape[0]) if os.path.getsize(path) else 0
    if n != expected:
        raise RuntimeError(f"{path}: {n} rows, expected {expected}")


def _count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def merge_fit(comp, likelihood, nblocks):
    """Merge the per-block outputs of test_all + test_all_Fisher (same files rank 0
    concatenates in an MPI run) into out_dir, checking row counts."""
    t, o, c = likelihood.temp_dir, likelihood.out_dir, str(comp)
    nfun = _count_lines(likelihood.fn_dir + f"/compl_{comp}/unique_equations_{comp}.txt")
    for name, out in [
        ("chi2_comp" + c + "weights_{}.dat", "/negloglike_comp" + c + ".dat"),
        ("codelen_deriv_" + c + "_{}.dat", "/codelen_comp" + c + "_deriv.dat"),
        ("derivs_" + c + "_{}.dat", "/derivs_comp" + c + ".dat"),
    ]:
        merge_parts(t, name, nblocks, o + out)
        _check_rows(o + out, nfun)
    merge_parts(t, "flagged_comp" + c + "_{}.dat", nblocks, o + "/flagged_comp" + c + ".dat")
    merge_parts(t, "flagged_indefinite_comp" + c + "_{}.dat", nblocks,
                o + "/flagged_indefinite_comp" + c + ".dat")
    report_not_reproduced(comp, likelihood, nblocks)


def report_not_reproduced(comp, likelihood, nparts):
    """Merge test_all_Fisher's per-part lists of functions whose saved parameters do not
    reproduce their saved -logL into out_dir/not_reproduced_comp{comp}.dat, and report."""
    c = str(comp)
    name = "/not_reproduced_comp" + c + ".dat"
    n = merge_parts(likelihood.temp_dir, "not_reproduced_comp" + c + "_{}.dat", nparts,
                    likelihood.out_dir + name)
    print(f"CHECK saved parameters, comp {comp}: {n} functions do not reproduce their -logL"
          + (" -> " + name.lstrip("/") if n else ""), flush=True)


def merge_match(comp, likelihood, nblocks, out_suffix=""):
    """Merge the per-block outputs of match.py into out_dir, checking row counts."""
    c = str(comp) + out_suffix
    out = likelihood.out_dir + "/codelen_matches_comp" + c + ".dat"
    merge_parts(likelihood.temp_dir, "codelen_matches_" + c + "_{}.dat", nblocks, out)
    _check_rows(out, _count_lines(likelihood.fn_dir + f"/compl_{comp}/all_equations_{comp}.txt"))
