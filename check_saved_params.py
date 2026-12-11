"""Are the parameters saved by test_all good enough? For every function and galaxy: -logL recomputed from the saved
(8-digit) parameters of negloglike_comp<N>.dat, against the -logL saved by the optimiser in the same line.
If they differ by more than --tol the fit was ruined by the rounding and has to be redone.

  MPI: addqueue -n 66 ... check_saved_params.py --fn-library-dir $FULL
Output: rounding_pairs.csv (comp;unique_index;function;galaxy;nll_saved;nll_recomputed) and a summary.
"""
import argparse, csv, os, time
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp
from mpi4py import MPI
from combine_all_galaxies import galaxy_out_dir, max_param_total, resolve_fn_dir
from esr.fitting.dm_likelihood import MIGHTEELikelihood
from nested_global_local_restarts import Candidate, Data

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comps", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--tol", type=float, default=0.5)
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-file", default="ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--out", default="rounding_pairs.csv")
    a = p.parse_args()
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    gal = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    data = Data([MIGHTEELikelihood(data_file=a.data_file, name=g, run_name=f"mixed_{g}", data_dir=os.getcwd(),
                 use_physical_scale=True, fn_library_dir=fn_dir, fit_ml=True) for g in gal])
    if rank == 0:
        f = open(a.out, "w", newline="")
        w = csv.writer(f, delimiter=";")
        w.writerow(["comp", "unique_index", "function", "galaxy", "nll_saved", "nll_recomputed"])
    for comp in [int(c) for c in a.comps.split(",")]:
        t0 = time.time()
        fcn = [l.strip().replace("'", "") for l in open(f"{fn_dir}/compl_{comp}/unique_equations_{comp}.txt")]
        N, mpt = len(fcn), max_param_total(comp, True)
        # columns: chi2 | shape (mpt-2), rho0, rs | Inc, D | stage-2 chi2 | f | ...
        cols = [0] + list(range(1, 1 + mpt)) + [1 + mpt, 2 + mpt, 4 + mpt]
        send = [{} for _ in range(size)]                       # each rank reads some galaxies, gets some functions
        for i in range(rank, len(gal), size):
            d = pd.read_csv(os.path.join(galaxy_out_dir(a.data_dir, a.run_name, "rhoTrue", gal[i], comp),
                            f"negloglike_comp{comp}.dat"), sep=r"\s+", header=None, usecols=cols, dtype=np.float64).to_numpy()
            if len(d) != N:
                raise SystemExit(f"{gal[i]} comp {comp}: {len(d)} rows, the library has {N}")
            for r in range(size):
                send[r][i] = d[r::size].copy()
        T = {}
        for part in comm.alltoall(send):
            T.update(part)
        bad, nfit, err = [], 0, 0
        for k, u in enumerate(range(rank, N, size)):
            X = np.array([T[i][k] for i in range(len(gal))])
            fin = np.isfinite(X[:, 0]) & np.all(np.isfinite(X), axis=1)
            if not fin.any():
                continue                                        # not fitted (e.g. already at a lower complexity)
            try:
                c = Candidate(fcn[u], [], data, 0)
                th = np.column_stack([X[:, 1:1 + c.n], X[:, mpt - 1:mpt + 1], X[:, 1 + mpt:]])
                v = np.zeros(len(gal))
                for ii, dat in data.buckets:
                    v[ii] = np.asarray(c.nll_b(jnp.asarray(th[ii]), dat))
            except Exception as e:
                err += 1
                print(f"comp {comp} {fcn[u]}: {e!r}", flush=True)
                continue
            nfit += int(fin.sum())
            b = fin & ~(np.abs(v - X[:, 0]) <= a.tol + 1e-6 * np.abs(X[:, 0]))
            bad += [(comp, u, fcn[u], gal[i], X[i, 0], v[i]) for i in np.where(b)[0]]
            if k % 50 == 49:
                jax.clear_caches()
        every = comm.gather(bad, root=0)
        nfit, err = comm.reduce(nfit, root=0), comm.reduce(err, root=0)
        if rank == 0:
            every = sorted(x for part in every for x in part)
            w.writerows(every)
            f.flush()
            per = pd.Series([x[1] for x in every]).value_counts() if every else pd.Series(dtype=int)
            small = sum(abs(x[5] - x[4]) < 3 for x in every)
            better = sum(x[5] < x[4] for x in every)
            print(f"comp {comp}: {len(every)} of {nfit} fits ruined ({100 * len(every) / max(nfit, 1):.2f}%), in {len(per)} of {N} functions; "
                  f"functions with > 20 galaxies: {(per > 20).sum()}; changes < 3: {small}; recomputed is lower: {better}; "
                  f"errors {err}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
