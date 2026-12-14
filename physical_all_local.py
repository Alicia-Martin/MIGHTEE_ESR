"""All-local re-fit with the physical condition (f(x) >= 0, finite, no blow-up for 1e-8 < x < 1e30).

Each (function, galaxy) pair in --pairs (positivity_check.py output) is re-fitted with the machinery of
nested_global_local_restarts.py with no global parameters: same likelihood and codelen,
Levenberg-Marquardt from many random starts plus the old fit; the physical fit with the lowest
-logL + codelen is kept. --controls galaxies with an already-physical fit are re-fitted as a check.
Galaxies with no physical fit get nll = inf.

    mpirun python3 physical_all_local.py --pairs <pairs csv> [more csv] --fn-library-dir $FULL

Output: <out-dir>/allocal_physical_<node>_<pid>_<time>.csv (default
fitting/output/output_mightee_fml_rhoTrue/ALLLOCAL_physical). Pairs already done are skipped;
if jobs were killed, delete <out-dir>/claims when no job is running.
"""
import argparse, csv, glob, hashlib, os, time
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
import jax, jax.numpy as jnp
from mpi4py import MPI
import esr.fitting.match as match
from esr.fitting.dm_likelihood import MIGHTEELikelihood
from combine_all_galaxies import DATA_FILE, resolve_fn_dir
from nested_global_local_restarts import Candidate, Data
from positivity_check import lib_rows, make_f, read_fits, source_of, verdict

rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
FIELDS = ["comp", "function", "galaxy", "role", "negloglike", "codelen", "DL_galaxy", "params", "verdict",
          "first_bad_x", "old_source", "old_negloglike", "old_codelen", "old_verdict", "seconds"]


def per_galaxy_price(c, Z):
    """[(nll, codelen, params)] per galaxy of c.data, as Candidate.price but galaxy by galaxy (no global parameter)"""
    n, th = c.n, c.theta(np.zeros(0), Z)
    rr = th[:, n:n + 2].copy()
    tu = th.copy()
    tu[:, n:n + 2] = 1.0
    extra = np.arange(n, n + 5)
    local = np.r_[np.array(c.lidx, int), extra]
    out = [None] * len(Z)
    for ii, dat in c.data.buckets:
        H = np.asarray(c.hess_b(jnp.asarray(tu[ii]), jnp.asarray(rr[ii]), dat))
        v = np.asarray(c.nll_b(jnp.asarray(th[ii]), dat))
        for b, i in enumerate(ii):
            if not np.isfinite(v[b]):
                out[i] = (np.inf, np.inf, th[i])
                continue
            di = {q: w[b] for q, w in dat.items()}
            try:
                cl, l, p, _ = match.compute_function_codelen(
                    c.fcn, tu[i], H[b], np.array(c.lidx, int), extra, local, np.array([], int),
                    lambda q, di=di, ri=jnp.asarray(rr[i]): c.nll_unit(jnp.asarray(q, float), ri, di), float(v[b]),
                    number_points=10**3, prior_idx=extra[2:],   # Inc, D, f: real priors
                    prior_sigma=[float(di["ei"]), float(di["ed"] * di["D"]), float(di["sf"])])
                p = np.array(p, float)
                p[n:n + 2] *= rr[i]
            except (OverflowError, FloatingPointError, ValueError) as err:
                print(f"codelen failed for {c.fcn}: {err}", flush=True)
                cl, l, p = np.inf, np.inf, th[i]
            out[i] = (float(l), float(cl), p)
    return out


def refit(fcn, gals, old, LK, a, seed):
    """physical all-local fit of fcn in each galaxy of gals; old[g] = table fit (warm start)"""
    data = Data([LK[g] for g in gals])
    c = Candidate(fcn, [], data, seed=seed, physical=True)
    n = c.n
    P = np.array([old[g]["p"] if g in old else np.r_[np.full(n, 0.1), 1.0, 1.0, LK[g].inc_true, LK[g].distance_true, 1.0]
                  for g in gals])
    with np.errstate(all="ignore"):
        Zl = np.column_stack([np.log(P[:, n]), np.log(P[:, n + 1]), P[:, n + 2],
                              P[:, n + 3] / np.array([LK[g].distance_true for g in gals]), P[:, n + 4],
                              np.arcsinh(P[:, :n])])
    Zl[~np.all(np.isfinite(Zl), axis=1)] = np.array([0, 0, 45, 1, 1] + [0.1] * n)
    g0 = np.zeros(0)
    _, _, Z1 = c.total(g0, a.n_starts, a.nit, (Zl,))
    _, _, Z2 = c.total(g0, a.n_starts, a.nit, (Z1, Zl))
    _, _, Z3 = c.total(g0, 8, 3 * a.nit, (Z2,))
    _, _, Zw = c.total(g0, 1, 3 * a.nit, (Zl,))     # the table's own fit, polished (physical only if it already was)
    # degenerate solutions (e.g. rho0 ~ 1e12, rs ~ 1e-3 with a0 -> 1) have the same -logL but codelens several nats
    # apart, and the lowest -logL is not always the lowest DL: price each candidate, keep the lowest physical DL
    f = make_f(fcn)[1]
    best = [None] * len(gals)
    for Z in (Z3, Z1, Zw):
        for i, (l, cl, p) in enumerate(per_galaxy_price(c, Z)):
            if np.isfinite(l + cl) and verdict(f, p[:n])[0] == "OK" and (best[i] is None or l + cl < best[i][0] + best[i][1]):
                best[i] = (l, cl, p)
    return [b if b is not None else (np.inf, np.inf, np.full(n + 5, np.nan)) for b in best]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", nargs="+", required=True, help="positivity_bad_pairs*.csv files")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--n-starts", type=int, default=96, help="random starts per galaxy and round")
    p.add_argument("--nit", type=int, default=100, help="Levenberg-Marquardt iterations per start")
    p.add_argument("--controls", type=int, default=2, help="galaxies with a physical fit re-fitted as a check")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--best-run", default="mightee_best_fml")
    p.add_argument("--lib", default="mightee_best_library/core_maths")
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    a = p.parse_args()
    a.fn_library_dir = fn_dir = resolve_fn_dir(a.fn_library_dir)
    out_dir = a.out_dir or os.path.join(a.data_dir, "fitting", "output", f"output_{a.run_name}_rhoTrue", "ALLLOCAL_physical")
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]

    # work: (comp, function) -> {galaxy: source of the table fit}
    work = {}
    for path in a.pairs:
        for r in csv.DictReader(open(path, newline=""), delimiter=";"):
            work.setdefault((int(r["comp"]), r["function"]), {})[r["galaxy"]] = r["source"]
    done = set()
    for path in glob.glob(os.path.join(out_dir, "allocal_physical_*.csv")):
        for r in csv.DictReader(open(path, newline=""), delimiter=";"):
            if r["role"] == "bad":
                done.add((int(r["comp"]), r["function"], r["galaxy"]))
    todo = []
    for (comp, fcn), gs in sorted(work.items()):
        left = {g: s for g, s in gs.items() if (comp, fcn, g) not in done}
        if left:
            todo.append((comp, fcn, left))
    claims = os.path.join(out_dir, "claims")
    os.makedirs(claims, exist_ok=True)
    if rank == 0:
        print(f"{sum(len(v) for v in work.values())} pairs in {len(work)} functions; {len(todo)} functions with "
              f"{sum(len(t[2]) for t in todo)} pairs left; {size} ranks", flush=True)

    LK, out = {}, os.path.join(out_dir, f"allocal_physical_{os.uname().nodename}_{os.getpid()}_{int(time.time())}.csv")
    for comp, fcn, left in todo:
        key = hashlib.md5(f"{comp};{fcn};{','.join(sorted(left))}".encode()).hexdigest()[:16]
        try:
            os.close(os.open(os.path.join(claims, f"{comp}_{key}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            n, f = make_f(fcn)
            # the table fits of the bad galaxies (their own source) and of candidate controls (production)
            by_src = {}
            for g, s in left.items():
                by_src.setdefault(s, []).append(g)
            by_src.setdefault("production", []).extend([g for g in galaxies if g not in left][:20])
            old = {}
            for src, gs in by_src.items():
                lib, run = (a.lib, a.best_run) if src == "best" else (fn_dir, a.run_name)
                for (s, g), v in read_fits(a.data_dir, run, comp, lib_rows(lib, comp, {fcn}), gs).items():
                    old[g] = dict(v, source=src)
            ctrl = [g for g in galaxies if g not in left and g in old and verdict(f, old[g]["p"][:n])[0] == "OK"][:a.controls]
            gals = sorted(left) + ctrl
            for g in gals:
                if g not in LK:
                    LK[g] = MIGHTEELikelihood(data_file=a.data_file, name=g, run_name=f"physical_{g}", data_dir=os.getcwd(),
                                              use_physical_scale=True, fn_library_dir=fn_dir, fit_ml=True)
            res = refit(fcn, gals, old, LK, a, seed=int(key[:8], 16) % 2**31)
        except Exception as err:          # one bad function must not kill the other ranks
            print(f"FAILED comp={comp} {fcn}: {err!r}", flush=True)
            continue
        sec = round(time.time() - t0, 1)
        rows = []
        for g, (nll, cl, pp) in zip(gals, res):
            v, x0 = verdict(f, pp[:n]) if np.isfinite(nll) else ("NO_FIT", np.nan)
            if v != "OK":                 # no physical fit found: the function is not physical in this galaxy
                nll = cl = np.inf
            o = old.get(g, {})
            ov = verdict(f, o["p"][:n])[0] if o else ""
            rows.append([comp, fcn, g, "bad" if g in left else "control", f"{nll:.6f}", f"{cl:.6f}", f"{nll + cl:.6f}",
                         ",".join(f"{x:.17g}" for x in pp), v, "" if np.isnan(x0) else f"{x0:.3g}",
                         o.get("source", ""), f"{o.get('nll', np.nan):.6f}", f"{o.get('codelen', np.nan):.6f}", ov, sec])
        new = not os.path.exists(out)
        with open(out, "a", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            if new:
                w.writerow(FIELDS)
            w.writerows(rows)
        nb = [r for r in rows if r[3] == "bad"]
        ok = sum(r[8] == "OK" for r in nb)
        d_old = sum(float(r[6]) - float(r[11]) - float(r[12]) for r in nb if r[8] == "OK")
        ctl = " ".join(f"{r[2]}:{float(r[6]) - float(r[11]) - float(r[12]):+.2f}" for r in rows if r[3] == "control")
        print(f"comp={comp} {fcn}: {ok}/{len(nb)} galaxies with a physical fit, DL change {d_old:+.2f}"
              f"{' (some galaxies have NO physical fit)' if ok < len(nb) else ''}; controls {ctl or '-'}  {sec}s", flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
