"""
Does stage 2 (galaxy_params_polish, Nelder-Mead, maxiter 500) still converge now
that f_ml is a third galaxy parameter? For each (galaxy, function) this runs the
production optimiser (test_all.optimise_fun_direct_nm, fit_ml=True) and then an
independent multi-start search of the same loss (include_priors=True, all of
shape, rho0, rs, Inc, D, f free), from the production point, from it with f
reset to 1, and from 10 random perturbations of it. Positive gap = production
stopped above an optimum the independent search found.

    python check_fml_convergence.py fit --workers 2     # resumable, ~/mightee_fml_test/convergence.jsonl
    python check_fml_convergence.py summary
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"
OUT = os.path.expanduser("~/mightee_fml_test/convergence.jsonl")

FUNCTIONS = [
    "1/(x**2 + x)",           # ESR #1
    "1/(x*(x + 1/x))",        # ESR #2
    "1/(x**2 + 1/x)",         # ESR #3
    "1/(x*(x + 1)**2)",       # NFW
    "1/((x + 1)*(x**2 + 1))", # Burkert
    "pow(x, a0)",             # one shape parameter
    "1/(x*(a0 + x))",         # one shape parameter, degenerate with rs
]
# spread of N, sigma_frac, v_bar > v_obs, degenerate and strongly gas-dominated cases
GALAXIES = [
    "J022051.5-045703", "J022128.8-042448", "J033105.02-280324.9", "MGTH_J095717.1+020853",
    "J095923.2+024137", "J100055.2+022344", "ID_945_62011", "J022447.5-044645",
    "J021719.4-052851", "J033235.04-275533.6", "J100259.0+022035", "J032921.12-280800.5",
]
N_RANDOM = 10


def check_one(task):
    galaxy, fcn = task
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    import numpy as np
    import jax.numpy as jnp
    from scipy.optimize import minimize
    import fit_standard_profiles as fsp
    import esr.fitting.test_all as test_all
    from esr.fitting.dm_likelihood import MIGHTEELikelihood
    from combine_all_galaxies import resolve_fn_dir

    lk = MIGHTEELikelihood(data_file=DATA_FILE, name=galaxy, run_name="fml_check",
                           use_physical_scale=True, fn_library_dir=resolve_fn_dir(None), fit_ml=True)
    out = {"galaxy": galaxy, "fcn": fcn, "n": int(len(lk.xvar)), "sigma_frac": lk.sigma_frac_ml}
    try:
        res = test_all.optimise_fun_direct_nm(fcn, lk, **fsp.FIT_KWARGS)
        chi2, full, inc, d, f = res[0], res[1], res[5], res[6], res[9]
        nshape = lk.nparam_shape
        _, eq, integrated = lk.run_sympify(fcn, tmax=5, try_integration=False)
        eq_numpy = test_all.lambdify_equation(eq, nshape)
        loss = lk.get_loss(eq_numpy, integrated, value="evaluate", include_priors=True)

        # internal coordinates: shape linear, ln rho0, ln rs, Inc, D/D_true, f
        shape = np.asarray(full[:nshape], dtype=float)
        rho0, rs = float(full[fsp.MAX_FUN_PARAMS]), float(full[fsp.MAX_FUN_PARAMS + 1])

        def to_phys(q):
            return np.concatenate([q[:nshape], np.exp(q[nshape:nshape + 2]),
                                   [q[nshape + 2], q[nshape + 3] * lk.distance_true, q[nshape + 4]]])

        def obj(q):
            v = float(loss(jnp.asarray(to_phys(q)), lk.xvar, lk.yvar, lk.yerr_lo, lk.yerr_hi))
            return v if np.isfinite(v) else 1e30

        q0 = np.concatenate([shape, np.log([rho0, rs]), [inc, d / lk.distance_true, f]])
        prod = obj(q0)
        rng = np.random.default_rng(0)
        starts = [q0, np.concatenate([q0[:-1], [1.0]])]
        for _ in range(N_RANDOM):
            q = q0.copy()
            q[:nshape] += rng.normal(0, 0.5, nshape) * np.maximum(np.abs(q0[:nshape]), 0.1)
            q[nshape:nshape + 2] += rng.normal(0, 1.0, 2)
            q[nshape + 2] = np.clip(q0[nshape + 2] + rng.normal(0, 10), 2, 88)
            q[nshape + 3] *= np.exp(rng.normal(0, 0.05))
            q[nshape + 4] = max(1.0 + rng.normal(0, 2 * lk.sigma_frac_ml), 0.05)
            starts.append(q)
        best = None
        for q in starts:
            r = minimize(obj, q, method="Nelder-Mead",
                         options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-8, "fatol": 1e-10, "adaptive": True})
            r = minimize(obj, r.x, method="Powell", options={"maxiter": 20000, "xtol": 1e-8, "ftol": 1e-12})
            if best is None or r.fun < best.fun:
                best = r
        bp = to_phys(best.x)
        out.update(prod_chi2=float(chi2), prod_loss_at_point=prod, indep=float(best.fun),
                   gap=float(chi2 - best.fun), f_prod=float(f), f_indep=float(bp[-1]),
                   inc_prod=float(inc), inc_indep=float(bp[nshape + 2]), error="")
    except Exception as e:
        out.update(error=f"{type(e).__name__}: {e}")
    return out


def cmd_fit(a):
    import multiprocessing as mp
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = {(r["galaxy"], r["fcn"]) for r in map(json.loads, open(OUT))}
    todo = [(g, f) for g in GALAXIES for f in FUNCTIONS if (g, f) not in done]
    print(f"{len(todo)} fits to do", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool, open(OUT, "a") as fo:
        for k, r in enumerate(pool.imap_unordered(check_one, todo), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(f"{k}/{len(todo)} {r['galaxy']:<24} {r['fcn']:<24} gap {r.get('gap')} {r['error']}", flush=True)


def cmd_summary(a):
    import numpy as np
    import pandas as pd
    df = pd.DataFrame(map(json.loads, open(OUT)))
    bad = df[df.error != ""]
    ok = df[df.error == ""]
    print(f"{len(ok)} fits, {len(bad)} errors")
    for _, r in bad.iterrows():
        print(f"  ERROR {r.galaxy} {r.fcn}: {r.error}")
    print(f"production point re-evaluated vs returned chi2: max |diff| {np.abs(ok.prod_loss_at_point - ok.prod_chi2).max():.2e}")
    for thr in (0.01, 0.1, 0.5, 1.0):
        print(f"  gap > {thr}: {(ok.gap > thr).sum()}")
    print(f"  gap: median {ok.gap.median():+.4f}, max {ok.gap.max():+.3f}, sum {ok.gap.sum():+.3f}")
    print("\nby function (max gap, n gap > 0.1):")
    print(ok.groupby("fcn").gap.agg(["max", lambda s: (s > 0.1).sum()]).round(3).to_string())
    print("\nlargest gaps:")
    cols = ["galaxy", "fcn", "n", "gap", "f_prod", "f_indep", "inc_prod", "inc_indep"]
    print(ok.sort_values("gap", ascending=False)[cols].head(12).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "summary"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    (cmd_fit if a.step == "fit" else cmd_summary)(a)


if __name__ == "__main__":
    main()
