"""
How much would the parameter codelen change if match.py used the full Fisher
(1/2 log det F) instead of its diagonal (sum 1/2 log F_ii)?

For one function, at every galaxy's stored best fit, recompute the joint
Hessian of -logL (shape params, rho0, rs, Inc, D; priors included -- the
same matrix match.compute_function_codelen builds) and report, over the
parameters ESR actually charges (finite Delta below |theta|):

    correction = 1/2 sum log F_ii - 1/2 log det F = -1/2 log det R  >= 0

where R is the Fisher's correlation matrix. This is how many nats the
diagonal overcharges for correlations; it does not depend on units or on
log vs linear parameters. Also flags where det F would be a problem:

    not_pd   R has an eigenvalue <= 0: saddle / not a minimum, det F unusable
    ridge    smallest eigenvalue of R < RIDGE_TOL: (near-)unconstrained
             combination; -1/2 log det R blows up, det F would need a floor
    fallback the stored Delta is not sqrt(12/F_ii) (integral fallback or
             cap used by match.py), so the Fisher was not what was charged

Usage:
    python det_vs_diag.py --fcn-string "1/(x**2 + x)" --comp 6 \
        --results-dir fitting/output/output_mightee_rhoTrue
"""
import argparse
import os

import numpy as np
import pandas as pd

RIDGE_TOL = 1e-6
DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fcn-string", default="1/(x**2 + x)")
    p.add_argument("--comp", type=int, default=6)
    p.add_argument("--results-dir", default="fitting/output/output_mightee_rhoTrue")
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--out-dir", default="posterior_check_output")
    return p.parse_args()


def main():
    args = _parse_args()
    from combine_all_galaxies import resolve_fn_dir
    fn_dir = resolve_fn_dir(args.fn_library_dir)
    os.environ["ESR_FUNCTION_LIBRARY_DIR"] = fn_dir
    import jax.numpy as jnp
    import plot_posterior_hmc as hmc
    import esr.fitting.match as match_mod

    grid = hmc.grid
    grid.COMP = args.comp
    grid.RESULTS_DIR = args.results_dir
    fcn_index = grid.find_fcn_index(args.fcn_string, comp=args.comp)
    with open(grid.GALAXY_NAMES_FILE) as f:
        galaxies = [l.strip() for l in f if l.strip()]

    rows = []
    for g in galaxies:
        row = grid.load_galaxy_row(g, fcn_index=fcn_index)
        if row is None:
            continue
        L = hmc.MIGHTEELikelihood(data_file=args.data_file, name=g, run_name=f"det_vs_diag/{g}",
                                  data_dir=os.getcwd(), use_physical_scale=True, fn_library_dir=fn_dir)
        _, eq, integ = L.run_sympify(args.fcn_string, tmax=60, try_integration=False)
        nshape = L.nparam_shape
        eqn = match_mod.make_lambdified_eq(eq, nshape)
        M = hmc.MAX_FUN_PARAM
        theta = np.concatenate([row["params"][:nshape], row["params"][M:M + 2], [row["inc"], row["d"]]])
        delta = np.concatenate([row["deltas"][:nshape], row["deltas"][M:M + 2], [np.nan, np.nan]])
        H = np.asarray(L.get_loss(eqn, integ, value="hessian", include_priors=True)(
            jnp.asarray(theta), L.xvar, L.yvar, L.yerr_lo, L.yerr_hi), dtype=float)

        # Charged = what match.py actually paid full price for. Inc/D's Delta
        # isn't in the row, so they count whenever their F_ii is usable.
        diag = np.diag(H)
        ok = np.isfinite(diag) & (diag > 0)
        charged = ok & (~np.isfinite(delta) | (delta < np.abs(theta)))
        charged &= ~(np.isfinite(delta) & (delta >= np.abs(theta)))
        idx = np.where(charged)[0]
        fisher_delta = np.sqrt(12.0 / diag[:len(delta)], where=ok, out=np.full(len(delta), np.nan))
        fallback = bool(np.any(np.isfinite(delta) & ok & (np.abs(delta / fisher_delta - 1) > 0.05)
                               & (delta < np.abs(theta))))

        out = {"galaxy": g, "n_data": len(L.xvar), "n_charged": len(idx), "fallback": fallback}
        if len(idx) >= 2 and np.all(np.isfinite(H[np.ix_(idx, idx)])):
            s = 1.0 / np.sqrt(diag[idx])
            R = H[np.ix_(idx, idx)] * np.outer(s, s)
            ev = np.linalg.eigvalsh(R)
            out.update({"min_eig_R": float(ev.min()),
                        "not_pd": bool(ev.min() <= 0),
                        "ridge": bool(0 < ev.min() < RIDGE_TOL)})
            out["correction"] = float(-0.5 * np.sum(np.log(ev))) if ev.min() > 0 else np.nan
            # the rho0-rs pair on its own
            k = [i for i, j in enumerate(idx) if j in (nshape, nshape + 1)]
            if len(k) == 2:
                rho = R[k[0], k[1]]
                out["rho_rho0_rs"] = float(rho)
        else:
            out.update({"min_eig_R": np.nan, "not_pd": False, "ridge": False, "correction": 0.0})
        rows.append(out)
        print(f"{g:<24} N={out['n_data']:>2}  corr={out.get('correction', np.nan):7.2f}  "
              f"min_eig={out['min_eig_R']:.2e}  not_pd={out['not_pd']}  ridge={out['ridge']}  "
              f"fallback={fallback}", flush=True)

    d = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"comp{args.comp}_{hmc.safe_fcn_name(args.fcn_string)}"
    csv = os.path.join(args.out_dir, f"det_vs_diag_{tag}.csv")
    d.to_csv(csv, index=False)

    good = d[~d.not_pd & ~d.ridge & ~d.fallback & d.correction.notna()]
    lines = [
        f"{args.fcn_string} (comp {args.comp}), {len(d)} galaxies, results from {args.results_dir}",
        f"  usable (positive definite, no ridge, no fallback): {len(good)}",
        f"    total overcharge of the diagonal: {good.correction.sum():.2f} nats "
        f"(median {good.correction.median():.2f}, max {good.correction.max():.2f})",
        f"  not positive definite (det F unusable): {int(d.not_pd.sum())}",
        f"  ridge (min eigenvalue of R < {RIDGE_TOL:g}, det F needs a floor): {int(d.ridge.sum())}",
        f"  integral fallback / cap used by match.py: {int(d.fallback.sum())}",
    ]
    if "rho_rho0_rs" in d:
        lines.append(f"  |corr(rho0, rs)| median {d.rho_rho0_rs.abs().median():.3f}, "
                     f"> 0.99 in {int((d.rho_rho0_rs.abs() > 0.99).sum())} galaxies")
    text = "\n".join(lines)
    print("\n" + text + f"\n\nPer-galaxy table: {os.path.abspath(csv)}")
    with open(os.path.join(args.out_dir, f"det_vs_diag_{tag}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
