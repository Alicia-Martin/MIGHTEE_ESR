"""Compare the fits of equivalent functions (e.g. 1/(x**2 + x), 1/(x*(x + 1)), 1/(x**2 + 2*x)),
galaxy by galaxy:

  1. read each function's saved fit (codelen_matches_comp{N}.dat, best sign variant);
  2. re-evaluate -logL at the saved parameters (self-check);
  3. find A, B with g(u) = A f(B u), so that both forms give the same curves;
  4. map the best fit into every other form and evaluate it there: if it reproduces the best
     -logL, the worse form is an optimiser failure, not a model difference;
  5. report where the fits differ (rs, rho0, Inc, D, Nconv, Niter);
  6. report the part of the difference due to sum(log sigma_side) of the asymmetric errors.

Usage:
    python compare_equivalent_fits.py --fits "6:1/(x**2 + x)" "8:1/(x*(x + 1))" "8:1/(x**2 + 2*x)"
    python compare_equivalent_fits.py --fits "6:1/(x**2 + x)" "7:1/(x**2 + x)" --rho-tag rhoTrue

Writes <out-root>/GLOBAL/equivalent_fits_<tag>.csv (one row per galaxy).
"""
import argparse
import csv
import os
import re
from itertools import islice

import numpy as np
import jax.numpy as jnp
from scipy.optimize import minimize_scalar

from esr.fitting.dm_likelihood import MIGHTEELikelihood
from esr.fitting.test_all import lambdify_equation
from esr.generation import simplifier

# ESR function library: $ESR_FUNCTION_LIBRARY_DIR if set, else
# <repo>/function_library/core_maths.
FN_DIR = os.environ.get("ESR_FUNCTION_LIBRARY_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "function_library", "core_maths")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GALAXY_FILE = os.path.join(BASE_DIR, "galaxy_names.txt")
DATA_FILE = os.path.join(BASE_DIR, "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt")
MAX_FUN_PARAM = 4
TOL = 0.01  # -logL difference treated as "the same"


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fits", nargs="+", required=True, help='"comp:function" for each form; the first is the '
                    "reference for the equivalence check.")
    p.add_argument("--rho-tag", default="rhoTrue", choices=["rhoTrue", "rhoFalse"])
    p.add_argument("--run-name", default="mightee")
    p.add_argument("--out-root", default=None)
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR", FN_DIR))
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--n-show", type=int, default=15, help="Galaxies to print (largest differences first).")
    p.add_argument("--csv-out", default=None)
    return p.parse_args()


def _dat_path(out_root, galaxy, comp):
    return os.path.join(out_root, galaxy, f"comp{comp}", f"codelen_matches_comp{comp}.dat")


def _read_rows(path, rows):
    """Only the requested (0-based) rows -- comp 8+ files are too big to load whole per galaxy."""
    wanted = sorted(set(rows))
    out = {}
    with open(path) as f:
        pos = 0
        for r in wanted:
            line = next(islice(f, r - pos, None))
            out[r] = np.array(line.split(), dtype=float)
            pos = r + 1
    return out


def choose_rows(fits, galaxies, out_root, fn_dir):
    """Per fit: the matching row (sign variant) with the lowest summed DL."""
    chosen = []
    for comp, fcn in fits:
        with open(os.path.join(fn_dir, f"compl_{comp}", f"all_equations_{comp}.txt")) as f:
            all_fcn = [l.strip() for l in f]
        aifeyn = np.atleast_1d(np.genfromtxt(os.path.join(fn_dir, f"compl_{comp}", f"aifeyn_{comp}.txt")))
        rows = [i for i, s in enumerate(all_fcn) if s.replace(" ", "") == fcn.replace(" ", "")]
        if not rows:
            raise SystemExit(f"{fcn!r} not found in compl_{comp}/all_equations_{comp}.txt")
        per_gal = {g: _read_rows(_dat_path(out_root, g, comp), rows) for g in galaxies}
        DL = {r: sum(per_gal[g][r][0] + per_gal[g][r][1] for g in galaxies) + aifeyn[r] for r in rows}
        finite = [r for r in rows if np.isfinite(DL[r])]
        if not finite:
            raise SystemExit(f"{fcn!r} (comp{comp}) has no finite-DL variant over these galaxies")
        best = min(finite, key=DL.get)
        print(f"comp{comp} {fcn}: {len(rows)} variant rows, using row {best} (summed DL {DL[best]:.2f})")
        chosen.append({"comp": comp, "fcn": fcn, "row": best, "DL": DL[best],
                       "data": {g: per_gal[g][best] for g in galaxies}})
    return chosen


def find_rescaling(f, g):
    """A, B with g(u) = A f(B u) on u in [1e-2, 1e2]; returns (A, B, rms residual in log)."""
    u = np.logspace(-2, 2, 400)
    log_g = np.log(np.abs(np.asarray(g(jnp.asarray(u)), dtype=float)))

    def resid(log10B):
        log_f = np.log(np.abs(np.asarray(f(jnp.asarray(u * 10 ** log10B)), dtype=float)))
        d = log_g - log_f
        d = d[np.isfinite(d)]
        return np.std(d) if d.size > 50 else np.inf, (np.mean(d) if d.size else np.nan)

    grid = np.linspace(-3, 3, 601)
    errs = [resid(t)[0] for t in grid]
    t0 = grid[int(np.argmin(errs))]
    res = minimize_scalar(lambda t: resid(t)[0], bounds=(t0 - 0.02, t0 + 0.02), method="bounded",
                          options={"xatol": 1e-10})
    rms, mean = resid(res.x)
    return float(np.exp(mean)), float(10 ** res.x), float(rms)


def main():
    args = _parse_args()
    use_physical_scale = args.rho_tag == "rhoTrue"
    if not use_physical_scale:
        raise SystemExit("The rescaling check needs rho0/rs (rhoTrue).")
    n_extra = 2
    mpt = MAX_FUN_PARAM + n_extra
    out_root = args.out_root
    if out_root is None:
        out_root = os.path.join(BASE_DIR, "output_glamdring", f"output_{args.run_name}_{args.rho_tag}")
        if not os.path.isdir(out_root):
            out_root = os.path.join(BASE_DIR, "fitting", "output", f"output_{args.run_name}_{args.rho_tag}")
    print(f"Reading fits from: {out_root}")

    fits = []
    for spec in args.fits:
        comp, fcn = spec.split(":", 1)
        fits.append((int(comp), fcn.strip()))

    with open(GALAXY_FILE) as f:
        all_galaxies = [l.strip() for l in f if l.strip()]
    galaxies = [g for g in all_galaxies if all(os.path.exists(_dat_path(out_root, g, c)) for c, _ in fits)]
    if len(galaxies) < len(all_galaxies):
        print(f"Using the {len(galaxies)}/{len(all_galaxies)} galaxies with results for every requested comp.")

    chosen = choose_rows(fits, galaxies, out_root, args.fn_library_dir)
    names = [f"{c['fcn']} (comp{c['comp']})" for c in chosen]

    # Lambdified shapes (shared across galaxies) and equivalence vs. the reference.
    lk0 = MIGHTEELikelihood(data_file=args.data_file, name=galaxies[0], run_name="equiv_check",
                            use_physical_scale=True)
    for c in chosen:
        c["nshape"] = simplifier.count_params([c["fcn"]], MAX_FUN_PARAM)[0]
        _, eq, c["integrated"] = lk0.run_sympify(c["fcn"], try_integration=False)
        c["eq_numpy"] = lambdify_equation(eq, c["nshape"])

    print("\nEquivalence with the reference shape, g(u) = A f(B u):")
    ref = chosen[0]
    equivalent = ref["nshape"] == 0
    for c in chosen:
        if c["nshape"] or ref["nshape"]:
            c["A"], c["B"], c["rms"] = np.nan, np.nan, np.nan
            print(f"  {c['fcn']}: has free shape params -- rescaling check skipped")
            equivalent = False
            continue
        c["A"], c["B"], c["rms"] = find_rescaling(ref["eq_numpy"], c["eq_numpy"])
        exact = c["rms"] < 1e-6
        equivalent &= exact
        print(f"  {c['fcn']:24s} A={c['A']:.6g}  B={c['B']:.6g}  log-rms={c['rms']:.1e}  "
              f"{'EXACT rescaling' if exact else 'NOT a rescaling of the reference'}")
    # Fit i expressed in form k: rs_k = rs_i * B_k / B_i, rho0_k = rho0_i * A_i / A_k.

    rows_out = []
    for galaxy in galaxies:
        lk = MIGHTEELikelihood(data_file=args.data_file, name=galaxy, run_name="equiv_check",
                               use_physical_scale=True)
        yerr_hi = getattr(lk, "yerr_hi", lk.yerr_lo)
        fit = []
        for c in chosen:
            row = c["data"][galaxy]
            p = row[3:3 + mpt]
            fit.append({"nll": row[0], "shape": p[:c["nshape"]], "rho0": p[MAX_FUN_PARAM],
                        "rs": p[MAX_FUN_PARAM + 1], "inc": row[3 + 2 * mpt], "D": row[3 + 2 * mpt + 1],
                        "nconv": row[-3], "niter": row[-2]})
        i_best = int(np.argmin([f_["nll"] for f_ in fit]))

        rec = {"galaxy": galaxy, "n_points": len(np.asarray(lk.xvar))}
        for k, c in enumerate(chosen):
            # run_sympify sets the lk state get_loss traces with, so build and
            # use each form's loss before switching to the next form.
            lk.run_sympify(c["fcn"], try_integration=False)

            def loss_at(shape, rho0, rs, inc, D, c=c):
                fn = lk.get_loss(c["eq_numpy"], c["integrated"], value="evaluate", include_priors=True,
                                 fixed_galaxy_params=(inc, D))
                theta = jnp.asarray(np.concatenate([shape, [rho0, rs]]))
                return float(fn(theta, lk.xvar, lk.yvar, lk.yerr_lo, yerr_hi))

            f_ = fit[k]
            theta_own = jnp.asarray(np.concatenate([f_["shape"], [f_["rho0"], f_["rs"]]]))
            vpred = np.asarray(lk.get_pred(lk.xvar, theta_own, c["eq_numpy"], c["integrated"],
                                           D=f_["D"], Inc=f_["inc"]), dtype=float)
            above = vpred >= np.asarray(lk.yvar, dtype=float)
            rec[f"logsig_{k}"] = float(np.sum(np.log(np.where(above, yerr_hi, lk.yerr_lo))))
            rec[f"n_above_{k}"] = int(above.sum())
            rec[f"nll_{k}"] = f_["nll"]
            rec[f"selfcheck_{k}"] = loss_at(f_["shape"], f_["rho0"], f_["rs"], f_["inc"], f_["D"]) - f_["nll"]
            rec[f"nconv_{k}"], rec[f"niter_{k}"] = f_["nconv"], f_["niter"]
            rec[f"inc_{k}"], rec[f"D_{k}"] = f_["inc"], f_["D"]
            if equivalent:
                b = fit[i_best]
                rs_k = b["rs"] * c["B"] / chosen[i_best]["B"]
                rho0_k = b["rho0"] * chosen[i_best]["A"] / c["A"]
                rec[f"cross_{k}"] = loss_at(np.array([]), rho0_k, rs_k, b["inc"], b["D"]) - b["nll"]
                # Same optimum? ratio of this fit's rs/rho0 to the best fit mapped into this form.
                rec[f"rs_ratio_{k}"] = f_["rs"] / rs_k
                rec[f"rho0_ratio_{k}"] = f_["rho0"] / rho0_k
        rec["best"] = i_best
        rec["spread"] = max(f_["nll"] for f_ in fit) - min(f_["nll"] for f_ in fit)
        rows_out.append(rec)

    # ---- report
    K = len(chosen)
    spread = np.array([r["spread"] for r in rows_out])
    print(f"\n{len(galaxies)} galaxies. Summed -logL per form:")
    for k in range(K):
        nll = np.array([r[f"nll_{k}"] for r in rows_out])
        best = np.array([r[f"nll_{r['best']}"] for r in rows_out])
        worse = nll - best > TOL
        sc = np.abs([r[f"selfcheck_{k}"] for r in rows_out])
        print(f"  [{k}] {names[k]:32s} sum={nll.sum():10.3f}  worse than best in {worse.sum():3d} galaxies "
              f"(by {np.sum((nll - best)[worse]):.3f} in total)  self-check max|Δ|={np.nanmax(sc):.2e}")

    sc_all = np.nanmax(np.abs([[r[f"selfcheck_{k}"] for k in range(K)] for r in rows_out]))
    print("\nSelf-check (saved -logL vs. likelihood re-evaluated at the saved params):")
    print("  OK -- saved values are reproducible." if sc_all < 1e-3 else
          f"  MISMATCH up to {sc_all:.3g}: the saved -logL is not what the current likelihood gives at the "
          "saved params (different code version / stale files?). Fix that before comparing forms.")

    if equivalent:
        cross = np.nanmax(np.abs([[r[f"cross_{k}"] for k in range(K)] for r in rows_out]))
        print("\nCross-evaluation (best fit mapped into every other form):")
        print(f"  max |Δ -logL| = {cross:.2e} -> "
              + ("every form reaches the best -logL with the rescaled rho0/rs, so the forms are the SAME model "
                 "and the worse saved values are optimizer failures (different local optimum)."
                 if cross < 1e-3 else "the forms do NOT reproduce each other's best fit -- not equivalent "
                 "in practice (check the density-positivity penalty or the integration grid)."))
        n_diff = int(np.sum(spread > TOL))
        same_opt = [r for r in rows_out if r["spread"] <= TOL]
        diff_opt = [r for r in rows_out if r["spread"] > TOL]
        print(f"\n{n_diff}/{len(galaxies)} galaxies have forms differing by > {TOL} in -logL.")
        for label, grp in [("forms agree", same_opt), ("forms differ", diff_opt)]:
            if not grp:
                continue
            rs_dev = np.nanmedian([abs(r[f"rs_ratio_{k}"] - 1) for r in grp for k in range(K)])
            nconv = {k: np.median([r[f"nconv_{k}"] for r in grp]) for k in range(K)}
            print(f"  {label:13s} ({len(grp):3d} gal): median |rs/rs_best_mapped - 1| = {rs_dev:.2e}; "
                  f"median Nconv per form = {[round(nconv[k], 1) for k in range(K)]}")

    diff = [r for r in rows_out if r["spread"] > TOL]
    if diff:
        spread_raw = np.array([r["spread"] for r in diff])
        spread_clean = np.array([max(r[f"nll_{k}"] - r[f"logsig_{k}"] for k in range(K))
                                 - min(r[f"nll_{k}"] - r[f"logsig_{k}"] for k in range(K)) for r in diff])
        print("\nAsymmetric-error jump (sum of log sigma_side, which changes when the model crosses a point):")
        print(f"  in the {len(diff)} galaxies where forms differ: median spread {np.median(spread_raw):.3f} "
              f"-> {np.median(spread_clean):.3f} after removing the jump term "
              f"(sum {spread_raw.sum():.3f} -> {spread_clean.sum():.3f}).")
        if np.median(spread_clean) < 0.1 * np.median(spread_raw):
            print("  => the differences are the log(err_lo/err_hi) jump: the fits sit on different SIDES of "
                  "the data points, not at different optima. The likelihood is discontinuous at zero residual.")

    print("\nLargest differences (Δ = -logL - best; rs ratio = rs / best fit's rs mapped into that form; "
          "n-above = data points the model lies above):")
    hdr = f"{'galaxy':24s} {'npts':>4s}  " + "  ".join(f"[{k}] Δ / rs-ratio / Nconv / n-above" for k in range(K))
    print(hdr)
    for r in sorted(rows_out, key=lambda r: -r["spread"])[:args.n_show]:
        cells = []
        for k in range(K):
            d = r[f"nll_{k}"] - r[f"nll_{r['best']}"]
            ratio = r.get(f"rs_ratio_{k}", np.nan)
            cells.append(f"{d:8.3f} / {ratio:9.3g} / {r[f'nconv_{k}']:4.0f} / {r[f'n_above_{k}']}")
        print(f"{r['galaxy']:24s} {r['n_points']:4d}  " + "  ".join(cells))

    csv_out = args.csv_out or os.path.join(
        out_root, "GLOBAL", "equivalent_fits_" + "_vs_".join(
            re.sub(r"[^A-Za-z0-9]+", "", f"c{c}{s}")[:24] for c, s in fits) + ".csv")
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("\nForms: " + "; ".join(f"[{k}] {n}" for k, n in enumerate(names)))
    print(f"Saved per-galaxy table: {csv_out}")


if __name__ == "__main__":
    main()
