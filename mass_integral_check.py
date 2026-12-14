"""Enclosed-mass error of the fits in the top N of a ranking table.

For every galaxy fit used by a table row, at the fit's own parameters [shape, rho0, rs, Inc, D, f]:
  M_pipe   the mass of the original production pipeline (trapezoid on the dense grid add_points, from r ~ 1e-6 kpc)
  M_true   the mass of esr/fitting/mass_integral.py (Simpson in ln r from 1e-40 r_1 with Richardson extrapolation and an
           analytic power-law tail; nan if not resolved)
  dnll     -logL with M_true minus -logL with M_pipe, at fixed parameters
  DIVERGES the mass is infinite (inner slope of rho <= -3)
All-local rows use the fit the table used (own fit, or the physical re-fit with --refits). Global/local rows: only the
inner slope of f with the global shape parameters is reported (STEEP if steeper than -2 at u = 1e-10).

  python3 mass_integral_check.py --table all-local --suffix _no_nested_pow_no_xpowx_physical --refits $R --fn-library-dir $FULL [--min-points 5]
  python3 mass_integral_check.py --table combined --suffix _no_nested_pow_no_xpowx_physical --fn-library-dir $FULL
Output: mass_integral<suffix>.csv next to each table (one line per row), and mass_integral_pairs<suffix>.csv
(every galaxy fit with |dnll| > --tol or DIVERGES).
"""
import argparse, csv, os, types
import numpy as np
import astropy.constants
import astropy.units as apu
import esr.fitting.dm_likelihood as dl
from combine_all_galaxies import DATA_FILE, galaxy_subsets
from positivity_check import make_f, verdict, source_of, load_fits, load_refits
from esr.fitting.mass_integral import mass_grid, mass_terms_either

G = astropy.constants.G.to(apu.kpc * (apu.km / apu.s) ** 2 / apu.Msun).value


def galaxy_grid(data_file, g):
    """observed radii, data, and the pipeline's dense integration grid of galaxy g (as run_sympify builds it)"""
    d = dl.MIGHTEELikelihood._load_galaxy_data(None, data_file, g)
    ns = types.SimpleNamespace(G=G)
    ns._add_points_adaptive = lambda *a, **k: dl.MIGHTEELikelihood._add_points_adaptive(ns, *a, **k)
    ns._add_points_fixed = lambda *a, **k: dl.MIGHTEELikelihood._add_points_fixed(ns, *a, **k)
    R = np.asarray(dl.MIGHTEELikelihood.add_points(ns, d["R"], y=d["Vobs"], yerr=np.minimum(d["e_Vobs_lo"], d["e_Vobs_hi"])))
    return d, R


def masses(f, shape, rho0, rs, r_obs, r_dense):
    """(M_pipe, M_true, diverges) at r_obs"""
    with np.errstate(all="ignore"):
        fd = np.broadcast_to(np.asarray(f(r_dense / rs, *shape), float), r_dense.shape)
        y = 4 * np.pi * r_dense ** 2 * rho0 * fd
        cum = np.concatenate([[0.0], np.cumsum(np.diff(r_dense) * 0.5 * (y[1:] + y[:-1]))])
        m_pipe = np.interp(r_obs, r_dense, cum)
        # same integral as the fits (esr/fitting/mass_integral.py): Simpson in ln r from 1e-40 r_1, Richardson,
        # analytic power-law tail below; diverges only for an inner slope <= -3; nan if not resolved
        r, W, W2, _ = mass_grid(np.asarray(r_obs, float))
        fr = rho0 * np.broadcast_to(np.asarray(f(r / rs, *shape), float), r.shape)
        fa = (rho0 * np.broadcast_to(np.asarray(f.alt(r / rs, *shape), float), r.shape)
              if getattr(f, "alt", None) is not None else None)
        m_true, diverges, unresolved = mass_terms_either(fr, fa, W, W2, r, xp=np)
        diverges = bool(diverges)
        if bool(unresolved) and not diverges:
            m_true = np.full(len(r_obs), np.nan)
    return m_pipe, m_true, diverges


def nll(d, m, r_obs, Inc, D, fml):
    """split-normal -logL of the data for enclosed mass m (as get_pred + neg_log_asymmetric_gaussian)"""
    ratio2 = (np.sin(np.deg2rad(Inc)) / np.sin(np.deg2rad(d["inc_true"]))) ** 2
    vbar2 = d["Vbar"] ** 2 + ((fml - 1.0) * d["Vstar"] ** 2 if d["Vstar"] is not None else 0.0)
    v = np.sqrt(np.maximum(ratio2 * ((D / d["distance_true"]) * vbar2 + G * m / r_obs), 0.0))
    s = np.where(v >= d["Vobs"], d["e_Vobs_hi"], d["e_Vobs_lo"])
    return float(np.sum(0.5 * ((d["Vobs"] - v) / s) ** 2))


def check_fit(f, n, p, d, R):
    """(dnll, max relative mass error, diverges) for one galaxy fit p = [shape (n), rho0, rs, Inc, D, f]"""
    shape, rho0, rs, Inc, D, fml = p[:n], p[n], p[n + 1], p[n + 2], p[n + 3], p[n + 4]
    s = D / d["distance_true"]
    r_obs, r_dense = d["R"] * s, R * s
    mp, mt, div = masses(f, shape, rho0, rs, r_obs, r_dense)
    if div:
        return np.inf, np.inf, True
    if not (np.all(np.isfinite(mp)) and np.all(np.isfinite(mt))):
        return np.nan, np.nan, False
    err = float(np.max(np.abs(mp / np.where(mt != 0, mt, np.nan) - 1))) if np.any(mt != 0) else 0.0
    return nll(d, mt, r_obs, Inc, D, fml) - nll(d, mp, r_obs, Inc, D, fml), err, False


def chosen(own, rf, f, n):
    """parameters of the fit a _physical table uses for this galaxy (rule of apply_physical_all_local.py)"""
    if rf is None:
        return own["p"] if own is not None else None
    new_nll, new_cl = float(rf["negloglike"]), float(rf["codelen"])
    new_ok = np.isfinite(new_nll) and np.isfinite(new_cl)
    p_new = np.array([float(t) for t in rf["params"].split(",")]) if new_ok else None
    if own is not None and verdict(f, own["p"][:n])[0] == "OK":
        return p_new if new_ok and new_nll + new_cl < own["nll"] + own["codelen"] else own["p"]
    return p_new


def inner_slope(f, p):
    with np.errstate(all="ignore"):
        u = np.array([1e-10, 1.1e-10])
        v = np.asarray(f(u, *p), float)
        return float(np.diff(np.log(v))[0] / np.diff(np.log(u))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--priors", default="katz_physics_2,kn_tuned_physics_3")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--run-name", default="mightee_fml")
    ap.add_argument("--best-run", default="mightee_best_fml")
    ap.add_argument("--lib", default="mightee_best_library/core_maths")
    ap.add_argument("--suffix", default="_no_nested_pow_no_xpowx_physical")
    ap.add_argument("--min-points", type=int, default=None)
    ap.add_argument("--table", choices=["combined", "all-local"], default="all-local")
    ap.add_argument("--refits", default=None, help="physical_all_local.py results (for the _physical tables)")
    ap.add_argument("--tol", type=float, default=0.1, help="|dnll| per galaxy above which a fit is listed")
    ap.add_argument("--data-file", default=DATA_FILE)
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--data-dir", default=os.getcwd())
    ap.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    a = ap.parse_args()
    if not a.fn_library_dir:
        raise SystemExit("give --fn-library-dir (full library)")
    mp = f"_minpts{a.min_points}" if a.min_points else ""
    base = os.path.join(a.data_dir, "fitting", "output", f"output_{a.final_run}_rhoTrue")
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    if a.min_points:
        galaxies = galaxy_subsets(galaxies, a.data_file, [a.min_points])[1][1]
    sub = (lambda pr: f"MIXED{mp}_{pr}") if a.table == "combined" else (lambda pr: f"FNPRIOR_{pr}{mp}")
    tname = "combined_ranking" if a.table == "combined" else "global_final_all_comps"

    tables = {}
    for prior in a.priors.split(","):
        p = os.path.join(base, sub(prior), f"{tname}{a.suffix}.dat")
        rows = [r for _, r in zip(range(a.top), csv.reader(open(p, newline=""), delimiter=";"))]
        if a.table == "all-local":
            tables[prior] = [[r[0], r[1], r[2], r[3], "all-local", "", "", r[7] if len(r) > 7 else ""] for r in rows]
        else:
            tables[prior] = [[r[0], r[1], r[2], r[3], r[7], r[8], r[9], r[10] if len(r) > 10 else ""] for r in rows]
    need = {}
    for rows in tables.values():
        for r in rows:
            if r[4].strip() == "all-local":
                need.setdefault((int(r[2]), source_of(r[7])), set()).add(r[1].strip())
    fits = load_fits(need, galaxies, a) if need else {}
    refits = load_refits(a.refits)
    grids = {g: galaxy_grid(a.data_file, g) for g in galaxies}
    print(f"{len(grids)} galaxy grids built", flush=True)

    cache, done = {}, {}
    for prior, rows in tables.items():
        out, pairs = [], []
        for r in rows:
            rank, fcn, comp, DL, typ = int(r[0]), r[1].strip(), int(r[2]), float(r[3]), r[4].strip()
            if fcn not in cache:
                cache[fcn] = make_f(fcn)
            n, f = cache[fcn]
            if typ == "global/local":
                gi = [int(j) for j in r[5].split(",")]
                if sorted(gi) != list(range(n)):
                    out.append([rank, typ, fcn, comp, f"{DL:.2f}", "", "", "", "", "UNCHECKED (local shape)"])
                    continue
                p = np.zeros(n)
                p[gi] = [float(t) for t in r[6].split(",")]
                s = inner_slope(f, p)
                out.append([rank, typ, fcn, comp, f"{DL:.2f}", "", "", "", f"{s:.2f}",
                            "STEEP" if s < -2 else ("OK" if np.isfinite(s) else "UNCHECKED")])
                continue
            src = source_of(r[7])
            tot, worst, ndiv, nbad, nchk = 0.0, 0.0, 0, 0, 0
            for g in galaxies:
                key = (comp, src, fcn, g)
                if key not in done:
                    p = chosen(fits.get(key), refits.get((comp, fcn, g)), f, n)
                    done[key] = check_fit(f, n, np.asarray(p, float), *grids[g]) if p is not None else None
                res = done[key]
                if res is None:
                    continue
                dn, err, div = res
                nchk += 1
                if div:
                    ndiv += 1
                    pairs.append([comp, fcn, g, "DIVERGES", "", ""])
                    continue
                if np.isfinite(dn):
                    tot += dn
                    worst = max(worst, err)
                    if abs(dn) > a.tol:
                        nbad += 1
                        pairs.append([comp, fcn, g, "WRONG_MASS", f"{dn:.3f}", f"{err:.3g}"])
            v = "DIVERGES" if ndiv else ("WRONG_MASS" if nbad else "OK")
            out.append([rank, typ, fcn, comp, f"{DL:.2f}", f"{tot:.3f}", f"{worst:.3g}", f"{nbad + ndiv}/{nchk}", "", v])
        d = os.path.join(base, sub(prior))
        path = os.path.join(d, f"mass_integral{a.suffix}.csv")
        with open(path, "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            w.writerow(["rank", "type", "function", "comp", "DL", "dnll_sum", "max_rel_mass_err", "galaxies_bad",
                        "inner_slope_global", "verdict"])
            w.writerows(out)
        with open(os.path.join(d, f"mass_integral_pairs{a.suffix}.csv"), "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            w.writerow(["comp", "function", "galaxy", "verdict", "dnll", "max_rel_mass_err"])
            w.writerows(pairs)
        cnt = {k: sum(o[9].startswith(k) for o in out) for k in ("OK", "WRONG_MASS", "DIVERGES", "STEEP", "UNCHECKED")}
        print(f"\n=== {prior}{mp}: top {len(out)}: " + ", ".join(f"{k} {v}" for k, v in cnt.items()))
        print(f"  {'rank':>4}  {'type':12s} {'DL':>8s}  {'verdict':10s} {'dnll_sum':>9s} {'max_err':>8s} {'bad':>7s}  function")
        for o in out:
            if o[0] < 30 or o[9] not in ("OK",):
                print(f"  {o[0]:4d}  {o[1]:12s} {o[4]:>8s}  {o[9]:10s} {o[5]:>9s} {o[6]:>8s} {o[7]:>7s}  {o[2]}"
                      + (f"  (inner slope {o[8]})" if o[8] else ""))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
