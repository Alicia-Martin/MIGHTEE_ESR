"""Equivalent forms of one function (e.g. 1/(x**2 + x) at comps 6, 7, 8, 1/(2*x**2 + x),
-1/(x + 1) + 1/x) should reach the same -logL in every galaxy once converged. This script reads,
for every form, galaxy and run, the -logL of the rows with exactly that variant string (lowest
if several rows have it) and shows where and in which run they differ.

Runs as in converge_best_functions.py: ':full' = run on the full library; the others on the
best-functions library; the best-of-runs run (--best-run) is added at the end.

    python3 check_equivalent_forms.py --lib $LIB --full-lib $FULL \
        --runs mightee_fml:full mightee_verify_fml mightee_verify10_fml mightee_verify30_fml \
        --forms '6;1/(x**2 + x)' '8;1/(x**2 + x)' '8;1/(2*x**2 + x)' '9;-1/(x + 1) + 1/x' '7;1/(x**2 + x)'
"""
import argparse
import os

import numpy as np
import pandas as pd


def lines(path):
    with open(path) as f:
        return [l.rstrip("\n").strip() for l in f]


def rows_of(lib, comp, fn):
    p = os.path.join(lib, f"compl_{comp}", f"all_equations_{comp}.txt")
    return [i for i, s in enumerate(lines(p)) if s == fn] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--full-lib", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--forms", nargs="+", required=True)
    ap.add_argument("--best-run", default="mightee_best_fml")
    ap.add_argument("--rho-tag", default="rhoTrue")
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--n-show", type=int, default=12)
    a = ap.parse_args()
    base = os.path.join(os.getcwd(), "fitting", "output")
    runs = [(r.split(":")[0], r.endswith(":full")) for r in a.runs] + [(a.best_run, False)]
    names = [n for n, _ in runs]
    gals = [g for g in lines(a.galaxy_file) if g]
    forms = []
    for s in a.forms:
        c, fn = s.split(";", 1)
        c, fn = int(c), fn.strip()
        forms.append((c, fn, rows_of(a.full_lib, c, fn), rows_of(a.lib, c, fn)))
        print(f"c{c} {fn:<24} rows: full library {forms[-1][2]}, best library {forms[-1][3]}")
    nll = np.full((len(forms), len(runs), len(gals)), np.nan)
    cod = np.full_like(nll, np.nan)
    cache = {}
    for gi, g in enumerate(gals):
        for fi, (c, fn, rf, rm) in enumerate(forms):
            for ri, (n, full) in enumerate(runs):
                rws = rf if full else rm
                if not rws:
                    continue
                p = os.path.join(base, f"output_{n}_{a.rho_tag}", g, f"comp{c}", f"codelen_matches_comp{c}.dat")
                if p not in cache:
                    cache[p] = (pd.read_csv(p, sep=r"\s+", header=None, dtype=np.float64, float_precision="round_trip")
                                .to_numpy() if os.path.exists(p) else None)
                t = cache[p]
                if t is None:
                    continue
                k = min(rws, key=lambda r: t[r, 0] if np.isfinite(t[r, 0]) else np.inf)
                nll[fi, ri, gi], cod[fi, ri, gi] = t[k, 0], t[k, 1]
        cache.clear()

    print("\nsummed -logL (galaxies with a value) per run:")
    print(f"{'form':<30}" + "".join(f"{n:>22}" for n in names))
    for fi, (c, fn, _, _) in enumerate(forms):
        print(f"{'c%d %s' % (c, fn):<30}" + "".join(
            f"{np.nansum(nll[fi, ri]):>16.3f} ({int(np.isfinite(nll[fi, ri]).sum()):>3})" for ri in range(len(runs))))
    print("summed codelen, best-of-runs: " + ", ".join(f"c{c} {fn}: {np.nansum(cod[fi, -1]):.3f}"
                                                         for fi, (c, fn, _, _) in enumerate(forms)))
    # per galaxy, best-of-runs: spread between forms
    b = np.where(np.isfinite(nll[:, -1, :]), nll[:, -1, :], np.nan)
    ok = np.sum(np.isfinite(b), axis=0) >= 2
    with np.errstate(all="ignore"):
        spread = np.where(ok, np.nanmax(np.where(ok, b, 0), axis=0) - np.nanmin(np.where(ok, b, 0), axis=0), np.nan)
    sp = spread[np.isfinite(spread)]
    if len(sp) == 0:
        print("\nno galaxy has finite best-of-runs values for two forms")
        return
    print(f"\nper galaxy, best-of-runs, max - min over the forms with a value ({len(sp)} galaxies): "
          f"sum {sp.sum():.4f}, > 0.001: {(sp > 1e-3).sum()}, > 0.01: {(sp > 0.01).sum()}, "
          f"> 0.1: {(sp > 0.1).sum()}, > 1: {(sp > 1).sum()}, max {sp.max():.4f}")
    # and the lowest over ALL runs and forms: what every form could reach
    lowest = np.nanmin(nll.reshape(-1, len(gals)), axis=0)
    for fi, (c, fn, _, _) in enumerate(forms):
        d = b[fi] - lowest
        d = d[np.isfinite(d)]
        print(f"  c{c} {fn:<24} best-of-runs minus lowest of any form/run: sum {d.sum():.4f}, "
              f"> 0.01 in {(d > 0.01).sum()} galaxies, max {d.max():.4f}")
    print(f"\nlargest spreads (-logL of each form in each run: {', '.join(names)}):")
    for gi in np.argsort(-np.nan_to_num(spread))[:a.n_show]:
        if not np.isfinite(spread[gi]) or spread[gi] < 1e-3:
            break
        print(f"  {gals[gi]}  spread {spread[gi]:.4f}")
        for fi, (c, fn, _, _) in enumerate(forms):
            print(f"      c{c} {fn:<24}" + "".join(f"{v:12.4f}" if np.isfinite(v) else f"{'-':>12}" for v in nll[fi, :, gi]))


if __name__ == "__main__":
    main()
