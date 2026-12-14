"""Final MIGHTEE ranking: production results for every function, with the re-optimised
(best-of-all-runs) results for the verified best functions.

For each galaxy subset (all galaxies, >= 4, >= 5 points) and comp:
  * production rows: output_<prod-run>_rhoTrue/<sub>/comp<N>/  (every function of the library)
  * verified rows:   output_<best-run>_rhoTrue/<sub>/comp<N>/  (best-functions library, best of
                     all optimiser budgets, from converge_best_functions.py + combine_all_galaxies.py)
    replace the production row of the same function (matched through the libraries' variant ->
    unique-function maps, so a different printed variant is still the same function).
  * status of each row: 'production', 'verified' (converged: the last budget no longer improves its
    summed -logL, function_convergence.csv) or 'verified-NOT-converged'.
Then all comps are ranked together by DL with the usual duplicate rule (same summed -logL to
0.01: keep the lowest DL), with and without nested powers, as combine_across_comp_global.py.

Default tables: aifeyn prior (<sub> = GLOBAL, GLOBAL_minpts4, GLOBAL_minpts5, per-comp files
global_final_<N>.dat). Another prior: --prior kn_tuned_physics_3 uses FNPRIOR_<prior>{,_minptsN}/
in both runs (run compare_fn_priors.py on the best-of-runs run first).

    python3 final_ranking.py --comps 1,2,3,4,5,6,7,8,9 \
        --lib mightee_best_library/core_maths \
        --full-lib $ESR_FUNCTION_LIBRARY_DIR

Output: output_<final-run>_rhoTrue/<sub>/global_final_all_comps{,_no_nested_pow}.dat (same columns
as the across-comp tables + status) and global_results_pretty_all_comps{...}.txt; the summary
(top functions and any not-converged function near the top) is printed and saved.
"""
import argparse
import csv
import os
from dedup import dedup, fp_of

import numpy as np
from prettytable import PrettyTable

from combine_across_comp_global import nested_pow


def lines(path):
    with open(path) as f:
        return [l.rstrip("\n").strip() for l in f]


class Lib:
    """variant string -> unique function string, for one library and comp"""
    def __init__(self, lib, comp):
        d = os.path.join(lib, f"compl_{comp}")
        self.ok = os.path.exists(os.path.join(d, f"matches_{comp}.txt"))
        if not self.ok:
            return
        self.uniq = lines(os.path.join(d, f"unique_equations_{comp}.txt"))
        self.exact = set(self.uniq)
        self.match = [int(float(m)) for m in lines(os.path.join(d, f"matches_{comp}.txt"))]
        self.row = {}
        for i, s in enumerate(lines(os.path.join(d, f"all_equations_{comp}.txt"))):
            self.row.setdefault(s, i)

    def unique_of(self, v):
        if v in self.exact:
            return v
        i = self.row.get(v)
        return self.uniq[self.match[i]] if i is not None else None


_XEXP = {}


def x_in_exponent(fn):
    """(x^f(x), x in any exponent) for a function string, from its sympy tree:
    [0] some power has x in BOTH base and exponent (pow(x,x), pow(x,(-x)), pow((2*x),(1/x)), ...)
    [1] some power (or exp) has x in the exponent at all (also pow(Abs(a0),x), pow(2,x), ...)"""
    if fn not in _XEXP:
        import sympy as sp
        x = sp.Symbol("x")
        try:
            e = sp.sympify(fn, locals={"x": x})
        except Exception:
            _XEXP[fn] = (False, False)
            print(f"WARNING: could not parse {fn}; kept in the x-exponent tables")
            return _XEXP[fn]
        both = anyx = False
        for p in e.atoms(sp.Pow):
            if p.exp.has(x):
                anyx = True
                both = both or p.base.has(x)
        anyx = anyx or any(f.args[0].has(x) for f in e.atoms(sp.exp))
        _XEXP[fn] = (both, anyx)
    return _XEXP[fn]


def read_comp(run_dir, sub, comp):
    """per-comp table -> list of (function, DL, -logL, codelen, prior, fingerprint); two formats accepted"""
    d = os.path.join(run_dir, sub, f"comp{comp}")
    for name in (f"global_final_{comp}.dat", "global_final_all_comps.dat"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            out = []
            with open(p, newline="") as f:
                for r in csv.reader(f, delimiter=";"):
                    if not r[2].strip().isdigit():   # rank;function;DL;-logL;codelen;aifeyn[;fingerprint]
                        out.append((r[1].strip(), float(r[2]), float(r[3]), float(r[4]), float(r[5]), fp_of(r, 6)))
                    else:                            # rank;function;comp;DL;-logL;codelen;prior[;fingerprint]
                        out.append((r[1].strip(), float(r[3]), float(r[4]), float(r[5]), float(r[6]), fp_of(r, 7)))
            return out
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comps", required=True)
    ap.add_argument("--lib", required=True, help="best-functions library")
    ap.add_argument("--full-lib", required=True)
    ap.add_argument("--prod-run", default="mightee_fml")
    ap.add_argument("--best-run", default="mightee_best_fml")
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--rho-tag", default="rhoTrue")
    ap.add_argument("--prior", default=None, help="fnprior label (e.g. kn_tuned_physics_3); default aifeyn (GLOBAL tables)")
    ap.add_argument("--top-n", type=int, default=200)
    a = ap.parse_args()
    base = os.path.join(os.getcwd(), "fitting", "output")
    prod_dir = os.path.join(base, f"output_{a.prod_run}_{a.rho_tag}")
    best_dir = os.path.join(base, f"output_{a.best_run}_{a.rho_tag}")
    final_dir = os.path.join(base, f"output_{a.final_run}_{a.rho_tag}")
    conv = {}
    cpath = os.path.join(best_dir, "convergence", "function_convergence.csv")
    if not os.path.exists(cpath):
        raise SystemExit(f"{cpath} not found: run converge_best_functions.py first")
    for r in csv.DictReader(open(cpath)):
        conv[(int(r["comp"]), r["function"])] = int(r["converged"])
    comps = [int(c) for c in a.comps.split(",")]
    libs = {c: (Lib(a.full_lib, c), Lib(a.lib, c)) for c in comps}
    # ESR rule (test_all.py previous_eqns / SKIP_PREVIOUS_EQNS): a unique function whose text is
    # already a unique function at a LOWER complexity of the full library is not a new function
    # at this one (same likelihood, longer tree). The verify runs skip it (chi2 = inf), so its
    # row would otherwise keep a stale production value; drop it for every comp and every run.
    previous = {}
    seen = set()
    for c in range(1, max(comps) + 1):
        previous[c] = set(seen)
        p = os.path.join(a.full_lib, f"compl_{c}", f"unique_equations_{c}.txt")
        if os.path.exists(p):
            seen |= {s.replace("'", "") for s in lines(p) if s}
    subs = ([("GLOBAL", ""), ("GLOBAL_minpts4", "_minpts4"), ("GLOBAL_minpts5", "_minpts5")] if a.prior is None else
            [(f"FNPRIOR_{a.prior}", ""), (f"FNPRIOR_{a.prior}_minpts4", "_minpts4"), (f"FNPRIOR_{a.prior}_minpts5", "_minpts5")])
    label = a.prior or "aifeyn"
    summary = []
    for sub, tag in subs:
        rows, n_kept = {}, 0
        for comp in comps:
            full, mini = libs[comp]
            pt = read_comp(prod_dir, sub, comp)
            if pt is None:
                summary.append(f"WARNING {sub}: no production table for comp {comp}")
                continue
            for fn, dl, nll, code, pr, fp in pt:
                u = full.unique_of(fn) or fn
                k = (comp, u)
                if k not in rows or dl < rows[k]["DL"]:
                    rows[k] = dict(comp=comp, function=fn, DL=dl, negloglike=nll, codelen=code, aifeyn=pr, fp=fp,
                                   status="production")
            if mini.ok:
                bt = read_comp(best_dir, sub, comp)
                if bt is None:
                    summary.append(f"WARNING {sub}: no best-of-runs table for comp {comp} (combine_all_galaxies.py "
                                   f"--run-name {a.best_run} not run?)")
                    continue
                for fn, dl, nll, code, pr, fp in bt:
                    u = mini.unique_of(fn) or fn
                    # the best-of-runs fits were saved with 8 digits: where the production fit, redone with all
                    # the digits (redo_rounding.py), is now better, keep it
                    if (comp, u) in rows and not dl <= rows[(comp, u)]["DL"] + 0.01:
                        n_kept += np.isfinite(rows[(comp, u)]["DL"])
                        if np.isfinite(rows[(comp, u)]["DL"]):
                            continue
                    st = "verified" if conv.get((comp, u), 0) else "verified-NOT-converged"
                    rows[(comp, u)] = dict(comp=comp, function=fn, DL=dl, negloglike=nll, codelen=code, aifeyn=pr, fp=fp,
                                           status=st)
        out_dir = os.path.join(final_dir, f"GLOBAL{tag}" if a.prior is None else f"FNPRIOR_{a.prior}{tag}")
        os.makedirs(out_dir, exist_ok=True)
        summary.append(f"--- {sub}: {n_kept} verified functions where production is now better (production kept)")
        dropped = [k for k in rows if k[1] in previous[k[0]]]
        for k in dropped:
            del rows[k]
        summary.append(f"--- {sub}: {len(dropped)} functions dropped as already present at a lower complexity "
                       f"(ESR previous_eqns rule)")
        allr = [r for r in rows.values() if np.isfinite(r["DL"])]
        no_np = [r for r in allr if not nested_pow(r["function"])]
        tables = (("", allr), ("_no_nested_pow", no_np),
                  ("_no_nested_pow_no_xpowx", [r for r in no_np if not x_in_exponent(r["function"])[0]]))
        for suffix, keep in tables:
            ranked = dedup(keep)   # same -logL in every galaxy (dedup.py)
            pt_ = PrettyTable(["Rank", "Function", "Comp", "DL", "dDL", "-logL", "Codelen", "Prior", "Status"])
            with open(os.path.join(out_dir, f"global_final_all_comps{suffix}.dat"), "w", newline="") as f:
                w = csv.writer(f, delimiter=";")
                for i, r in enumerate(ranked):
                    w.writerow([i, r["function"], r["comp"], r["DL"], r["negloglike"], r["codelen"], r["aifeyn"], r["status"],
                                r["fp"]])
                    if i < a.top_n:
                        pt_.add_row([i, r["function"], r["comp"], f"{r['DL']:.2f}", f"{r['DL'] - ranked[0]['DL']:.2f}",
                                     f"{r['negloglike']:.2f}", f"{r['codelen']:.2f}", f"{r['aifeyn']:.2f}", r["status"]])
            with open(os.path.join(out_dir, f"global_results_pretty_all_comps{suffix}.txt"), "w") as f:
                print(pt_, file=f)
            kind = {"": "all functions", "_no_nested_pow": "no nested pow",
                    "_no_nested_pow_no_xpowx": "no nested pow, no x in both a and b of pow(a,b)"}[suffix]
            name = f"{label}, {'all galaxies' if not tag else tag[1:]}, {kind}"
            summary.append(f"=== {name}: {len(ranked)} functions")
            for i, r in enumerate(ranked[:5]):
                summary.append(f"   {i}  c{r['comp']}  dDL {r['DL'] - ranked[0]['DL']:6.2f}  {r['function']:<42} {r['status']}")
            near = [r for r in ranked if r["DL"] - ranked[0]["DL"] < 10]
            n_prod = sum(r["status"] == "production" for r in near)
            n_nc = sum(r["status"] == "verified-NOT-converged" for r in near)
            summary.append(f"   within 10 nats of the best: {len(near)} functions, {n_prod} only from production, "
                           f"{n_nc} verified but NOT converged")
    text = "\n".join(summary)
    print(text)
    with open(os.path.join(final_dir, f"summary_{label}.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\n-> {final_dir}")


if __name__ == "__main__":
    main()
