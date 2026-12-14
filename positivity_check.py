"""Check that the fitted density is non-negative and finite at every radius.

rho = rho0 f(r/rs) with rho0, rs > 0, so the condition is f(x) >= 0 for all x > 0; f is evaluated on
x = 1e-8 ... 1e30 (log grid). Global/local rows are checked with their global shape parameters
(UNCHECKED if some are local); all-local rows with each galaxy's own fit ('production' rows from
--run-name, 'verified' rows from --best-run). With --refits, a galaxy with a physical re-fit counts as OK.

Verdicts: OK; NEGATIVE; NAN (undefined somewhere); BLOWS_UP (f rises by more than e^5 within one grid
step: a pole or exponential growth).

  python3 positivity_check.py --fn-library-dir $FULL --top 100 [--table all-local] [--min-points 5]
       [--suffix _no_nested_pow_no_xpowx_physical --refits <folder>] [--all-pairs]

Output next to the table: positivity<suffix>.csv, positivity_bad_pairs<suffix>.csv (input of
physical_all_local.py) and, with --all-pairs, refit_pairs<suffix>.csv (every galaxy of every all-local row).
"""
import argparse, csv, glob, itertools, os, re
import numpy as np
import sympy as sp
from esr.generation.simplifier import time_limit
from combine_all_galaxies import DATA_FILE, galaxy_out_dir, galaxy_subsets, max_param_total

from esr.fitting.mass_integral import XG as X, JUMP, spikes, refined_pole
BAD_FIELDS = ["comp", "function", "galaxy", "source", "verdict", "first_bad_x"]


def nparam(fcn):
    """number of shape parameters as the fits count them: highest index + 1 ('a1*x' -> 2)"""
    return max((int(i) + 1 for i in re.findall(r"a(\d+)", fcn)), default=0)


def make_f(fcn):
    n = nparam(fcn)
    x, a = sp.Symbol("x", positive=True), sp.symbols(f"a0:{max(n, 1)}", real=True)
    loc = {"x": x, "Abs": sp.Abs, "pow": sp.Pow, **{f"a{i}": a[i] for i in range(n)}}
    eq = sp.sympify(fcn, locals=loc)
    f = sp.lambdify([x, *a[:n]], eq, "numpy")
    try:   # combined form: a function is physical if either form passes (rounding fails only one, see verdict)
        with time_limit(5):
            alt = sp.together(eq)
        if alt != eq:
            f.alt = sp.lambdify([x, *a[:n]], alt, "numpy")
    except Exception:
        pass
    return n, f


def verdict(f, p):
    v = verdict_one(f, p)
    if v[0] != "OK" and getattr(f, "alt", None) is not None and verdict_one(f.alt, p)[0] == "OK":
        return "OK", np.nan
    return v


def verdict_one(f, p):
    with np.errstate(all="ignore"):
        v = np.broadcast_to(np.asarray(f(X, *p), float), X.shape)
    if np.any(v < 0):
        return "NEGATIVE", float(X[np.argmax(v < 0)])
    if np.any(np.isnan(v)):
        return "NAN", float(X[np.argmax(np.isnan(v))])
    with np.errstate(all="ignore"):
        up = spikes(v, np)   # pole on a grid point or overflow (same rule as the fits, mass_integral.physical)
        between = (not np.any(up)) and bool(refined_pole(v, lambda x: f(x, *p), np))
    if np.any(up):
        return "BLOWS_UP", float(X[np.argmax(up)])
    if between:
        return "BLOWS_UP", np.nan
    return "OK", np.nan


def source_of(status):
    """which fit an all-local table row uses: 'best' (best-of-runs) or 'production'"""
    return "best" if "verified" in str(status) else "production"


def lib_rows(lib_dir, comp, fns):
    """{function string: first row of all_equations_<comp>.txt with exactly that string}"""
    row = {}
    with open(os.path.join(lib_dir, f"compl_{comp}", f"all_equations_{comp}.txt")) as f:
        for i, s in enumerate(f):
            s = s.strip().replace("'", "")
            if s in fns and s not in row:
                row[s] = i
    return row


def read_fits(data_dir, run, comp, rowmap, galaxies):
    """{(function, galaxy): dict(nll, codelen, p = [shape (n), rho0, rs, Inc, D, f])}, one pass per file"""
    mpt, out = max_param_total(comp, True), {}
    want = {i: s for s, i in rowmap.items()}
    if not want:
        return out
    b = 3 + 2 * mpt
    for g in galaxies:
        path = os.path.join(galaxy_out_dir(data_dir, run, "rhoTrue", g, comp), f"codelen_matches_comp{comp}.dat")
        with open(path) as fh:
            for i, line in enumerate(itertools.islice(fh, max(want) + 1)):
                if i in want:
                    s = want[i]
                    n = nparam(s)
                    x = np.array(line.split(), float)
                    out[(s, g)] = dict(nll=x[0], codelen=x[1], p=np.r_[x[3:3 + n], x[3 + mpt - 2:3 + mpt], x[b:b + 3]])
    return out


def load_fits(need, galaxies, a):
    """need = {(comp, source): set of functions} -> {(comp, source, function, galaxy): fit}"""
    fits = {}
    for (comp, src), fns in sorted(need.items()):
        lib, run = (a.lib, a.best_run) if src == "best" else (a.fn_library_dir, a.run_name)
        row = lib_rows(lib, comp, fns)
        miss = fns - set(row)
        if miss:
            print(f"comp {comp} ({src}): not in the library, left UNCHECKED: {sorted(miss)}")
        for (s, g), v in read_fits(a.data_dir, run, comp, row, galaxies).items():
            fits[(comp, src, s, g)] = v
        print(f"comp {comp} ({src}): parameters of {len(row)} all-local functions read for {len(galaxies)} galaxies",
              flush=True)
    return fits


def load_refits(folder):
    """physical_all_local.py results: {(comp, function, galaxy): row} for the galaxies that needed a re-fit"""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "allocal_physical_*.csv"))) if folder else []:
        for r in csv.DictReader(open(p, newline=""), delimiter=";"):
            if r["role"] == "bad":
                out[(int(r["comp"]), r["function"], r["galaxy"])] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--priors", default="katz_physics_2,kn_tuned_physics_3")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--run-name", default="mightee_fml")
    ap.add_argument("--best-run", default="mightee_best_fml", help="best-of-runs run (rows with status 'verified')")
    ap.add_argument("--lib", default="mightee_best_library/core_maths",
                    help="best-functions library (rows of the --best-run files)")
    ap.add_argument("--suffix", default="_no_nested_pow_no_xpowx")
    ap.add_argument("--min-points", type=int, default=None)
    ap.add_argument("--table", choices=["combined", "all-local"], default="combined",
                    help="combined: MIXED_<prior>/combined_ranking; all-local: FNPRIOR_<prior>/global_final_all_comps")
    ap.add_argument("--refits", default=None, help="folder with physical_all_local.py results")
    ap.add_argument("--all-pairs", action="store_true", help="also write refit_pairs<suffix>.csv: EVERY galaxy of every "
                    "all-local row of the top N (to re-fit them all, as a convergence check)")
    ap.add_argument("--data-file", default=DATA_FILE)
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--data-dir", default=os.getcwd())
    ap.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    a = ap.parse_args()
    if not a.fn_library_dir:
        raise SystemExit("give --fn-library-dir (full library)")
    mp = f"_minpts{a.min_points}" if a.min_points else ""
    base = os.path.join(a.data_dir, "fitting", "output")
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    if a.min_points:
        galaxies = galaxy_subsets(galaxies, a.data_file, [a.min_points])[1][1]
    sub = (lambda prior: f"MIXED{mp}_{prior}") if a.table == "combined" else (lambda prior: f"FNPRIOR_{prior}{mp}")
    tname = "combined_ranking" if a.table == "combined" else "global_final_all_comps"

    # rows as [rank, function, comp, DL, type, global_idx, global_values, status]
    tables = {}
    for prior in a.priors.split(","):
        p = os.path.join(base, f"output_{a.final_run}_rhoTrue", sub(prior), f"{tname}{a.suffix}.dat")
        rows = [r for _, r in zip(range(a.top), csv.reader(open(p, newline=""), delimiter=";"))]
        if a.table == "all-local":                   # rank;function;comp;DL;-logL;codelen;prior;status
            tables[prior] = [[r[0], r[1], r[2], r[3], "all-local", "", "", r[7] if len(r) > 7 else ""] for r in rows]
        else:                                        # ...;prior;type;global_idx;global_values;status
            tables[prior] = [[r[0], r[1], r[2], r[3], r[7], r[8], r[9], r[10] if len(r) > 10 else ""] for r in rows]

    need = {}
    for rows in tables.values():
        for r in rows:
            if r[4].strip() == "all-local":
                need.setdefault((int(r[2]), source_of(r[7])), set()).add(r[1].strip())
    fits = load_fits(need, galaxies, a)
    refits = load_refits(a.refits)
    if a.refits:
        print(f"{len(refits)} physical re-fits read from {a.refits}")

    cache, bad_pairs, all_pairs = {}, {}, {}
    for prior, rows in tables.items():
        out, first_ok = [], None
        for r in rows:
            rank, fcn, comp, dl, typ = int(r[0]), r[1].strip(), int(r[2]), float(r[3]), r[4].strip()
            if fcn not in cache:
                cache[fcn] = make_f(fcn)
            n, f = cache[fcn]
            if typ == "global/local":
                gi = [int(j) for j in r[5].split(",")]
                if sorted(gi) != list(range(n)):
                    v, x0, bad = "UNCHECKED (local shape parameters not saved)", np.nan, ""
                else:
                    p = np.zeros(n)
                    p[gi] = [float(t) for t in r[6].split(",")]
                    v, x0 = verdict(f, p)
                    bad = "all" if v != "OK" else ""
            else:
                src, res, nref = source_of(r[7]), [], 0
                for g in galaxies:
                    ft = fits.get((comp, src, fcn, g))
                    if ft is None:
                        continue
                    vg, xg = verdict(f, ft["p"][:n])
                    if vg != "OK":
                        rf = refits.get((comp, fcn, g))
                        if rf is not None:
                            vg, xg = rf["verdict"], np.nan
                            nref += 1
                        else:
                            bad_pairs[(comp, fcn, g)] = [comp, fcn, g, src, vg, f"{xg:.3g}"]
                    res.append((g, vg, xg))
                    all_pairs[(comp, fcn, g)] = [comp, fcn, g, src, vg, "" if np.isnan(xg) else f"{xg:.3g}"]
                if not res:
                    v, x0, bad = "UNCHECKED", np.nan, ""
                else:
                    nb = [t for t in res if t[1] != "OK"]
                    v = "OK" if not nb else next((k for k in ("NEGATIVE", "BLOWS_UP", "NAN") if any(t[1] == k for t in nb)),
                                                 nb[0][1])
                    x0 = min((t[2] for t in nb), default=np.nan)
                    bad = f"{len(nb)}/{len(res)}" if nb else (f"refit {nref}/{len(res)}" if nref else "")
            out.append([rank, typ, fcn, comp, f"{dl:.2f}", v, "" if np.isnan(x0) else f"{x0:.3g}", bad])
            if v == "OK" and first_ok is None:
                first_ok = out[-1]
        d = os.path.join(base, f"output_{a.final_run}_rhoTrue", sub(prior))
        path = os.path.join(d, f"positivity{a.suffix}.csv")
        with open(path, "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            w.writerow(["rank", "type", "function", "comp", "DL", "verdict", "first_bad_x", "galaxies_bad"])
            w.writerows(out)
        cnt = {k: sum(o[5].startswith(k) for o in out) for k in ("OK", "NEGATIVE", "NAN", "BLOWS_UP", "UNCHECKED")}
        print(f"\n=== {prior}{mp}: top {len(out)}: " + ", ".join(f"{k} {v}" for k, v in cnt.items()))
        for o in out[:30]:
            print(f"  {o[0]:3d}  {o[1]:12s}  {o[4]:>8s}  {o[5]:9s} {('x>=' + o[6]) if o[6] else '':12s} {o[7]:13s}  {o[2]}")
        if first_ok:
            print(f"  best with rho >= 0 everywhere: rank {first_ok[0]}, {first_ok[2]} (DL {first_ok[4]})")
        print(f"-> {path}")
        mine = [bp for bp in bad_pairs.values()
                if any(bp[0] == int(r[2]) and bp[1] == r[1].strip() for r in rows if r[4].strip() == "all-local")]
        bpath = os.path.join(d, f"positivity_bad_pairs{a.suffix}.csv")
        with open(bpath, "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            w.writerow(BAD_FIELDS)
            w.writerows(sorted(mine, key=lambda t: (t[0], t[1], t[2])))
        print(f"-> {bpath}: {len(mine)} (function, galaxy) pairs to re-fit, "
              f"{len({(t[0], t[1]) for t in mine})} functions")
        if a.all_pairs:
            keys = {(int(r[2]), r[1].strip()) for r in rows if r[4].strip() == "all-local"}
            every = [ap_ for ap_ in all_pairs.values() if (ap_[0], ap_[1]) in keys]
            apath = os.path.join(d, f"refit_pairs{a.suffix}.csv")
            with open(apath, "w", newline="") as fo:
                w = csv.writer(fo, delimiter=";")
                w.writerow(BAD_FIELDS)
                w.writerows(sorted(every, key=lambda t: (t[0], t[1], t[2])))
            print(f"-> {apath}: {len(every)} (function, galaxy) pairs, {len(keys)} functions (all galaxies)")


if __name__ == "__main__":
    main()
