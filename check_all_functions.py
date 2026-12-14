"""Physical and mass-integral check of EVERY unique function of comps 1..N, in every galaxy (production fits).

For each comp, each unique function is checked at one variant row: the variant of the per-comp ranking table
(GLOBAL/comp<N>/global_final_<N>.dat, the one the ranking uses); a unique function missing from that table
(DL = nan) is checked at its first variant that was fitted at this comp. Variants skipped because the same string
was fitted at a lower comp (previous_eqns_<N>.txt) are not counted. For every galaxy:
  NO_FIT       non-finite -logL, codelen or parameters
  positivity   OK / NEGATIVE / NAN / BLOWS_UP of f(x) for 1e-8 < x < 1e30 (as positivity_check.py)
  mass         dnll = -logL with the exact enclosed mass - -logL with the pipeline's (as mass_integral_check.py);
               DIVERGES if the mass does not converge at the centre
A pair fails if NO_FIT, not physical or DIVERGES. Mass error: per function, the galaxies with the largest |dnll|
are re-fitted until the |dnll| summed over the galaxies left is < --max-left (0.01 nat).
Run with MPI (each rank takes (comp, galaxy) tasks).

  mpirun python3 check_all_functions.py run --fn-library-dir $FULL [--comps 1,...,9]
  python3 check_all_functions.py summary [--max-left 0.01]

Output in --out (default fitting/output/output_mightee_fml_rhoTrue/CHECK_ALL/):
  fail_<comp>_<galaxy>.csv   every pair that fails or has |dnll| >= 1e-5 (comp;function;in_table;galaxy;nll;codelen;
                             positivity;first_bad_x;dnll;mass_err;mass) plus a done marker, so a finished task is skipped
  summary: per comp, unique functions, checked, with at least one failing galaxy, failing pairs, by reason; how many
           functions/pairs exceed several |dnll| thresholds, per galaxy and summed per function over the galaxies that
           would NOT be re-fitted (the error left in the table); and refit_pairs.csv (input of physical_all_local.py)
"""
import argparse, csv, glob, os
import numpy as np
import pandas as pd
from combine_all_galaxies import DATA_FILE, galaxy_out_dir, max_param_total, resolve_fn_dir
from positivity_check import make_f, verdict
from mass_integral_check import galaxy_grid, check_fit

FIELDS = ["comp", "function", "in_table", "galaxy", "nll", "codelen", "positivity", "first_bad_x", "dnll", "mass_err", "mass"]


def strip(s):
    return s.strip().replace("'", "")


def comp_rows(fn_dir, data_dir, run, comp):
    """[(function string, all_equations row, in_table)] one per unique function fitted at this comp, + counts"""
    d = os.path.join(fn_dir, f"compl_{comp}")
    alleq = [strip(s) for s in open(os.path.join(d, f"all_equations_{comp}.txt"))]
    matches = np.loadtxt(os.path.join(d, f"matches_{comp}.txt"), dtype=float).astype(int).ravel()
    n_unique = sum(1 for _ in open(os.path.join(d, f"unique_equations_{comp}.txt")))
    prev_path = os.path.join(d, f"previous_eqns_{comp}.txt")
    prev = {strip(s) for s in open(prev_path)} if os.path.exists(prev_path) else set()
    first = {}
    for j, s in enumerate(alleq):
        first.setdefault(s, j)
    tab = os.path.join(data_dir, "fitting", "output", f"output_{run}_rhoTrue", "GLOBAL", f"comp{comp}", f"global_final_{comp}.dat")
    out, covered = [], set()
    for r in csv.reader(open(tab, newline=""), delimiter=";"):
        s = strip(r[1])
        j = first.get(s)
        if j is not None and matches[j] not in covered:
            covered.add(matches[j])
            out.append((s, j, 1))
    n_prev = 0
    order = np.argsort(matches, kind="stable")
    starts = np.searchsorted(matches[order], np.arange(n_unique + 1))
    for i in range(n_unique):
        if i in covered:
            continue
        js = [j for j in order[starts[i]:starts[i + 1]] if alleq[j] not in prev]
        if js:
            out.append((alleq[js[0]], int(js[0]), 0))
        else:
            n_prev += 1
    return out, n_unique, n_prev


def run(a):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    comps = [int(c) for c in a.comps.split(",")]
    os.makedirs(a.out, exist_ok=True)
    tasks = [(c, g) for c in comps for g in galaxies][rank::size]
    rows_by_comp, cache, grids = {}, {}, {}
    for comp, g in tasks:
        path = os.path.join(a.out, f"fail_{comp}_{g}.csv")
        if os.path.exists(path) and open(path).read().rstrip().endswith("#done"):
            continue
        if comp not in rows_by_comp:
            rows_by_comp[comp] = comp_rows(fn_dir, a.data_dir, a.run_name, comp)
        rows, _, _ = rows_by_comp[comp]
        if g not in grids:
            grids[g] = galaxy_grid(a.data_file, g)
        mpt = max_param_total(comp, True)
        b = 3 + 2 * mpt
        X = pd.read_csv(os.path.join(galaxy_out_dir(a.data_dir, a.run_name, "rhoTrue", g, comp),
                                     f"codelen_matches_comp{comp}.dat"), sep=r"\s+", header=None, dtype=np.float64).to_numpy()
        fails = []
        for s, j, in_tab in rows:
            if s not in cache:
                try:
                    cache[s] = make_f(s)
                except Exception:          # e.g. 'zoo' (complex infinity): not a function, never ranked
                    cache[s] = None
            if cache[s] is None:
                continue
            n, f = cache[s]
            x = X[j]
            p = np.r_[x[3:3 + n], x[3 + mpt - 2:3 + mpt], x[b:b + 3]]
            base = [comp, s, in_tab, g, f"{x[0]:.6f}", f"{x[1]:.6f}"]
            if not (np.isfinite(x[0]) and np.isfinite(x[1]) and np.all(np.isfinite(p))):
                fails.append(base + ["NO_FIT", "", "", "", ""])
                continue
            try:
                v, x0 = verdict(f, p[:n])
                dn, err, div = check_fit(f, n, p, *grids[g])
            except (TypeError, ValueError):    # no numeric value, e.g. pow(0,(1/(a0 - 1/a1))): not a function of x
                print(f"rank {rank}: comp {comp} {g}: cannot evaluate {s}, skipped", flush=True)
                cache[s] = None
                continue
            mass = "DIVERGES" if div else ("" if np.isfinite(dn) else "NAN")
            if v != "OK" or div or not np.isfinite(dn) or abs(dn) >= 1e-5:   # pairs not written add < 129e-5 nat per function
                fails.append(base + [v, "" if np.isnan(x0) else f"{x0:.3g}",
                                     "" if not np.isfinite(dn) else f"{dn:.4f}", "" if not np.isfinite(err) else f"{err:.3g}", mass])
        with open(path, "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            w.writerow(FIELDS)
            w.writerows(fails)
            fo.write(f"#checked {len(rows)}\n#done\n")
        print(f"rank {rank}: comp {comp} {g}: {len(rows)} functions, {len(fails)} pairs written (failing or |dnll| >= 1e-5)", flush=True)
    comm.Barrier()
    if rank == 0:
        print("all tasks done; run: python3 check_all_functions.py summary")


def summary(a):
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    files = glob.glob(os.path.join(a.out, "fail_*.csv"))
    ngal = len({os.path.basename(p)[:-4].split("_", 2)[2] for p in files})
    df = pd.concat([pd.read_csv(p, sep=";", comment="#", dtype=str, keep_default_na=False) for p in files], ignore_index=True)
    df["comp"] = df["comp"].astype(int)
    df["adn"] = pd.to_numeric(df["dnll"], errors="coerce").abs()

    # per function: re-fit the largest |dnll| first until the |dnll| summed over the galaxies left is < max_left
    ok = (df["positivity"] == "OK") & (df["mass"] == "") & df["adn"].notna()
    o = df[ok].sort_values(["comp", "function", "adn"])
    cum = o.groupby(["comp", "function"])["adn"].cumsum()
    df["mass_refit"] = False
    df.loc[o.index[cum.to_numpy() >= a.max_left], "mass_refit"] = True
    left = o["adn"].where(cum < a.max_left, 0.0).groupby([o["comp"], o["function"]]).sum()

    reason = pd.Series("", index=df.index)
    reason[df["positivity"].ne("OK") & df["positivity"].ne("NO_FIT")] = "not physical"
    for m, lab in ((df["mass"] == "DIVERGES", "mass diverges"), (df["mass_refit"], "mass error"), (df["mass"] == "NAN", "mass nan")):
        reason[m] = np.where(reason[m] == "", lab, reason[m] + "/" + lab)
    reason[df["positivity"] == "NO_FIT"] = "NO_FIT"
    df["reason"] = reason
    bad = df[df["reason"] != ""]

    print(f"{ngal} galaxies; failing (function, galaxy) pairs (mass error left per function < {a.max_left:g}): {len(bad)}")
    print(f"{'comp':>4} {'unique':>7} {'checked':>8} {'lower-comp':>10} {'fail':>6} {'pairs':>8}   by reason (pairs)")
    tot_f = 0
    for comp in sorted(set(df["comp"]) | {int(c) for c in a.comps.split(",")}):
        try:
            cr, n_unique, n_prev = comp_rows(fn_dir, a.data_dir, a.run_name, comp)
        except FileNotFoundError:
            continue
        b = bad[bad["comp"] == comp]
        nf = b["function"].nunique()
        tot_f += nf
        why = b["reason"].str.split("/").explode().value_counts()
        print(f"{comp:4d} {n_unique:7d} {len(cr):8d} {n_prev:10d} {nf:6d} {len(b):8d}   "
              + ", ".join(f"{k} {v}" for k, v in sorted(why.items())))
    print(f"functions to re-fit (at least one failing galaxy): {tot_f}")
    lv = left.to_numpy() if len(left) else np.zeros(1)
    print(f"mass error left after the re-fit: max {lv.max():.4f} nat per function (+ < {129e-5:.4f} from |dnll| < 1e-5 not written)")

    print("\nmass error |dnll| per pair (physical fits): quantiles 50/90/99/99.9%:",
          " ".join(f"{q:.2g}" for q in df.loc[ok, "adn"].quantile([0.5, 0.9, 0.99, 0.999])))
    print("for comparison, a single per-galaxy threshold t -> pairs/functions to re-fit, and the largest error summed")
    print("over the galaxies of one function that stay below t (left in the table):")
    for t in (1.0, 0.1, 0.01, 0.001):
        above = o[o["adn"] > t]
        lt = o["adn"].where(o["adn"] <= t, 0.0).groupby([o["comp"], o["function"]]).sum().to_numpy()
        print(f"  t = {t:<6g} re-fit {len(above):8d} pairs in {above.groupby(['comp', 'function']).ngroups:6d} functions; "
              f"left per function: max {lt.max():.3f}, functions with > 0.1: {np.sum(lt > 0.1)}, > 0.01: {np.sum(lt > 0.01)}")
    # overlaps, to decide what really needs a re-fit
    phys_ok = df["positivity"] == "OK"
    print("\noverlaps (pairs):")
    for lab, m in (("mass nan", df["mass"] == "NAN"), ("mass diverges", df["mass"] == "DIVERGES")):
        print(f"  {lab:14s} {int(m.sum()):8d}: with a physical fit {int((m & phys_ok).sum()):8d}, also not physical {int((m & ~phys_ok & df['positivity'].ne('NO_FIT')).sum()):8d}")
    nofit_f = set(map(tuple, df.loc[df["positivity"] == "NO_FIT", ["comp", "function"]].drop_duplicates().to_numpy()))
    key = list(zip(bad["comp"], bad["function"]))
    in_nofit = np.array([k in nofit_f for k in key], bool)
    small = bad["reason"].eq("mass error") & bad["adn"].le(a.inplace)
    big_mass = bad["reason"].eq("mass error") & ~small
    print(f"  functions with >= 1 no-fit galaxy: {len(nofit_f)}; their failing pairs: {int(in_nofit.sum())}")
    print(f"  mass error only: {int(bad['reason'].eq('mass error').sum())} pairs, |dnll| <= {a.inplace:g} (correct in place): {int(small.sum())}, larger: {int(big_mass.sum())}")
    rest = ~in_nofit & ~small.to_numpy() & bad["reason"].ne("NO_FIT").to_numpy()
    rb = bad[rest]
    print(f"  re-fit if no-fit functions are left out and small mass errors corrected in place: {int(rest.sum())} pairs in "
          f"{rb.groupby(['comp', 'function']).ngroups} functions")
    for comp, g in rb.groupby("comp"):
        print(f"    comp {comp}: {len(g):8d} pairs, {g['function'].nunique():6d} functions")
    out = bad.sort_values(["comp", "function", "galaxy"]).assign(source="production")
    out[["comp", "function", "galaxy", "source", "reason", "first_bad_x"]].rename(columns={"reason": "verdict"}).to_csv(
        os.path.join(a.out, "refit_pairs.csv"), sep=";", index=False)
    print(f"-> {os.path.join(a.out, 'refit_pairs.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--comps", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--inplace", type=float, default=0.1, help="mass errors up to this |dnll| per galaxy: corrected at fixed parameters")
    ap.add_argument("--max-left", type=float, default=0.01, help="mass error (nat) left per function, summed over galaxies")
    ap.add_argument("--out", default="fitting/output/output_mightee_fml_rhoTrue/CHECK_ALL")
    ap.add_argument("--run-name", default="mightee_fml")
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--data-file", default=DATA_FILE)
    ap.add_argument("--data-dir", default=os.getcwd())
    ap.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    a = ap.parse_args()
    (run if a.cmd == "run" else summary)(a)


if __name__ == "__main__":
    main()
