"""Candidates missed because parameters were saved with 8 digits (match then recomputes a ruined -logL).

As screen_failed_fits.py, but a fit ruined by the rounding (rounding_pairs.csv, from check_saved_params.py) gets the OPTIMISER's -logL, whatever the number of such galaxies. A galaxy still > --excess above
1/(x**2 + x) after that is a failed fit (at most --max-failed) and gets the -logL of 1/(x**2 + x). In both cases
its codelen and shape-parameter costs are the mean of the function's good galaxies (at least 10 are needed).

  python3 screen_rounding.py --fn-library-dir $FULL
Output in MIXED/: global_local_candidates_rounding.csv (not in --already), all_local_rounding.csv, and a summary.
"""
import argparse, csv, os, time
import numpy as np
import pandas as pd
from combine_all_galaxies import DATA_FILE, galaxy_out_dir, galaxy_subsets, max_param_total, resolve_fn_dir
from screen_global_local import excluded, load_allfcn_and_aifeyn, load_fn_prior, screen_comp


def read(a, galaxy, comp, ncol):
    p = os.path.join(galaxy_out_dir(a.data_dir, a.run_name, "rhoTrue", galaxy, comp), f"codelen_matches_comp{comp}.dat")
    return pd.read_csv(p, sep=r"\s+", header=None, usecols=range(ncol), dtype=np.float64).to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comps", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--threshold", type=float, default=3160.0, help="keep candidates with optimistic DL below this")
    p.add_argument("--all-local-max", type=float, default=3171.0, help="~30 nats above the best all-local DL")
    p.add_argument("--excess", type=float, default=20.0)
    p.add_argument("--max-failed", type=int, default=40)
    p.add_argument("--priors", default="katz_physics_2,kn_tuned_physics_3")
    p.add_argument("--prior-lib", default="fnprior_library/core_maths")
    p.add_argument("--exclude", default="nested_pow,xpowx")
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--pairs", default="rounding_pairs.csv", help="from check_saved_params.py")
    p.add_argument("--already", default=None)
    p.add_argument("--merged", action="store_true", help="after redo_rounding.py merge --write: use the fits as they are "
                   "(no --pairs) and also screen the functions with no failed galaxy")
    p.add_argument("--min-points", type=int, default=None, help="only galaxies with >= N points (e.g. 5); output in "
                   "MIXED_minptsN/, --threshold defaults to the best all-local DL of that subset minus --below-best")
    p.add_argument("--below-best", type=float, default=20.0, help="with --min-points: threshold = best all-local DL - this "
                   "(for all galaxies 3141 - 20 ~ 3120)")
    p.add_argument("--final-run", default="mightee_final_fml", help="run with the final all-local tables (final_ranking.py)")
    p.add_argument("--data-file", default=DATA_FILE)
    a = p.parse_args()
    mp = f"_minpts{a.min_points}" if a.min_points else ""
    mixed = os.path.join(a.data_dir, "fitting", "output", f"output_{a.run_name}_rhoTrue", "MIXED" + mp)
    os.makedirs(mixed, exist_ok=True)
    already = a.already or os.path.join(mixed, "global_local_candidates_all.csv")
    rd = lambda: csv.DictReader(open(already, newline=""), delimiter=";") if os.path.exists(already) else []
    if not os.path.exists(already):
        print(f"no {already}: nothing skipped as already run", flush=True)
    old = {(int(r["comp"]), int(r["row"]), r["global_idx"]) for r in rd()}
    num = lambda r, k: round(float(r.get(k) or "nan"), 1)
    old_fit = {(int(r["comp"]), num(r, "negloglike_sum"), num(r, "max_gain"))          # rewrites of what was already run
               for r in rd()} if a.merged else set()
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    if a.min_points:
        galaxies = galaxy_subsets(galaxies, a.data_file, [a.min_points])[1][1]
        best = np.inf
        for prior in a.priors.split(","):
            t = os.path.join(a.data_dir, "fitting", "output", f"output_{a.final_run}_rhoTrue", f"FNPRIOR_{prior}{mp}",
                             "global_final_all_comps_no_nested_pow_no_xpowx.dat")
            dls = [float(r[3]) for r in csv.reader(open(t, newline=""), delimiter=";")]
            print(f"best all-local DL ({prior}, {len(galaxies)} galaxies): {min(dls):.2f}  [{t}]", flush=True)
            best = min(best, min(dls))
        if a.threshold == p.get_default("threshold"):
            a.threshold = best - a.below_best
        if a.all_local_max == p.get_default("all_local_max"):
            a.all_local_max = best + 30
        print(f"threshold {a.threshold:.1f}, all-local max {a.all_local_max:.1f}", flush=True)
    excl = {e for e in a.exclude.split(",") if e}

    # reference: 1/(x**2 + x) at comp 6, best of its rows in each galaxy
    fc6, _ = load_allfcn_and_aifeyn(fn_dir, 6)
    rr = [i for i, f in enumerate(fc6) if f == "1/(x**2 + x)"]
    ref = []
    for g in galaxies:
        d = read(a, g, 6, 2)[rr]
        ref.append(d[np.nanargmin(d[:, 0])])
    ref = np.array(ref)
    print(f"reference 1/(x**2 + x): -logL {ref[:, 0].sum():.2f}, codelen {ref[:, 1].sum():.2f}", flush=True)

    pairs = {}
    for r in [] if a.merged else csv.DictReader(open(a.pairs, newline=""), delimiter=";"):
        pairs.setdefault((int(r["comp"]), r["galaxy"]), []).append(int(r["unique_index"]))
    print(f"{sum(map(len, pairs.values()))} ruined fits in {a.pairs}", flush=True)
    cands, redo = {}, {}
    for comp in [int(c) for c in a.comps.split(",")]:
        t0 = time.time()
        fcn, aifeyn = load_allfcn_and_aifeyn(fn_dir, comp)
        mpt = max_param_total(comp, True)
        mfp, n = mpt - 2, len(fcn)
        nll, cl, cost, nf = np.zeros(n), np.zeros(n), np.zeros((n, mfp)), np.zeros(n, int)
        failed = np.zeros((n, len(galaxies)), bool)
        ngood, nround = np.zeros(n, int), np.zeros(n, int)
        for i, g in enumerate(galaxies):
            d = read(a, g, comp, 3 + mpt + mfp)
            if len(d) != n:
                raise SystemExit(f"{g} comp {comp}: {len(d)} rows, the library has {n}")
            P, D = d[:, 3:3 + mfp], d[:, 3 + mpt:3 + mpt + mfp]
            with np.errstate(all="ignore"):
                c = np.log(2.0) + np.log(np.abs(P) / D)
            c = np.where(np.isfinite(P) & (P != 0) & np.isfinite(D) & (D > 0), c, 0.0)
            po = os.path.join(galaxy_out_dir(a.data_dir, a.run_name, "rhoTrue", g, comp), f"negloglike_comp{comp}.dat")
            o = pd.read_csv(po, sep=r"\s+", header=None, usecols=[0], dtype=np.float64).to_numpy()[:, 0][d[:, 2].astype(int)]
            lost = np.isfinite(o) & np.isin(d[:, 2].astype(int), pairs.get((comp, g), []))   # ruined by the rounding
            v = np.where(lost, o, d[:, 0])
            bad = ~np.isfinite(v) | (v > ref[i, 0] + a.excess)            # the fit itself failed
            good = ~lost & ~bad & np.isfinite(d[:, 1])
            nll += np.where(bad, ref[i, 0], np.where(np.isfinite(v), v, 0.0))
            cl += np.where(good, d[:, 1], 0.0)
            cost += np.where(good[:, None], c, 0.0)
            ngood += good
            nround += lost
            nf += bad
            failed[:, i] = ~good
        with np.errstate(all="ignore"):
            scale = np.where(ngood >= 10, len(galaxies) / np.maximum(ngood, 1), np.nan)
        cl, cost = cl * scale, cost * scale[:, None]
        some = failed.any(axis=1) | a.merged
        ok = some & (nf <= a.max_failed) & np.isfinite(cl)
        print(f"comp {comp}: {int(((nround > 0) & ok).sum())} rows with rounding damage considered", flush=True)
        for prior in a.priors.split(",") + ["aifeyn"]:
            pr = aifeyn if prior == "aifeyn" else load_fn_prior(a.prior_lib, prior, comp, n)
            dl = np.where(ok, nll + cl + pr, np.inf)
            for r in np.where(dl < a.all_local_max)[0]:
                if not excluded(fcn[r], excl) and dl[r] < redo.get((comp, r), (np.inf,))[0]:
                    redo[(comp, r)] = (dl[r], prior, fcn[r], [galaxies[j] for j in np.where(failed[r])[0]])
            if prior == "aifeyn":
                continue
            for k in screen_comp(comp, fcn, np.where(ok, pr, np.inf), nll, cl, cost, a.threshold, 4):
                key = (comp, k["row"], ",".join(map(str, k["global_idx"])))
                if key in old or excluded(k["function"], excl):
                    continue
                if (comp, round(k["negloglike_sum"], 1), round(k["max_gain"], 1)) in old_fit:
                    continue
                k["failed"] = int(failed[k["row"]].sum())
                if key not in cands:
                    cands[key] = dict(k, priors={prior})
                else:
                    cands[key]["priors"].add(prior)
                    if k["DL_optimistic"] < cands[key]["DL_optimistic"]:
                        cands[key].update(DL_local=k["DL_local"], DL_optimistic=k["DL_optimistic"])
        print(f"comp {comp}: {n} functions, {len(cands)} missed candidates so far  ({time.time() - t0:.0f} s)", flush=True)

    out, seen = [], set()
    for k in sorted(cands.values(), key=lambda k: k["DL_optimistic"]):
        key = (k["comp"], round(k["DL_local"], 4), round(k["max_gain"], 4))   # rewrites with identical fits
        if key not in seen:
            seen.add(key)
            out.append(k)
    path = os.path.join(mixed, "global_local_candidates_rounding.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["comp", "row", "function", "global_idx", "DL_local", "negloglike_sum", "max_gain", "DL_optimistic", "priors", "failed"])
        for k in out:
            w.writerow([k["comp"], k["row"], k["function"], ",".join(map(str, k["global_idx"])), f"{k['DL_local']:.4f}",
                        f"{k['negloglike_sum']:.4f}", f"{k['max_gain']:.4f}", f"{k['DL_optimistic']:.4f}",
                        ",".join(sorted(k["priors"])), k["failed"]])
    fails = np.array([k["failed"] for k in out])
    print(f"\n{len(out)} missed candidates with optimistic DL < {a.threshold:g}")
    for t in (np.round(a.threshold - np.arange(100, 0, -20)) if a.min_points else (3060, 3080, 3100, 3120, 3140)):
        print(f"   optimistic DL below {t}: {sum(k['DL_optimistic'] < t for k in out)}")
    for k in out:
        if (k["comp"], k["row"]) in ((7, 10076), (7, 10451)):
            print("   simplified winner:", k["comp"], k["row"], k["function"], k["global_idx"], f"optimistic {k['DL_optimistic']:.1f}, failed {k['failed']}")
    print("->", path)
    path = os.path.join(mixed, "all_local_rounding.csv")
    rows = sorted(redo.items(), key=lambda t: t[1][0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["comp", "row", "function", "DL_if_fixed", "prior", "n_failed", "galaxies"])
        for (c, r), (d, pr, fn, g) in rows:
            w.writerow([c, r, fn, f"{d:.2f}", pr, len(g), ",".join(g)])
    print(f"\nALL-LOCAL: {len(rows)} functions with failed galaxies could have DL < {a.all_local_max:g}; the best:")
    shown = set()
    for (c, r), (d, pr, fn, g) in rows:
        if fn not in shown and len(shown) < 25:
            shown.add(fn)
            print(f"   c{c} row {r} {fn}   DL ~ {d:.1f} ({pr}), {len(g)} galaxies")
    print("->", path)


if __name__ == "__main__":
    main()
