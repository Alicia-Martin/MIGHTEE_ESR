"""Global/local candidates that screen_global_local.py missed because the all-local fit FAILED in some galaxies.

One galaxy with -logL ~ 1e5 ruins the summed DL, although the function may be excellent. Here a galaxy whose
-logL is more than --excess above that of the reference 1/(x**2 + x) in the same galaxy counts as failed, and
is given the reference's -logL and codelen instead. The screening is otherwise the same as in
screen_global_local.py (same optimistic DL). Functions with more than --max-failed failed galaxies are not kept.

  python3 screen_failed_fits.py --comps 1,2,3,4,5,6,7,8,9 --threshold 3160 --fn-library-dir $FULL
Output (candidates not in --already): MIXED/global_local_candidates_failed_fits.csv + a summary.
Also MIXED/all_local_failed_fits.csv: functions whose ALL-LOCAL DL (failed galaxies replaced in the same way) is
below --all-local-max with any prior or aifeyn, with the galaxies to re-fit.
"""
import argparse, csv, os, time
import numpy as np
import pandas as pd
from combine_all_galaxies import galaxy_out_dir, max_param_total, resolve_fn_dir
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
    p.add_argument("--max-failed", type=int, default=20)
    p.add_argument("--priors", default="katz_physics_2,kn_tuned_physics_3")
    p.add_argument("--prior-lib", default="fnprior_library/core_maths")
    p.add_argument("--exclude", default="nested_pow,xpowx")
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--already", default=None)
    a = p.parse_args()
    mixed = os.path.join(a.data_dir, "fitting", "output", f"output_{a.run_name}_rhoTrue", "MIXED")
    already = a.already or os.path.join(mixed, "global_local_candidates_top10_katz_kn.csv")
    old = {(int(r["comp"]), int(r["row"]), r["global_idx"]) for r in csv.DictReader(open(already, newline=""), delimiter=";")}
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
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

    cands, redo = {}, {}
    for comp in [int(c) for c in a.comps.split(",")]:
        t0 = time.time()
        fcn, aifeyn = load_allfcn_and_aifeyn(fn_dir, comp)
        mpt = max_param_total(comp, True)
        mfp, n = mpt - 2, len(fcn)
        nll, cl, cost, nf = np.zeros(n), np.zeros(n), np.zeros((n, mfp)), np.zeros(n, int)
        failed = np.zeros((n, len(galaxies)), bool)
        for i, g in enumerate(galaxies):
            d = read(a, g, comp, 3 + mpt + mfp)
            if len(d) != n:
                raise SystemExit(f"{g} comp {comp}: {len(d)} rows, the library has {n}")
            P, D = d[:, 3:3 + mfp], d[:, 3 + mpt:3 + mpt + mfp]
            with np.errstate(all="ignore"):
                c = np.log(2.0) + np.log(np.abs(P) / D)
            c = np.where(np.isfinite(P) & (P != 0) & np.isfinite(D) & (D > 0), c, 0.0)
            bad = ~np.isfinite(d[:, 0]) | ~np.isfinite(d[:, 1]) | (d[:, 0] > ref[i, 0] + a.excess)
            nll += np.where(bad, ref[i, 0], d[:, 0])
            cl += np.where(bad, ref[i, 1], d[:, 1])
            cost += np.where(bad[:, None], 0.0, c)
            nf += bad
            failed[:, i] = bad
        ok = (nf > 0) & (nf <= a.max_failed)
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
                k["failed"] = int(nf[k["row"]])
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
    path = os.path.join(mixed, "global_local_candidates_failed_fits.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["comp", "row", "function", "global_idx", "DL_local", "negloglike_sum", "max_gain", "DL_optimistic", "priors", "failed"])
        for k in out:
            w.writerow([k["comp"], k["row"], k["function"], ",".join(map(str, k["global_idx"])), f"{k['DL_local']:.4f}",
                        f"{k['negloglike_sum']:.4f}", f"{k['max_gain']:.4f}", f"{k['DL_optimistic']:.4f}",
                        ",".join(sorted(k["priors"])), k["failed"]])
    fails = np.array([k["failed"] for k in out])
    print(f"\n{len(out)} missed candidates with optimistic DL < {a.threshold:g}")
    for m in (1, 2, 5, 10, 20):
        print(f"   at most {m:2d} failed galaxies: {(fails <= m).sum()}")
    for k in out:
        if (k["comp"], k["row"]) in ((7, 10076), (7, 10451)):
            print("   simplified winner:", k["comp"], k["row"], k["function"], k["global_idx"], f"optimistic {k['DL_optimistic']:.1f}, failed {k['failed']}")
    print("->", path)
    path = os.path.join(mixed, "all_local_failed_fits.csv")
    rows = sorted(redo.items(), key=lambda t: t[1][0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["comp", "row", "function", "DL_if_fixed", "prior", "n_failed", "galaxies"])
        for (c, r), (d, pr, fn, g) in rows:
            w.writerow([c, r, fn, f"{d:.2f}", pr, len(g), ",".join(g)])
    print(f"\nALL-LOCAL: {len(rows)} functions with failed galaxies could have DL < {a.all_local_max:g}; the best:")
    for (c, r), (d, pr, fn, g) in rows[:15]:
        print(f"   c{c} {fn}   DL ~ {d:.1f} ({pr}), {len(g)} failed")
    print("->", path)


if __name__ == "__main__":
    main()
