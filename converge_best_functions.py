"""Convergence of the best functions over several optimiser budgets, and the best-of-all-runs result.

The best functions (library from make_mightee_best_library.py) are re-run with larger optimiser
budgets (verify_mightee_glamdring.sh with OPT_SCALE = 3, 10, ...). For every galaxy and variant:

  * the run with the lowest -logL is kept (with its codelen) and written as a run of its own
    (default output_mightee_best_fml_rhoTrue/), to be ranked like any other run;
  * a (galaxy, function) is converged when the largest-budget run does not improve the best -logL
    of the earlier runs by more than --tol (0.01); a function is converged when the summed
    improvement is below --tol-sum (0.1 nats).

Runs are given in increasing budget; ':full' = run on the full library:

    python3 converge_best_functions.py --comps 6,7,8,9 --lib mightee_best_library/core_maths \
        --full-lib $ESR_FUNCTION_LIBRARY_DIR --runs mightee_fml:full mightee_verify_fml mightee_verify10_fml

Outputs in fitting/output/output_<--best-run>_rhoTrue/: <galaxy>/comp<N>/codelen_matches_comp<N>.dat
and convergence/{per_function.csv, not_converged.csv, galaxies_to_rerun.txt, summary.txt}.
"""
import argparse
import csv
import os

import numpy as np
import pandas as pd


def lines(path):
    with open(path) as f:
        return [l.rstrip("\n").strip() for l in f]


def read_table(path):
    return pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64,
                       float_precision="round_trip").to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comps", required=True)
    ap.add_argument("--lib", required=True, help="best-functions library (the verify runs' library)")
    ap.add_argument("--full-lib", default=None, help="full library, for runs marked ':full'")
    ap.add_argument("--runs", nargs="+", required=True, help="run names in increasing budget")
    ap.add_argument("--rho-tag", default="rhoTrue")
    ap.add_argument("--best-run", default="mightee_best_fml", help="name of the best-of-runs output run")
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--tol", type=float, default=0.01, help="per galaxy")
    ap.add_argument("--tol-sum", type=float, default=0.1, help="per function, summed over galaxies")
    a = ap.parse_args()
    if len(a.runs) < 2:
        raise SystemExit("give at least two runs")
    out_base = os.path.join(os.getcwd(), "fitting", "output")
    best_dir = os.path.join(out_base, f"output_{a.best_run}_{a.rho_tag}")
    if any(r.split(":")[0] == a.best_run for r in a.runs):
        raise SystemExit("--best-run must differ from the input runs")
    runs = [(r.split(":")[0], r.endswith(":full")) for r in a.runs]
    galaxies = [g for g in lines(a.galaxy_file) if g]
    conv_dir = os.path.join(best_dir, "convergence")
    os.makedirs(conv_dir, exist_ok=True)

    per_rows, not_conv, chosen_count = [], [], np.zeros(len(runs), int)
    for comp in [int(c) for c in a.comps.split(",")]:
        uniq = lines(os.path.join(a.lib, f"compl_{comp}", f"unique_equations_{comp}.txt"))
        v_all = lines(os.path.join(a.lib, f"compl_{comp}", f"all_equations_{comp}.txt"))
        idx = np.atleast_1d(np.loadtxt(os.path.join(a.lib, f"compl_{comp}", f"matches_{comp}.txt"))).astype(int)
        full_rows = None
        if any(full for _, full in runs):
            f_all = lines(os.path.join(a.full_lib, f"compl_{comp}", f"all_equations_{comp}.txt"))
            row_of = {}
            for i, s in enumerate(f_all):
                row_of.setdefault(s, i)
            full_rows = np.array([row_of.get(s, -1) for s in v_all])
            if (full_rows < 0).any():
                raise SystemExit(f"comp {comp}: {int((full_rows < 0).sum())} variants not in the full library")
        for g in galaxies:
            tabs = []
            for name, full in runs:
                p = os.path.join(out_base, f"output_{name}_{a.rho_tag}", g, f"comp{comp}", f"codelen_matches_comp{comp}.dat")
                if not os.path.exists(p):
                    tabs.append(None)
                    continue
                t = read_table(p)
                t = t[full_rows] if full else t
                if len(t) != len(v_all):
                    raise SystemExit(f"{p}: {len(t)} rows, expected {len(v_all)}")
                tabs.append(t)
            have = [k for k, t in enumerate(tabs) if t is not None]
            if not have:
                print(f"  {g} comp {comp}: no run has results -- skipped")
                continue
            ncol = {tabs[k].shape[1] for k in have}
            if len(ncol) > 1:
                raise SystemExit(f"{g} comp {comp}: runs have different column counts {ncol}")
            nll = np.stack([tabs[k][:, 0] if tabs[k] is not None else np.full(len(v_all), np.nan) for k in range(len(runs))])
            dl = np.stack([tabs[k][:, 0] + tabs[k][:, 1] if tabs[k] is not None else np.full(len(v_all), np.nan)
                           for k in range(len(runs))])
            # best run per variant row = lowest -logL (its codelen comes with it); ties -> lower codelen
            nll_f = np.where(np.isfinite(dl), nll, np.inf)
            dl_f = np.where(np.isfinite(dl), dl, np.inf)
            order = np.lexsort((dl_f, np.round(nll_f, 9)), axis=0)
            pick = order[0]
            best = np.array([tabs[pick[i]][i] if tabs[pick[i]] is not None else tabs[have[0]][i]
                             for i in range(len(v_all))])
            best[:, 2] = idx                                     # unique-function index of THIS library
            for k in range(len(runs)):
                chosen_count[k] += int(np.sum((pick == k) & np.isfinite(dl_f.min(axis=0))))
            d = os.path.join(best_dir, g, f"comp{comp}")
            os.makedirs(d, exist_ok=True)
            np.savetxt(os.path.join(d, f"codelen_matches_comp{comp}.dat"), best)

            # convergence per unique function: its best -logL over variants, per run
            for u in range(len(uniq)):
                rows = np.where(idx == u)[0]
                per_run = []
                for k in range(len(runs)):
                    v = nll[k, rows]
                    v = v[np.isfinite(v)]
                    per_run.append(float(v.min()) if len(v) else np.nan)
                fin = [x for x in per_run if np.isfinite(x)]
                if not fin:
                    continue
                best_nll = min(fin)
                # 'last run' = the largest budget that was run for THIS galaxy (a later run may
                # cover only the galaxies still not converged; the others keep their last check)
                k_last = max(k for k, x in enumerate(per_run) if np.isfinite(x))
                earlier = [x for x in per_run[:k_last] if np.isfinite(x)]
                best_before = min(earlier) if earlier else np.inf
                gain_last = best_before - best_nll          # >= 0: what the last budget added
                converged = gain_last <= a.tol
                last = per_run[-1]
                per_rows.append([g, comp, uniq[u]] + per_run + [best_nll, last - best_nll if np.isfinite(last) else np.nan,
                                                                 gain_last, int(converged)])
                if not converged:
                    not_conv.append([g, comp, uniq[u]] + per_run + [best_nll])
        print(f"comp {comp}: done", flush=True)

    names = [n for n, _ in runs]
    with open(os.path.join(conv_dir, "per_function.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["galaxy", "comp", "function"] + [f"nll_{n}" for n in names]
                   + ["nll_best", "last_minus_best", "gain_from_last_run", "converged"])
        w.writerows(per_rows)
    # function level: the last run's improvement of the best fit, summed over galaxies
    fn = {}
    for r in per_rows:
        k = (r[1], r[2])
        n_, s_, b_ = fn.get(k, (0, 0.0, 0))
        fn[k] = (n_ + 1, s_ + (r[-2] if np.isfinite(r[-2]) else 0.0), b_ + (1 - r[-1]))
    fn_rows = sorted(([c, f_, n_, b_, s_, int(s_ <= a.tol_sum)] for (c, f_), (n_, s_, b_) in fn.items()),
                     key=lambda r: -r[4])
    with open(os.path.join(conv_dir, "function_convergence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comp", "function", "n_galaxies", "n_galaxies_not_converged", "summed_gain_from_last_run", "converged"])
        w.writerows(fn_rows)
    with open(os.path.join(conv_dir, "not_converged.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["galaxy", "comp", "function"] + [f"nll_{n}" for n in names] + ["nll_best"])
        w.writerows(sorted(not_conv, key=lambda r: (r[1], r[2], r[0])))
    gals = sorted({r[0] for r in not_conv}, key=galaxies.index)
    with open(os.path.join(conv_dir, "galaxies_to_rerun.txt"), "w") as f:
        f.write("\n".join(gals) + ("\n" if gals else ""))

    arr = np.array([[r[3 + k] for k in range(len(runs))] + [r[3 + len(runs)]] for r in per_rows], dtype=float)
    n_fn_conv = sum(r[5] for r in fn_rows)
    lines_out = [f"{len(fn_rows)} functions: {n_fn_conv} converged, {len(fn_rows) - n_fn_conv} not "
                 f"(last run improves the summed best -logL by > {a.tol_sum}).",
                 f"{len(per_rows)} (galaxy, function) pairs, {len(not_conv)} where the last run improved the best "
                 f"by > {a.tol}, in {len(gals)} galaxies.",
                 "variant rows taken from each run in the best-of-runs files: "
                 + ", ".join(f"{n} {c}" for n, c in zip(names, chosen_count)), ""]
    for k, n in enumerate(names):
        gap = arr[:, k] - arr[:, -1]
        gap = gap[np.isfinite(gap)]
        lines_out.append(f"{n:<28} -logL minus best: median {np.median(gap):.4f}, "
                         f"> {a.tol}: {(gap > a.tol).sum()}, > 0.1: {(gap > 0.1).sum()}, > 1: {(gap > 1).sum()}, max {gap.max():.2f}")
    bad = [r for r in fn_rows if not r[5]]
    if bad:
        lines_out += ["", "functions NOT converged (summed improvement from the last run, galaxies):"]
        for c, f_, n_, b_, s_, _ in bad:
            lines_out.append(f"  c{c} {f_:<45} {s_:8.3f}  {b_}/{n_}")
    text = "\n".join(lines_out)
    print(text)
    with open(os.path.join(conv_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nbest-of-runs files: {best_dir}/<galaxy>/comp<N>/  (rank them with compare_fn_priors.py "
          f"--run-name {a.best_run})")


if __name__ == "__main__":
    main()
