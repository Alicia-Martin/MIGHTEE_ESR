"""Combined MIGHTEE ranking, all-local + global/local, for one or more function priors.

  all-local rows   final table from final_ranking.py (production + verified best-of-runs):
                   output_<final-run>_rhoTrue/{GLOBAL | FNPRIOR_<prior>}/global_final_all_comps<suffix>.dat
  global/local     nested re-fits from nested_global_local.py:
                   output_<mixed-run>_rhoTrue/MIXED/mixed_results_*.csv
                   (the fit does not depend on the prior: DL = DL_mixed - aifeyn + prior of that row)

For each prior both lists are ranked together by DL. Duplicates: within the global/local
fits, a row whose -logL (2 d.p.) equals a better-placed global/local row is dropped (rewrites of the same
fit; the same candidate re-fitted in several result files keeps its best fit); the all-local table is
already de-duplicated; across types nothing is dropped (a global/local fit is not an all-local fit).
--exclude (default nested_pow,xpowx) removes the same functions from the global/local rows as the
all-local table suffix (default _no_nested_pow_no_xpowx) does from the all-local ones.
Global/local fits use every galaxy, so only the all-galaxies tables are combined.

    python3 build_mixed_ranking.py --priors aifeyn,katz_physics_2,kn_tuned_physics_3

Output: output_<final-run>_rhoTrue/MIXED_<prior>/combined_ranking<suffix>.{dat,txt} and
MIXED_summary<suffix>.txt (top functions for every prior, side by side).
"""
import argparse
import csv
import glob
import os
from dedup import dedup, fp_of

import numpy as np
from prettytable import PrettyTable

from screen_global_local import excluded, load_fn_prior


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--priors", default="aifeyn,katz_physics_2,kn_tuned_physics_3")
    ap.add_argument("--prior-lib", default="fnprior_library/core_maths")
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--mixed-run", default="mightee_fml", help="run whose MIXED/ folder has the nested re-fits")
    ap.add_argument("--mixed-folder", default="MIXED", help="folder with the global/local fits, e.g. MIXED_restarts")
    ap.add_argument("--rho-tag", default="rhoTrue")
    ap.add_argument("--suffix", default="_no_nested_pow_no_xpowx", help="all-local table suffix")
    ap.add_argument("--exclude", default="nested_pow,xpowx")
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--n-summary", type=int, default=10)
    ap.add_argument("--min-points", type=int, default=None,
                    help="galaxy subset, e.g. 5: all-local tables from <sub>_minpts5/, global/local fits from "
                         "MIXED_minpts5/ (run screen_global_local.py and nested_global_local.py with the "
                         ">= 5 points galaxy file and --out-dir .../MIXED_minpts5)")
    a = ap.parse_args()
    base = os.path.join(os.getcwd(), "fitting", "output")
    final_dir = os.path.join(base, f"output_{a.final_run}_{a.rho_tag}")
    excl = {e for e in a.exclude.split(",") if e}
    mp = f"_minpts{a.min_points}" if a.min_points else ""

    # global/local fits (prior-independent), best fit per (comp, row, subset)
    mixed_dir = os.path.join(base, f"output_{a.mixed_run}_{a.rho_tag}", f"{a.mixed_folder}{mp}")
    files = sorted(glob.glob(os.path.join(mixed_dir, "mixed_results_*.csv")))
    if not files:
        raise SystemExit(f"no mixed_results_*.csv in {mixed_dir}")
    fits = {}
    for p in files:
        for r in csv.DictReader(open(p, newline=""), delimiter=";"):
            if excluded(r["function"], excl):
                continue
            k = (int(r["comp"]), int(r["row"]), r["global_idx"])
            dl = float(r["DL_mixed"])
            if np.isfinite(dl) and (k not in fits or dl < fits[k]["DL_mixed"]):
                fits[k] = dict(comp=k[0], row=k[1], function=r["function"], global_idx=r["global_idx"],
                               global_values=r["global_values"], DL_mixed=dl, aifeyn=float(r["aifeyn"]),
                               negloglike=float(r["negloglike_sum"]),
                               codelen=float(r["codelen_local"]) + float(r["codelen_global"]),
                               fp=fp_of([r.get("negloglike_fp")], 0),
                               converged=r.get("outer_converged", ""))
    print(f"{len(fits)} global/local fits from {len(files)} files (after --exclude {','.join(sorted(excl))})")

    summary, tops = [], {}
    for prior in [p for p in a.priors.split(",") if p]:
        sub = ("GLOBAL" if prior == "aifeyn" else f"FNPRIOR_{prior}") + mp
        tpath = os.path.join(final_dir, sub, f"global_final_all_comps{a.suffix}.dat")
        if not os.path.exists(tpath):
            summary.append(f"[{prior}] {tpath} not found (run final_ranking.py{'' if prior == 'aifeyn' else ' --prior ' + prior})")
            continue
        rows = []
        for r in csv.reader(open(tpath, newline=""), delimiter=";"):
            rows.append(dict(type="all-local", function=r[1].strip(), comp=int(r[2]), global_idx="", global_values="",
                             DL=float(r[3]), negloglike=float(r[4]), codelen=float(r[5]), prior=float(r[6]),
                             status=r[7] if len(r) > 7 else "", fp=fp_of(r, 8)))
        cache = {}
        gl = []
        for f in fits.values():
            if prior == "aifeyn":
                pr = f["aifeyn"]
            else:
                if f["comp"] not in cache:
                    n_rows = sum(1 for _ in open(os.path.join(a.prior_lib, f"compl_{f['comp']}",
                                                              f"all_equations_{f['comp']}.txt")))
                    cache[f["comp"]] = load_fn_prior(a.prior_lib, prior, f["comp"], n_rows)
                pr = float(cache[f["comp"]][f["row"]])
            dl = f["DL_mixed"] - f["aifeyn"] + pr
            if np.isfinite(dl):
                gl.append(dict(type="global/local", function=f["function"], comp=f["comp"], global_idx=f["global_idx"],
                               global_values=f["global_values"], DL=dl, negloglike=f["negloglike"], codelen=f["codelen"],
                               fp=f["fp"],
                               prior=pr, status="outer converged" if str(f["converged"]) in ("True", "1") else
                               f"outer converged={f['converged']}"))
        gl_d = dedup(gl)   # same -logL in every galaxy (dedup.py)
        ranked = sorted(rows + gl_d, key=lambda r: (r["DL"], r["comp"]))
        out = os.path.join(final_dir, f"MIXED{mp}_{prior}")
        os.makedirs(out, exist_ok=True)
        pt = PrettyTable(["Rank", "Type", "Function", "Global", "Comp", "DL", "dDL", "-logL", "Codelen", "Prior", "Status"])
        with open(os.path.join(out, f"combined_ranking{a.suffix}.dat"), "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            for i, r in enumerate(ranked):
                w.writerow([i, r["function"], r["comp"], r["DL"], r["negloglike"], r["codelen"], r["prior"], r["type"],
                            r["global_idx"], r["global_values"], r["status"]])
                if i < a.top_n:
                    g = f"a{r['global_idx'].replace(',', ',a')} = {r['global_values']}" if r["global_idx"] else ""
                    pt.add_row([i, r["type"], r["function"], g, r["comp"], f"{r['DL']:.2f}", f"{r['DL'] - ranked[0]['DL']:.2f}",
                                f"{r['negloglike']:.2f}", f"{r['codelen']:.2f}", f"{r['prior']:.2f}", r["status"]])
        with open(os.path.join(out, f"combined_ranking{a.suffix}.txt"), "w") as fo:
            print(pt, file=fo)
        summary.append(f"=== {prior}{mp}: {len(rows)} all-local + {len(gl_d)} global/local ({len(gl)} before de-duplication)")
        for i, r in enumerate(ranked[:a.n_summary]):
            g = f"  [global a{r['global_idx'].replace(',', ',a')}]" if r["global_idx"] else ""
            summary.append(f"   {i:2d}  c{r['comp']}  dDL {r['DL'] - ranked[0]['DL']:7.2f}  {r['function']}{g}")
        summary.append("")
    text = "\n".join(summary)
    print(text)
    with open(os.path.join(final_dir, f"MIXED{mp}_summary{a.suffix}.txt"), "w") as fo:
        fo.write(text + "\n")
    print(f"-> {final_dir}/MIXED_<prior>/")


if __name__ == "__main__":
    main()
