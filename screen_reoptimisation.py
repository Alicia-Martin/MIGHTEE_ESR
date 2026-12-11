"""Which un-verified functions could still move into the top of the ranking with a larger optimiser budget?

For the verified functions (converge_best_functions.py), the largest DL improvement over production is
measured per number of shape parameters and used as a bound for the others. A function is a candidate if

    DL_production - DL_best_final < bound(n_params) * --safety + --window   (defaults 1.5, 10)

Inputs: the per-comp tables global_final_<N>.dat of the production run and of the best-of-runs run.

    python3 screen_reoptimisation.py --comps 1,2,3,4,5,6,7,8,9 --lib mightee_best_library/core_maths \
        --full-lib $ESR_FUNCTION_LIBRARY_DIR

Output: candidates_<subset>.csv and candidates_all.txt ('comp;function', for make_mightee_best_library.py --extra).
"""
import argparse
import csv
import os
import re

import numpy as np


def lines(path):
    with open(path) as f:
        return [l.rstrip("\n").strip() for l in f]


def n_params(fn):
    return len(set(re.findall(r"\ba(\d+)\b", fn)))


def read_comp_table(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return [(r[1].strip(), float(r[2])) for r in csv.reader(f, delimiter=";")]


class Lib:
    """variant string -> unique function string, for one library and comp"""
    def __init__(self, lib, comp):
        d = os.path.join(lib, f"compl_{comp}")
        self.uniq = lines(os.path.join(d, f"unique_equations_{comp}.txt"))
        self.exact = set(self.uniq)
        self.all = lines(os.path.join(d, f"all_equations_{comp}.txt")) if os.path.exists(
            os.path.join(d, f"all_equations_{comp}.txt")) else []
        self.match = [int(float(m)) for m in lines(os.path.join(d, f"matches_{comp}.txt"))] if self.all else []
        self.row = {}
        for i, s in enumerate(self.all):
            self.row.setdefault(s, i)

    def unique_of(self, variant):
        if variant in self.exact:
            return variant
        i = self.row.get(variant)
        return self.uniq[self.match[i]] if i is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comps", required=True)
    ap.add_argument("--lib", required=True, help="best-functions library")
    ap.add_argument("--full-lib", required=True)
    ap.add_argument("--prod-run", default="mightee_fml")
    ap.add_argument("--best-run", default="mightee_best_fml")
    ap.add_argument("--rho-tag", default="rhoTrue")
    ap.add_argument("--subsets", default="GLOBAL,GLOBAL_minpts4,GLOBAL_minpts5")
    ap.add_argument("--safety", type=float, default=1.5)
    ap.add_argument("--window", type=float, default=10.0)
    a = ap.parse_args()
    base = os.path.join(os.getcwd(), "fitting", "output")
    out_dir = os.path.join(base, f"output_{a.best_run}_{a.rho_tag}", "screen")
    os.makedirs(out_dir, exist_ok=True)
    comps = [int(c) for c in a.comps.split(",")]
    report, all_cands = [], set()

    for sub in a.subsets.split(","):
        prod, final = {}, {}
        for comp in comps:
            full = Lib(a.full_lib, comp)
            pt = read_comp_table(os.path.join(base, f"output_{a.prod_run}_{a.rho_tag}", sub, f"comp{comp}", f"global_final_{comp}.dat"))
            if pt is None:
                continue
            for v, dl in pt:
                u = full.unique_of(v) or v
                prod[(comp, u)] = min(dl, prod.get((comp, u), np.inf))
            if os.path.exists(os.path.join(a.lib, f"compl_{comp}", f"matches_{comp}.txt")):
                mini = Lib(a.lib, comp)
                ft = read_comp_table(os.path.join(base, f"output_{a.best_run}_{a.rho_tag}", sub, f"comp{comp}", f"global_final_{comp}.dat"))
                for v, dl in ft or []:
                    u = mini.unique_of(v) or v
                    final[(comp, u)] = min(dl, final.get((comp, u), np.inf))
        if not prod or not final:
            report.append(f"{sub}: missing production or final tables -- skipped")
            continue
        verified = {k for k in final if k in prod}
        dl_best = min(min(final.values()), min(v for k, v in prod.items() if k not in final))
        # improvement of every verified function, by number of shape parameters
        gain = {}
        for k in verified:
            gain.setdefault(n_params(k[1]), []).append(prod[k] - final[k])
        bound = {n: max(0.0, max(g)) for n, g in gain.items()}
        report += [f"=== {sub}: {len(verified)} verified functions, {len(prod)} in production; "
                   f"best final DL {dl_best:.2f}",
                   f"{'params':>6} {'n':>4} {'median gain':>11} {'90%':>8} {'max (bound)':>11}"]
        for n in sorted(gain):
            g = np.array(gain[n])
            report.append(f"{n:>6} {len(g):>4} {np.median(g):>11.2f} {np.percentile(g, 90):>8.2f} {bound[n]:>11.2f}")
        top_bound = max(bound.values())
        cands = []
        for k, dl in prod.items():
            if k in final:
                continue
            b = bound.get(n_params(k[1]), top_bound) * a.safety + a.window
            if dl - dl_best < b:
                cands.append((dl - dl_best, k[0], k[1], n_params(k[1]), b))
        cands.sort()
        with open(os.path.join(out_dir, f"candidates_{sub}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dDL_production_vs_best", "comp", "function", "n_params", "bound_x_safety_plus_window"])
            w.writerows(cands)
        all_cands |= {(c, fn) for _, c, fn, _, _ in cands}
        by_n = {}
        for c in cands:
            by_n[c[3]] = by_n.get(c[3], 0) + 1
        report.append(f"un-verified functions that could end within {a.window} of the best (bound x {a.safety} + {a.window}): {len(cands)} "
                      f"(by n_params: {dict(sorted(by_n.items()))})")
        report += [f"   dDL {d:7.2f}  c{c}  {fn}" for d, c, fn, _, _ in cands[:10]] + [""]

    with open(os.path.join(out_dir, "candidates_all.txt"), "w") as f:
        for c, fn in sorted(all_cands):
            f.write(f"{c};{fn}\n")
    report.append(f"{len(all_cands)} distinct candidates over all subsets -> {out_dir}/candidates_all.txt")
    text = "\n".join(report)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
