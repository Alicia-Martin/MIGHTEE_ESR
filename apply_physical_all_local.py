"""All-local tables with physical fits only.

For every row with re-fits (physical_all_local.py), each galaxy uses its own fit if it is physical and
not worse than the re-fit, else the re-fit; a galaxy with no physical fit removes the function.
Rows are then de-duplicated (same -logL to 0.01) and re-ranked.

    python3 apply_physical_all_local.py --fn-library-dir $FULL [--min-points 5]

Output next to the input table: global_final_all_comps<suffix>_physical.dat (status gets '+refit k')
and global_results_pretty_all_comps<suffix>_physical.txt.
"""
import argparse, csv, os
import numpy as np
from prettytable import PrettyTable
from combine_all_galaxies import DATA_FILE, galaxy_subsets
from positivity_check import load_fits, load_refits, make_f, source_of, verdict
from dedup import dedup, fp_of, galaxy_weight


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--priors", default="katz_physics_2,kn_tuned_physics_3")
    ap.add_argument("--min-points", type=int, default=None)
    ap.add_argument("--suffix", default="_no_nested_pow_no_xpowx")
    ap.add_argument("--refits", default=None, help="default fitting/output/output_<run-name>_rhoTrue/ALLLOCAL_physical")
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--run-name", default="mightee_fml")
    ap.add_argument("--best-run", default="mightee_best_fml")
    ap.add_argument("--lib", default="mightee_best_library/core_maths")
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--data-file", default=DATA_FILE)
    ap.add_argument("--data-dir", default=os.getcwd())
    ap.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    ap.add_argument("--top-n", type=int, default=200)
    a = ap.parse_args()
    if not a.fn_library_dir:
        raise SystemExit("give --fn-library-dir (full library)")
    mp = f"_minpts{a.min_points}" if a.min_points else ""
    base = os.path.join(a.data_dir, "fitting", "output")
    refdir = a.refits or os.path.join(base, f"output_{a.run_name}_rhoTrue", "ALLLOCAL_physical")
    refits = load_refits(refdir)
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    if a.min_points:
        galaxies = galaxy_subsets(galaxies, a.data_file, [a.min_points])[1][1]
    gset = set(galaxies)
    print(f"{len(refits)} physical re-fits in {refdir}; {len(galaxies)} galaxies")
    by_fn = {}
    for (comp, fcn, g), r in refits.items():
        if g in gset:
            by_fn.setdefault((comp, fcn), {})[g] = r

    for prior in a.priors.split(","):
        d = os.path.join(base, f"output_{a.final_run}_rhoTrue", f"FNPRIOR_{prior}{mp}")
        rows = list(csv.reader(open(os.path.join(d, f"global_final_all_comps{a.suffix}.dat"), newline=""), delimiter=";"))
        need = {}
        for r in rows:
            k = (int(r[2]), r[1].strip())
            if k in by_fn:
                need.setdefault((k[0], source_of(r[7] if len(r) > 7 else "")), set()).add(k[1])
        fits = load_fits(need, sorted({g for v in by_fn.values() for g in v}), a)
        out, n_changed, dropped, gains = [], 0, [], []
        for r in rows:
            fcn, comp = r[1].strip(), int(r[2])
            dl, nll, cl, status = float(r[3]), float(r[4]), float(r[5]), (r[7] if len(r) > 7 else "")
            fp = fp_of(r, 8)
            ref = by_fn.get((comp, fcn))
            if ref:
                n, f = make_f(fcn)
                src, k_used, lost = source_of(status), 0, False
                gain = 0.0
                for g, rf in ref.items():
                    own = fits.get((comp, src, fcn, g))
                    if own is None:
                        lost = True
                        break
                    new_nll, new_cl = float(rf["negloglike"]), float(rf["codelen"])
                    new_ok = np.isfinite(new_nll) and np.isfinite(new_cl)
                    if verdict(f, own["p"][:n])[0] == "OK":
                        # own fit physical: the re-fit replaces it only if it is better (convergence check)
                        if not new_ok or new_nll + new_cl >= own["nll"] + own["codelen"]:
                            continue
                        gain += own["nll"] + own["codelen"] - new_nll - new_cl
                    elif not new_ok:
                        lost = True
                        break
                    dl += new_nll + new_cl - own["nll"] - own["codelen"]
                    nll += new_nll - own["nll"]
                    fp += galaxy_weight(g) * (new_nll - own["nll"])
                    cl += new_cl - own["codelen"]
                    k_used += 1
                if lost:
                    dropped.append(fcn)
                    continue
                if k_used:
                    n_changed += 1
                    status = f"{status} +refit {k_used}"
                if gain > 0:
                    gains.append((gain, comp, fcn))
            out.append(dict(function=fcn, comp=comp, DL=dl, negloglike=nll, codelen=cl, prior=float(r[6]), status=status,
                            fp=fp))
        ranked = dedup(out)   # same -logL in every galaxy (dedup.py)
        tag = f"{a.suffix}_physical"
        pt = PrettyTable(["Rank", "Function", "Comp", "DL", "dDL", "-logL", "Codelen", "Prior", "Status"])
        with open(os.path.join(d, f"global_final_all_comps{tag}.dat"), "w", newline="") as fo:
            w = csv.writer(fo, delimiter=";")
            for i, r in enumerate(ranked):
                w.writerow([i, r["function"], r["comp"], r["DL"], r["negloglike"], r["codelen"], r["prior"], r["status"], r["fp"]])
                if i < a.top_n:
                    pt.add_row([i, r["function"], r["comp"], f"{r['DL']:.2f}", f"{r['DL'] - ranked[0]['DL']:.2f}",
                                f"{r['negloglike']:.2f}", f"{r['codelen']:.2f}", f"{r['prior']:.2f}", r["status"]])
        with open(os.path.join(d, f"global_results_pretty_all_comps{tag}.txt"), "w") as fo:
            print(pt, file=fo)
        print(f"\n=== {prior}{mp}: {n_changed} functions changed, {len(dropped)} dropped (no physical fit in some galaxy)")
        gains.sort(reverse=True)
        print(f"    convergence: {sum(g > 0.1 for g, _, _ in gains)} functions whose PHYSICAL table fits the re-fit improves "
              f"by > 0.1 nat in total" + ("; largest:" if gains else ""))
        for g, c_, fn_ in gains[:8]:
            print(f"      -{g:7.2f}  c{c_}  {fn_}")
        for i, r in enumerate(ranked[:10]):
            print(f"   {i:2d}  c{r['comp']}  {r['DL']:9.2f}  dDL {r['DL'] - ranked[0]['DL']:6.2f}  {r['function']:<40} {r['status']}")
        print(f"-> {d}/global_final_all_comps{tag}.dat")


if __name__ == "__main__":
    main()
