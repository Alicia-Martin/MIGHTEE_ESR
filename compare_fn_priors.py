"""Does the function prior change the population ranking?

For each comp, sums -logL and parameter codelen over the galaxies exactly as
combine_all_galaxies.py does (each galaxy file read once), then adds a function
prior, picks the best variant of each unique function, and ranks:

    aifeyn   the prior the pipeline uses now (k log n_ops + sum log|c|),
             from the real library's aifeyn_{comp}.txt
    <label>_<n>  each fnprior prior given with --priors (label and context
             length n), from <prior-lib>/compl_{comp}/<label>_codelen_<n>_{comp}.txt
             (made by compute_fn_priors.py)

Nothing in GLOBAL*/ is touched. Output, per prior, in
    fitting/output/output_{run}_{rho}/FNPRIOR_{prior}{_minptsN}/
      comp{N}/global_final_{N}.dat, global_results_pretty_{N}.txt
      global_final_all_comps[_no_nested_pow].dat, global_results_pretty_all_comps[...].txt
and a side-by-side summary in FNPRIOR_comparison{_minptsN}.txt.

The aifeyn tables should reproduce the existing GLOBAL ones (sanity check).

    python3 compare_fn_priors.py --comps 1,2,3,4,5,6,7,8,9 --run-name mightee_fml \
        --priors kn_tuned_physics_2,kn_tuned_physics_3,katz_physics_2,katz_physics_3
"""
import argparse
import os
from types import SimpleNamespace
from dedup import dedup

import numpy as np

from combine_all_galaxies import (DATA_FILE, DEFAULT_MIN_POINTS, combine_comp_subsets,
                                  find_best_variant_per_function, galaxy_subsets, resolve_fn_dir)
from combine_across_comp_global import nested_pow, write_ranking


def prior_file(prior_lib, spec, comp):
    """spec = '<label>_<n>', e.g. 'kn_tuned_physics_3' -> compl_{comp}/kn_tuned_physics_codelen_3_{comp}.txt"""
    label, n = spec.rsplit("_", 1)
    path = os.path.join(prior_lib, f"compl_{comp}", f"{label}_codelen_{n}_{comp}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} (run compute_fn_priors.py for comp {comp} first)")
    return path


def dedup_rank(rows):
    """Same de-duplication as the across-comp table (dedup.py)."""
    return dedup(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comps", required=True)
    p.add_argument("--priors", default="kn_tuned_physics_2,kn_tuned_physics_3,katz_physics_2,katz_physics_3",
                   help="fnprior priors to compare with aifeyn, as <label>_<n> (written by compute_fn_priors.py).")
    p.add_argument("--prior-lib", default="fnprior_library/core_maths")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--allow-missing", action="store_true", help="rank even if some galaxy files are missing "
                   "or incomplete (they are left out of that comp's sums)")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--use-physical-scale", dest="use_physical_scale", action="store_true", default=True)
    p.add_argument("--no-physical-scale", dest="use_physical_scale", action="store_false")
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--min-points", default=",".join(map(str, DEFAULT_MIN_POINTS)))
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--top-n", type=int, default=30, help="Rows in the comparison summary.")
    args = p.parse_args()

    fn_dir = resolve_fn_dir(args.fn_library_dir)
    rho_tag = "rhoTrue" if args.use_physical_scale else "rhoFalse"
    base = os.path.join(args.data_dir, "fitting", "output", f"output_{args.run_name}_{rho_tag}")
    comps = [int(c) for c in args.comps.split(",")]
    priors = ["aifeyn"] + [s for s in args.priors.split(",") if s]

    with open(args.galaxy_file) as f:
        galaxies = [l.strip() for l in f if l.strip()]
    min_points_list = [int(n) for n in args.min_points.split(",") if n.strip()]
    subsets = galaxy_subsets(galaxies, args.data_file, min_points_list)

    # rows[(min_points, prior)] = list of best-variant rows over all comps
    rows = {(mp, pr): [] for mp, _ in subsets for pr in priors}
    for comp in comps:
        print(f"\n=== comp {comp} ===", flush=True)
        results = combine_comp_subsets(comp, [g for _, g in subsets], args.data_dir, args.run_name,
                                       args.use_physical_scale, fn_dir, allow_missing=args.allow_missing)
        n_var = len(results[0]["all_fcn"])
        prior_vals = {"aifeyn": results[0]["aifeyn"]}
        for pr in priors[1:]:
            v = np.atleast_1d(np.loadtxt(prior_file(args.prior_lib, pr, comp)))
            if len(v) != n_var:
                raise ValueError(f"{pr} comp {comp}: {len(v)} values for {n_var} rows of all_equations")
            bad = ~np.isfinite(v)
            if bad.any():
                print(f"  {pr}: {bad.sum()} of {n_var} variants have no finite prior (NaN = could not be "
                      f"parsed, inf = zero prior); they are left out.")
            prior_vals[pr] = np.where(np.isfinite(v), v, np.nan)
        for (mp, _), res in zip(subsets, results):
            if mp is None:
                print(f"  {res['n_included']}/{res['n_total']} galaxies included"
                      + (f"; missing {res['missing_galaxies']}" if res["missing_galaxies"] else ""))
            for pr in priors:
                res["aifeyn"] = prior_vals[pr]
                fcn, DL, nll, code, prior = find_best_variant_per_function(res)
                ok = np.isfinite(DL)
                comp_rows = [{"comp": comp, "function": fcn[i], "key": (comp, res["unique_fcn"][i]), "DL": DL[i], "negloglike": nll[i],
                              "codelen": code[i], "aifeyn": prior[i], "fp": res["fp_min"][i]} for i in np.where(ok)[0]]
                rows[(mp, pr)].extend(comp_rows)
                tag = "" if mp is None else f"_minpts{mp}"
                d = os.path.join(base, f"FNPRIOR_{pr}{tag}", f"comp{comp}")
                os.makedirs(d, exist_ok=True)
                write_ranking(SimpleNamespace(top_n=200), comp_rows, d, "", f"{pr}{tag} comp {comp}",
                              1, [], verbose=False)

    # Across-comp rankings and the side-by-side comparison
    for mp, _ in subsets:
        tag = "" if mp is None else f"_minpts{mp}"
        ranked = {}
        for pr in priors:
            d = os.path.join(base, f"FNPRIOR_{pr}{tag}")
            all_rows = rows[(mp, pr)]
            write_ranking(SimpleNamespace(top_n=200), all_rows, d, "", f"{pr}{tag}", len(comps), [], verbose=False)
            kept = [r for r in all_rows if not nested_pow(r["function"])]
            write_ranking(SimpleNamespace(top_n=200), kept, d, "_no_nested_pow", f"{pr}{tag}, no nested pow",
                          len(comps), [], verbose=False)
            ranked[pr] = dedup_rank(all_rows)

        # match by (comp, unique function), not by the printed variant, which can differ between priors
        ref = {r["key"]: i for i, r in enumerate(ranked["aifeyn"])}
        header = [f"Function-prior comparison, {args.run_name} {rho_tag}, "
                 f"{'all galaxies' if mp is None else f'>= {mp} points'}, comps {args.comps}",
                 "Rank of each function under each prior (aifeyn = current pipeline). "
                 "Duplicates (same -logL to 0.01) removed within each prior.", ""]
        summary = [f"{'prior':<22} {'Spearman':>8} {'top-' + str(args.top_n):>7} {'dDL 2nd':>7}  best (comp)"]
        body = []
        for pr in priors[1:]:
            lst = ranked[pr]
            pos = {r["key"]: i for i, r in enumerate(lst)}
            common = [f for f in ref if f in pos]
            a = np.array([ref[f] for f in common]); b = np.array([pos[f] for f in common])
            top = [r["key"] for r in ranked["aifeyn"][:args.top_n]]
            ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
            rho = np.corrcoef(ra, rb)[0, 1] if len(common) > 2 else np.nan
            overlap = len(set(top) & {r["key"] for r in lst[:args.top_n]})
            summary.append(f"{pr:<22} {rho:>8.3f} {overlap:>4}/{args.top_n:<2} "
                           f"{(lst[1]['DL'] - lst[0]['DL']) if len(lst) > 1 else np.nan:>7.2f}  "
                           f"{lst[0]['function']} ({lst[0]['comp']})")
            lines = body
            lines += [f"=== {pr} vs aifeyn ===",
                      f"best:  aifeyn -> {ranked['aifeyn'][0]['function']} (comp {ranked['aifeyn'][0]['comp']})   "
                      f"{pr} -> {lst[0]['function']} (comp {lst[0]['comp']})",
                      f"Spearman rank correlation over {len(common)} common functions: {rho:.3f};  "
                      f"top-{args.top_n} overlap: {overlap}/{args.top_n}", "",
                      f"{'new':>4} {'old':>5}  {'comp':>4} {'dDL':>8} {'-logL':>9} {'prior':>8} {'aifeyn':>8}  function"]
            aif_of = {r["key"]: r["aifeyn"] for r in ranked["aifeyn"]}
            for i, r in enumerate(lst[:args.top_n]):
                old = ref.get(r["key"])
                lines.append(f"{i:>4} {('-' if old is None else old):>5}  {r['comp']:>4} {r['DL'] - lst[0]['DL']:>8.2f} "
                             f"{r['negloglike']:>9.2f} {r['aifeyn']:>8.2f} {aif_of.get(r['key'], np.nan):>8.2f}  {r['function']}")
            lines.append("")
        a0 = ranked["aifeyn"]
        summary.insert(1, f"{'aifeyn (current)':<22} {1:>8.3f} {args.top_n:>4}/{args.top_n:<2} "
                          f"{(a0[1]['DL'] - a0[0]['DL']) if len(a0) > 1 else np.nan:>7.2f}  "
                          f"{a0[0]['function']} ({a0[0]['comp']})")
        lines = [*header, "Summary (Spearman and top-N overlap are against aifeyn; "
                 "dDL 2nd = DL gap between the best and second-best function):", *summary, "", *body]
        out = os.path.join(base, f"FNPRIOR_comparison{tag}.txt")
        with open(out, "w") as f:
            f.write("\n".join(lines) + "\n")
        if mp is None:
            print("\n".join(lines))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
