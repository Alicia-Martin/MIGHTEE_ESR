import argparse
import csv
import os

import numpy as np
from prettytable import PrettyTable

from combine_all_galaxies import DEFAULT_MIN_POINTS, global_dir_name


def pow_calls(s):
    """(start, end) of the argument string of every pow(...) call in s."""
    out, i = [], 0
    while (i := s.find("pow(", i)) >= 0:
        j, depth = i + 4, 1
        while depth:
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            j += 1
        out.append((i + 4, j - 1))
        i += 4
    return out


def nested_pow(s):
    """True if a pow(...) appears inside the arguments of another pow(...),
    e.g. pow(x,(pow(Abs(a0),x)))."""
    return any("pow(" in s[a:b] for a, b in pow_calls(s))


def load_global_final(data_dir, base_run_name, rho_tag, comp, min_points=None):
    out_dir = os.path.join(data_dir, "fitting", "output", f"output_{base_run_name}_{rho_tag}",
                            global_dir_name(min_points), f"comp{comp}")
    dat_path = os.path.join(out_dir, f"global_final_{comp}.dat")
    if not os.path.exists(dat_path):
        return None

    rows = []
    with open(dat_path, newline="") as f:
        reader = csv.reader(f, delimiter=";")
        for row in reader:
            # rank, function, DL, negloglike, codelen, aifeyn
            rows.append({
                "comp": comp,
                "function": row[1],
                "DL": float(row[2]),
                "negloglike": float(row[3]),
                "codelen": float(row[4]),
                "aifeyn": float(row[5]),
            })
    return rows


def _parse_args():
    p = argparse.ArgumentParser(
        description="Rank the population-level best function from EACH complexity "
                     "(combine_all_galaxies.py's own global_final_{comp}.dat, one row "
                     "set per comp) against each other, across all complexities, by "
                     "DL -- the Occam-penalized answer to 'which complexity actually "
                     "wins overall', not just within one comp."
    )
    p.add_argument("--comps", required=True, help="Comma-separated list of complexities "
                    "to combine, e.g. 3,4,5,6,7,8,9,10 -- must already have a "
                    "global_final_{comp}.dat from combine_all_galaxies.py.")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--run-name", default="mightee")
    p.add_argument("--use-physical-scale", dest="use_physical_scale", action="store_true", default=True)
    p.add_argument("--no-physical-scale", dest="use_physical_scale", action="store_false")
    p.add_argument("--top-n", type=int, default=200, help="How many functions to keep "
                    "in the final combined ranking (still writes every finite-DL row "
                    "to the .dat file; only the printed/pretty table is truncated).")
    p.add_argument("--min-points", default=",".join(map(str, DEFAULT_MIN_POINTS)),
                    help="Comma-separated thresholds: besides GLOBAL/, also rank each "
                    "GLOBAL_minpts{N}/ written by combine_all_galaxies.py (default '4,5'). "
                    "Only the full-sample table is printed; pass '' to skip.")
    return p.parse_args()


def rank_across_comps(args, rho_tag, comps, min_points=None, verbose=True):
    all_rows = []
    missing_comps = []
    for comp in comps:
        rows = load_global_final(args.data_dir, args.run_name, rho_tag, comp, min_points)
        if rows is None:
            missing_comps.append(comp)
            continue
        all_rows.extend(rows)

    label = "full sample" if min_points is None else f">= {min_points} points"
    if missing_comps:
        print(f"Warning ({label}): no global_final_{{comp}}.dat found for comp(s) {missing_comps} "
              f"-- run combine_all_galaxies.py for those first. Continuing with the rest.")

    if not all_rows:
        print(f"No global results found for any requested comp ({label}) -- nothing to combine.")
        return

    out_dir = os.path.join(args.data_dir, "fitting", "output", f"output_{args.run_name}_{rho_tag}",
                           global_dir_name(min_points))
    os.makedirs(out_dir, exist_ok=True)

    # Two tables: every function, and the same ranking without nested powers
    # (suffix _no_nested_pow). Nested-pow rows are removed before de-duplication,
    # so a non-nested form with the same -logL is kept rather than dropped.
    write_ranking(args, all_rows, out_dir, "", label, len(comps), missing_comps, verbose)
    kept = [r for r in all_rows if not nested_pow(r["function"])]
    write_ranking(args, kept, out_dir, "_no_nested_pow", label + ", no nested pow",
                  len(comps), missing_comps, verbose=False)


def write_ranking(args, all_rows, out_dir, suffix, label, n_comps, missing_comps, verbose):
    """De-duplicate rows by -logL, rank by DL, and write
    global_final_all_comps{suffix}.dat plus the pretty table."""
    # Duplicates: functions whose summed -logL agree to 0.01 (2 decimal places)
    # are the same fit written differently, or padded with a no-op term at a
    # higher complexity; keep only the one with the lowest DL.
    best_by_negloglike = {}
    for row in all_rows:
        key = round(row["negloglike"], 2)
        if key not in best_by_negloglike or row["DL"] < best_by_negloglike[key]["DL"]:
            best_by_negloglike[key] = row

    deduped_rows = sorted(best_by_negloglike.values(), key=lambda r: r["DL"])

    ptab = PrettyTable()
    ptab.field_names = ["Rank", "Function", "Comp", "DL", "-logL", "Codelen", "AIFeyn"]

    dat_path = os.path.join(out_dir, f"global_final_all_comps{suffix}.dat")
    with open(dat_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        for rank, row in enumerate(deduped_rows):
            writer.writerow([rank, row["function"], row["comp"], row["DL"],
                              row["negloglike"], row["codelen"], row["aifeyn"]])
            if rank < args.top_n:
                ptab.add_row([rank, row["function"], row["comp"], f"{row['DL']:.2f}",
                              f"{row['negloglike']:.2f}", f"{row['codelen']:.2f}", f"{row['aifeyn']:.2e}"])

    if verbose:
        print(ptab)
    with open(os.path.join(out_dir, f"global_results_pretty_all_comps{suffix}.txt"), "w") as f:
        print(ptab, file=f)
    print(f"\nSaved ({label}): {dat_path}")
    print(f"Combined {n_comps - len(missing_comps)}/{n_comps} complexities, "
          f"{len(all_rows)} candidate rows -> {len(deduped_rows)} after de-duplication.")
    if not verbose:
        top = ", ".join(f"{r['function']} (comp {r['comp']})" for r in deduped_rows[:3])
        print(f"  Top 3 ({label}): {top}")


if __name__ == "__main__":
    args = _parse_args()
    rho_tag = "rhoTrue" if args.use_physical_scale else "rhoFalse"
    comps = [int(c) for c in args.comps.split(",")]
    min_points_list = [int(n) for n in args.min_points.split(",") if n.strip()]

    rank_across_comps(args, rho_tag, comps)
    for n in min_points_list:
        rank_across_comps(args, rho_tag, comps, min_points=n, verbose=False)
