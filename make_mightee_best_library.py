"""Function library restricted to the best functions, to re-run them with a larger optimiser budget.

Selection: the union of the top --top rows of every ranking table of compare_fn_priors.py
(<results>/FNPRIOR_*/global_final_all_comps{,_no_nested_pow}.dat), each at its complexity.

For every complexity N the library files (unique_equations, all_equations, aifeyn, trees, inv_subs,
matches, logconst and the fnprior codelen files) are restricted to the rows of the selected
functions and re-indexed. A complexity with fewer than --min-per-comp functions is filled with the
next-best ones (np.loadtxt needs at least two rows). --extra FILE adds 'comp;function' lines.

    python3 make_mightee_best_library.py --results fitting/output/output_mightee_fml_rhoTrue \
        --lib $ESR_FUNCTION_LIBRARY_DIR --prior-lib fnprior_library/core_maths \
        --out mightee_best_library/core_maths --top 30

Writes the library and selection.csv.
"""
import argparse
import csv
import glob
import os

ROW_FILES = ["all_equations", "aifeyn", "trees", "inv_subs", "logconst"]


def read_selection(results, top):
    """{(comp, function): [best rank, set of tables]} over every FNPRIOR table."""
    sel = {}
    paths = sorted(glob.glob(os.path.join(results, "FNPRIOR_*", "global_final_all_comps*.dat")))
    if not paths:
        raise FileNotFoundError(f"no FNPRIOR_*/global_final_all_comps*.dat under {results}")
    for path in paths:
        table = os.path.relpath(path, results)
        with open(path, newline="") as f:
            for rank, r in enumerate(csv.reader(f, delimiter=";")):
                if rank >= top:
                    break
                key = (int(r[2]), r[1].strip())
                best, tables = sel.setdefault(key, [rank, set()])
                sel[key][0] = min(best, rank)
                tables.add(table)
    return sel, paths


def aifeyn_order(results):
    """All rows of the full-sample aifeyn table, best first (for --min-per-comp fill-up)."""
    path = os.path.join(results, "FNPRIOR_aifeyn", "global_final_all_comps.dat")
    with open(path, newline="") as f:
        return [(int(r[2]), r[1].strip()) for r in csv.reader(f, delimiter=";")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="output_<run>_<rho>/ folder with the FNPRIOR_* tables")
    ap.add_argument("--lib", required=True, help="full ESR library (contains compl_1 ... compl_N)")
    ap.add_argument("--prior-lib", default=None, help="fnprior library from compute_fn_priors.py (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-per-comp", type=int, default=2)
    ap.add_argument("--extra", default=None, help="file of extra 'comp;function' lines to include "
                    "(e.g. screen/candidates_all.txt from screen_reoptimisation.py)")
    a = ap.parse_args()
    if os.path.abspath(a.out) == os.path.abspath(a.lib):
        raise SystemExit("--out must not be the full library")

    sel, paths = read_selection(a.results, a.top)
    print(f"{len(paths)} tables, top {a.top} each -> {len(sel)} (comp, function) entries")
    if a.extra:
        n0 = len(sel)
        for line in open(a.extra):
            if line.strip():
                comp, fn = line.rstrip("\n").split(";", 1)
                sel.setdefault((int(comp), fn.strip()), [10 ** 9, {"extra: " + os.path.basename(a.extra)}])
        print(f"--extra: {len(sel) - n0} new (comp, function) entries from {a.extra}")
    order = aifeyn_order(a.results)

    by_comp = {}
    for (comp, fn), v in sel.items():
        by_comp.setdefault(comp, []).append((fn, v))
    os.makedirs(a.out, exist_ok=True)
    sel_out, missing = [], []
    for comp in sorted(by_comp):
        src = os.path.join(a.lib, f"compl_{comp}")
        dst = os.path.join(a.out, f"compl_{comp}")
        os.makedirs(dst, exist_ok=True)
        uniq = [l.rstrip("\n") for l in open(os.path.join(src, f"unique_equations_{comp}.txt"))]
        exact = {}
        for i, u in enumerate(uniq):
            exact.setdefault(u.strip(), i)
        matches = [l for l in open(os.path.join(src, f"matches_{comp}.txt"))]
        all_eq = None

        def resolve(entries):
            """table entries [(fn, [rank, tables])] -> ({unique index: [fn, [rank, tables], how]}, missing)"""
            nonlocal all_eq
            chosen, want, miss = [], {}, []
            for fn, v in entries:
                if fn in exact:
                    chosen.append((exact[fn], fn, v, "exact"))
                else:
                    want[fn] = v
            if want:
                # the tables record the generated VARIANT that was fitted, which can be spelled
                # differently from its unique_equations entry: find it in all_equations -> matches
                if all_eq is None:
                    all_eq = {}
                    with open(os.path.join(src, f"all_equations_{comp}.txt")) as fa:
                        for i, line in enumerate(fa):
                            all_eq.setdefault(line.strip(), i)
                for fn, v in want.items():
                    if fn in all_eq:
                        chosen.append((int(float(matches[all_eq[fn]])), fn, v, "all_equations->matches"))
                    else:
                        miss.append((comp, fn))
            # one entry per unique function (several table rows can be variants of the same one)
            out = {}
            for u_i, fn, v, how in chosen:
                if u_i not in out:
                    out[u_i] = [fn, [v[0], set(v[1])], how]
                else:
                    out[u_i][1][0] = min(out[u_i][1][0], v[0])
                    out[u_i][1][1] |= v[1]
            return out, miss

        merged, miss = resolve(by_comp[comp])
        missing += miss
        # at least --min-per-comp UNIQUE functions per comp (np.loadtxt fails on one row)
        listed = {fn for fn, _ in by_comp[comp]}
        for c, fn in order:
            if len(merged) >= a.min_per_comp:
                break
            if c != comp or fn in listed:
                continue
            extra, _ = resolve([(fn, [len(order), {"min-per-comp fill-up"}])])
            for u_i, v in extra.items():
                if u_i not in merged:
                    merged[u_i] = v
                    print(f"comp {comp}: adding {fn} (fewer than {a.min_per_comp} unique functions)")
        uids = sorted(merged)
        new_index = {u_i: j for j, u_i in enumerate(uids)}
        keep = [i for i, m in enumerate(matches) if int(float(m)) in new_index]
        keep_set = set(keep)
        row_files = [os.path.join(src, f"{name}_{comp}.txt") for name in ROW_FILES]
        if a.prior_lib:
            row_files += sorted(glob.glob(os.path.join(a.prior_lib, f"compl_{comp}", f"*_codelen_*_{comp}.txt")))
        for fp in row_files:
            if not os.path.exists(fp):
                continue
            n_lines = 0
            with open(fp) as fin, open(os.path.join(dst, os.path.basename(fp)), "w") as fout:
                for i, line in enumerate(fin):
                    n_lines += 1
                    if i in keep_set:
                        fout.write(line)
            if n_lines != len(matches):
                raise ValueError(f"{fp} has {n_lines} rows, matches_{comp}.txt has {len(matches)}")
        with open(os.path.join(dst, f"matches_{comp}.txt"), "w") as f:
            for i in keep:
                f.write(f"{float(new_index[int(float(matches[i]))]):.18e}\n")
        with open(os.path.join(dst, f"unique_equations_{comp}.txt"), "w") as f:
            for u_i in uids:
                f.write(uniq[u_i] + "\n")
        for u_i in uids:
            fn, (best, tables), how = merged[u_i]
            sel_out.append([fn, comp, best, len(tables), uniq[u_i], how, " ".join(sorted(tables))])
        print(f"comp {comp}: {len(by_comp[comp])} table entries -> {len(uids)} unique functions, "
              f"{len(keep)} generated variants kept", flush=True)
    for comp in range(1, max(by_comp) + 1):
        d = os.path.join(a.out, f"compl_{comp}")
        if not os.path.exists(os.path.join(d, f"unique_equations_{comp}.txt")):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, f"unique_equations_{comp}.txt"), "w").close()
    with open(os.path.join(a.out, "selection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["function", "comp", "best_rank", "n_tables", "library_string", "matched_by", "tables"])
        w.writerows(sorted(sel_out, key=lambda r: (r[2], r[1])))
    print(f"{len(sel_out)} unique functions -> {a.out}")
    for comp, fn in missing:
        print(f"  NOT FOUND in compl_{comp}: {fn}")


if __name__ == "__main__":
    main()
