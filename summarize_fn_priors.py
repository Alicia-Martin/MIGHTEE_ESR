"""Side-by-side summary of the function-prior rankings written by compare_fn_priors.py,
for every galaxy subset (all, >= 4, >= 5 points) and with / without nested powers.

Reads only the across-comp tables (no galaxy files), so it runs in seconds anywhere:
    FNPRIOR_<prior>{_minptsN}/global_final_all_comps{_no_nested_pow}.dat

    python3 summarize_fn_priors.py <dir containing the FNPRIOR_* folders> [--top 5]

Writes FNPRIOR_summary.txt in that directory and prints it. Functions are matched
between priors by (comp, printed function); if a prior picks a different variant
of the same function its old rank shows '-'.
"""
import argparse
import csv
import os

PRIORS = ["aifeyn", "kn_tuned_physics_2", "kn_tuned_physics_3", "katz_physics_2", "katz_physics_3"]


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f, delimiter=";"):
            rows.append({"function": r[1], "comp": int(r[2]), "DL": float(r[3]),
                         "negloglike": float(r[4]), "prior": float(r[6])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--window", type=float, default=2.0, help="count functions within this DL of the best")
    args = p.parse_args()

    out = []
    for nested, nest_label in (("", "all functions"), ("_no_nested_pow", "no nested pow")):
        for mp, mp_label in (("", "all galaxies"), ("_minpts4", ">= 4 points"), ("_minpts5", ">= 5 points")):
            ranked = {}
            for pr in PRIORS:
                path = os.path.join(args.base, f"FNPRIOR_{pr}{mp}", f"global_final_all_comps{nested}.dat")
                if os.path.exists(path):
                    ranked[pr] = load(path)
            if "aifeyn" not in ranked:
                continue
            ref = {(r["comp"], r["function"]): i for i, r in enumerate(ranked["aifeyn"])}
            out += ["=" * 100, f"{mp_label}, {nest_label}", "=" * 100,
                    f"{'prior':<20} {'best (comp)':<42} {'gap 2nd':>7} {'n<' + str(args.window):>5} "
                    f"{'top-30':>6}"]
            for pr, lst in ranked.items():
                top_ref = {(r["comp"], r["function"]) for r in ranked["aifeyn"][:30]}
                overlap = len(top_ref & {(r["comp"], r["function"]) for r in lst[:30]})
                within = sum(r["DL"] - lst[0]["DL"] < args.window for r in lst)
                out.append(f"{pr:<20} {lst[0]['function'] + ' (' + str(lst[0]['comp']) + ')':<42} "
                           f"{lst[1]['DL'] - lst[0]['DL']:>7.2f} {within:>5} {overlap:>3}/30")
            out.append("")
            for pr, lst in ranked.items():
                out.append(f"-- {pr}: top {args.top}  (old = rank under aifeyn)")
                out.append(f"   {'new':>3} {'old':>4} {'comp':>4} {'dDL':>7} {'-logL':>9} {'prior':>7}  function")
                for i, r in enumerate(lst[:args.top]):
                    old = ref.get((r["comp"], r["function"]), "-")
                    out.append(f"   {i:>3} {old:>4} {r['comp']:>4} {r['DL'] - lst[0]['DL']:>7.2f} "
                               f"{r['negloglike']:>9.2f} {r['prior']:>7.2f}  {r['function']}")
            out.append("")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.base, "FNPRIOR_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
