"""Does an extra Levenberg-Marquardt stage after the production optimiser (DIRECT + NM/BFGS) improve the all-local
fits, and how often? Test on a random sample of the library, not only on the top of the ranking.

  sample   writes <out>/pairs.csv: --galaxies random galaxies x
             --per-comp random functions of every comp (uniform over the production per-comp table), and
             --zone random functions ranked --zone-ranks (default 100-1000) in the all-local table
           (no nested pow, no x in both a and b of pow(a,b), finite DL)
  (run)    physical_all_local.py --pairs <out>/pairs.csv --controls 0 --out-dir <out>   (same as the re-fits: LM from
           the production fit + random starts, 3 rounds, physical condition, ESR codelen, best physical DL kept)
  summary  gain = production (nll + codelen) - re-fit DL per (function, galaxy), only where the production fit is
           already physical (so the gain is convergence, not the constraint); per comp and per zone; time per fit

  python3 optimiser_stage_test.py sample --fn-library-dir $FULL
  addqueue ... physical_all_local.py --pairs $T/pairs.csv --controls 0 --out-dir $T --fn-library-dir $FULL
  python3 optimiser_stage_test.py summary
"""
import argparse, csv, glob, os
import numpy as np
from screen_global_local import excluded

EXCL = ("nested_pow", "xpowx")


def sample(a):
    rng = np.random.default_rng(a.seed)
    base = os.path.join(a.data_dir, "fitting", "output")
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    gals = sorted(rng.choice(galaxies, a.galaxies, replace=False))
    picked = {}
    for comp in range(1, a.max_comp + 1):
        p = os.path.join(base, f"output_{a.run_name}_rhoTrue", "GLOBAL", f"comp{comp}", f"global_final_{comp}.dat")
        rows = [r for r in csv.reader(open(p, newline=""), delimiter=";")
                if np.isfinite(float(r[2])) and not excluded(r[1].strip().replace("'", ""), EXCL)]
        for i in rng.choice(len(rows), min(a.per_comp, len(rows)), replace=False):
            picked[(comp, rows[i][1].strip().replace("'", ""))] = ("uniform", "production")
    p = os.path.join(base, f"output_{a.final_run}_rhoTrue", f"FNPRIOR_{a.prior}", f"global_final_all_comps{a.suffix}.dat")
    lo, hi = (int(t) for t in a.zone_ranks.split("-"))
    rows = [r for r in csv.reader(open(p, newline=""), delimiter=";") if lo <= int(r[0]) <= hi]
    for i in rng.choice(len(rows), min(a.zone, len(rows)), replace=False):
        r = rows[i]
        key = (int(r[2]), r[1].strip())
        if key not in picked:
            picked[key] = (f"rank{lo}-{hi}", "best" if "verified" in (r[7] if len(r) > 7 else "") else "production")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as fo:
        w = csv.writer(fo, delimiter=";")
        w.writerow(["comp", "function", "galaxy", "source", "verdict", "first_bad_x", "zone"])
        for (comp, fcn), (zone, src) in sorted(picked.items()):
            for g in gals:
                w.writerow([comp, fcn, g, src, "", "", zone])
    print(f"{len(picked)} functions x {len(gals)} galaxies ({', '.join(gals)}) -> {a.out}/pairs.csv")


def summary(a):
    zone = {(int(r["comp"]), r["function"]): r["zone"] for r in csv.DictReader(open(os.path.join(a.out, "pairs.csv")), delimiter=";")}
    res = []
    for p in glob.glob(os.path.join(a.out, "allocal_physical_*.csv")):
        for r in csv.DictReader(open(p, newline=""), delimiter=";"):
            res.append(r)
    if not res:
        raise SystemExit("no results yet")
    ok = [r for r in res if r["old_verdict"] == "OK" and np.isfinite(float(r["old_negloglike"]))]
    gain = lambda r: float(r["old_negloglike"]) + float(r["old_codelen"]) - float(r["DL_galaxy"])
    nfun = len({(r["comp"], r["function"]) for r in res})
    secs = {}
    for r in res:
        secs[(r["comp"], r["function"])] = float(r["seconds"])
    ngal = len({r["galaxy"] for r in res})
    print(f"{len(res)} re-fitted (function, galaxy) pairs, {nfun} functions, {ngal} galaxies; "
          f"{len(ok)} with a physical production fit (used below)")
    print(f"time: median {np.median(list(secs.values())) / ngal:.0f} s per (function, galaxy) on one core "
          f"(max {max(secs.values()) / ngal:.0f})")

    def line(label, rows):
        if not rows:
            return
        g = np.array([gain(r) for r in rows])
        g = np.where(np.isfinite(g), g, -np.inf)       # re-fit found no physical fit: counts as no gain
        per_fn = {}
        for r, x in zip(rows, g):
            per_fn[(r["comp"], r["function"])] = per_fn.get((r["comp"], r["function"]), 0.0) + max(x, 0.0)
        pf = np.array(list(per_fn.values()))
        print(f"  {label:14s} pairs {len(g):5d}  improved >0.1: {np.mean(g > 0.1):5.1%}  >1: {np.mean(g > 1):5.1%}  "
              f">10: {np.mean(g > 10):5.1%}  max {np.max(g):8.2f} | functions {len(pf):4d}, summed gain >1: "
              f"{np.mean(pf > 1):5.1%}  >10: {np.mean(pf > 10):5.1%}  max {pf.max():8.2f}")

    print("gain = production (nll + codelen) - re-fit DL, per galaxy (> 0: the extra stage found a better fit)")
    line("all", ok)
    for z in sorted({zone.get((int(r["comp"]), r["function"]), "?") for r in ok}):
        line(z, [r for r in ok if zone.get((int(r["comp"]), r["function"])) == z])
    for c in sorted({int(r["comp"]) for r in ok}):
        line(f"comp {c}", [r for r in ok if int(r["comp"]) == c])
    top = sorted(ok, key=gain, reverse=True)[:15]
    print("largest gains:")
    for r in top:
        print(f"  {gain(r):8.2f}  c{r['comp']}  {r['galaxy']:22s} {r['function']}")
    worse = [r for r in ok if gain(r) < -0.1]
    print(f"re-fit worse than production by > 0.1 or no physical re-fit (the production fit would be kept): {len(worse)} pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "summary"])
    ap.add_argument("--out", default="fitting/output/output_mightee_fml_rhoTrue/OPTIMISER_TEST")
    ap.add_argument("--galaxies", type=int, default=5)
    ap.add_argument("--per-comp", type=int, default=30)
    ap.add_argument("--max-comp", type=int, default=9)
    ap.add_argument("--zone", type=int, default=60)
    ap.add_argument("--zone-ranks", default="100-1000")
    ap.add_argument("--prior", default="katz_physics_2")
    ap.add_argument("--suffix", default="_no_nested_pow_no_xpowx")
    ap.add_argument("--run-name", default="mightee_fml")
    ap.add_argument("--final-run", default="mightee_final_fml")
    ap.add_argument("--galaxy-file", default="galaxy_names.txt")
    ap.add_argument("--data-dir", default=os.getcwd())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fn-library-dir", default=None, help="unused (accepted for symmetry with the other scripts)")
    a = ap.parse_args()
    (sample if a.cmd == "sample" else summary)(a)


if __name__ == "__main__":
    main()
