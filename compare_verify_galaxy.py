"""Verify run vs production run for ONE galaxy: did the larger optimiser budget improve
the fits of the best functions?

For every unique function of the best-functions library (make_mightee_best_library.py)
at each comp, takes its best variant (lowest -logL + codelen + aifeyn, as combine_DL)
in the verify run and in the production run (the same variant strings, looked up in
the full library), and prints -logL, codelen and DL old -> new.

    python3 compare_verify_galaxy.py J095923.2+024137 --comps 6,7,8,9 \
        --lib mightee_best_library/core_maths \
        --full-lib $ESR_FUNCTION_LIBRARY_DIR

Negative dnll / dDL = the verify run found a better fit.
"""
import argparse
import os

import numpy as np
import pandas as pd


def read_matches(path):
    return pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2], dtype=np.float64,
                       float_precision="round_trip").to_numpy()


def lines(path):
    with open(path) as f:
        return [l.strip() for l in f]


def best_per_unique(nll, code, aif, idx, n_unique):
    """index of the variant row with the lowest DL for each unique function (-1 if none finite)"""
    DL = nll + code + aif
    best = np.full(n_unique, -1)
    for j in np.argsort(DL, kind="stable"):
        i = int(round(idx[j]))
        if np.isfinite(DL[j]) and 0 <= i < n_unique and best[i] < 0:
            best[i] = j
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("galaxy")
    ap.add_argument("--comps", required=True)
    ap.add_argument("--lib", required=True, help="best-functions library of the verify run")
    ap.add_argument("--full-lib", required=True, help="full library of the production run")
    ap.add_argument("--verify-run", default="mightee_verify_fml_rhoTrue")
    ap.add_argument("--prod-run", default="mightee_fml_rhoTrue")
    a = ap.parse_args()
    out = os.path.join(os.getcwd(), "fitting", "output")

    tot = []
    for comp in [int(c) for c in a.comps.split(",")]:
        vdir = os.path.join(out, f"output_{a.verify_run}", a.galaxy, f"comp{comp}")
        pdir = os.path.join(out, f"output_{a.prod_run}", a.galaxy, f"comp{comp}")
        vfile = os.path.join(vdir, f"codelen_matches_comp{comp}.dat")
        pfile = os.path.join(pdir, f"codelen_matches_comp{comp}.dat")
        if not os.path.exists(vfile):
            print(f"\ncomp {comp}: no verify output ({vfile}) -- not finished or failed")
            continue
        uniq = lines(os.path.join(a.lib, f"compl_{comp}", f"unique_equations_{comp}.txt"))
        v_all = lines(os.path.join(a.lib, f"compl_{comp}", f"all_equations_{comp}.txt"))
        v_aif = np.atleast_1d(np.loadtxt(os.path.join(a.lib, f"compl_{comp}", f"aifeyn_{comp}.txt")))
        V = read_matches(vfile)
        f_all = lines(os.path.join(a.full_lib, f"compl_{comp}", f"all_equations_{comp}.txt"))
        f_aif = np.atleast_1d(np.loadtxt(os.path.join(a.full_lib, f"compl_{comp}", f"aifeyn_{comp}.txt")))
        P = read_matches(pfile)
        row_of = {}
        for i, s in enumerate(f_all):
            row_of.setdefault(s, i)
        # production values for the SAME variant rows as the verify library
        prow = np.array([row_of.get(s, -1) for s in v_all])
        if (prow < 0).any():
            print(f"  warning: {int((prow < 0).sum())} variants not found in the full library")
        ok = prow >= 0
        p_nll = np.where(ok, P[np.clip(prow, 0, None), 0], np.nan)
        p_code = np.where(ok, P[np.clip(prow, 0, None), 1], np.nan)
        p_aif = np.where(ok, f_aif[np.clip(prow, 0, None)], np.nan)

        vb = best_per_unique(V[:, 0], V[:, 1], v_aif, V[:, 2], len(uniq))
        pb = best_per_unique(p_nll, p_code, p_aif, V[:, 2], len(uniq))
        print(f"\n=== comp {comp}: {len(uniq)} functions ===")
        print(f"{'nll old':>10} {'nll new':>10} {'dnll':>8} {'code old':>9} {'code new':>9} {'dDL':>8}  function")
        for i, u in enumerate(uniq):
            if vb[i] < 0 or pb[i] < 0:
                print(f"{'':>10} {'':>10} {'':>8} {'':>9} {'':>9} {'':>8}  {u}  (no finite fit: "
                      f"{'verify' if vb[i] < 0 else ''} {'production' if pb[i] < 0 else ''})")
                continue
            j, k = vb[i], pb[i]
            dl_new = V[j, 0] + V[j, 1] + v_aif[j]
            dl_old = p_nll[k] + p_code[k] + p_aif[k]
            tot.append((V[j, 0] - p_nll[k], dl_new - dl_old))
            print(f"{p_nll[k]:>10.4f} {V[j, 0]:>10.4f} {V[j, 0] - p_nll[k]:>8.4f} {p_code[k]:>9.3f} "
                  f"{V[j, 1]:>9.3f} {dl_new - dl_old:>8.3f}  {u}")
    if tot:
        d = np.array(tot)
        print(f"\n{len(d)} functions: dnll median {np.median(d[:, 0]):+.4f}, min {d[:, 0].min():+.4f}, "
              f"max {d[:, 0].max():+.4f}; improved by > 0.01: {(d[:, 0] < -0.01).sum()}, "
              f"worse by > 0.01: {(d[:, 0] > 0.01).sum()}")
        print(f"dDL median {np.median(d[:, 1]):+.4f}, min {d[:, 1].min():+.4f}, max {d[:, 1].max():+.4f}")


if __name__ == "__main__":
    main()
