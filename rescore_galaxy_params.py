"""Rescore the match rows hit by the Inc/D/f cache bug in esr/fitting/match.py (no refits).

For results scored before the fix. Run from the repository directory, once the galaxy's combine_DL has finished.

One galaxy (same options as run_esr_mightee.py):
    python rescore_galaxy_params.py --comp 8 --galaxy G --no-physical-scale --fit-ml --fn-library-dir LIB [--dry-run]
Task list for mightee_pool.py's workers, one task per galaxy, complexity and mode:
    python rescore_galaxy_params.py --make-pool DIR --comps 1-8 --fit-ml --fn-library-dir LIB

Only rows whose function has an unusable saved Inc, D or f Fisher diagonal are recomputed. The previous
codelen_matches, combine_DL and results_pretty files are kept with the suffix .before_fix, then combine_DL is rerun.
"""
import argparse, inspect, json, os, shutil, sys
os.environ.setdefault("ESR_NO_MPI", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def affected_rows(d, comp, phys, fit_ml, lib):
    npar = int(max(4, np.floor((comp - 1) / 2))) + (2 if phys else 0)
    fisher = np.atleast_2d(np.loadtxt(f"{d}/derivs_comp{comp}.dat"))[:, npar * (npar + 1) // 2:]
    diag = fisher[:, [0, 1] + ([3 + 2 * npar] if fit_ml else [])]
    bad = ~(np.isfinite(diag) & (diag > 0)).all(1)
    nll = np.atleast_2d(np.loadtxt(f"{d}/negloglike_comp{comp}.dat"))[:, 0]
    return np.where((bad & np.isfinite(nll))[np.atleast_1d(np.loadtxt(f"{lib}/compl_{comp}/matches_{comp}.txt")).astype(int)])[0]


def rescore(a):
    import esr.fitting.match as match
    import esr.fitting.combine_DL as combine_DL
    from run_esr_mightee import _likelihood
    if "np.isfinite(_fd) & (_fd > 0)" not in inspect.getsource(match.main):
        raise SystemExit(f"{match.__file__} does not have the Inc/D/f cache fix: update it first")
    c = a.comp
    name = f"{a.run_name}{'_fml' if a.fit_ml else ''}_rho{a.use_physical_scale}/{a.galaxy}/comp{c}"
    d = f"{os.getcwd()}/fitting/output/output_{name}"
    marker = f"{d}/.done_rescore_comp{c}"
    if not os.path.exists(f"{d}/results_pretty_{c}.txt"):
        raise SystemExit(f"{d}: not finished (no results_pretty_{c}.txt)")
    rows = affected_rows(d, c, a.use_physical_scale, a.fit_ml, a.fn_library_dir)
    print(f"{name}: {len(rows)} rows to rescore", flush=True)
    if a.dry_run or os.path.exists(marker):
        return
    if len(rows):
        lk = _likelihood(a.galaxy, a.data_file, name, "core_maths", a.use_physical_scale, a.fn_library_dir, a.fit_ml)
        match.main(c, lk, tmax=5, only_rows=rows, out_suffix="_fix")
        for f in (f"codelen_matches_comp{c}.dat", f"combine_DL_comp{c}.dat", f"results_pretty_{c}.txt"):
            if os.path.exists(f"{d}/{f}") and not os.path.exists(f"{d}/{f}.before_fix"):
                shutil.copy2(f"{d}/{f}", f"{d}/{f}.before_fix")
        os.replace(f"{d}/codelen_matches_comp{c}_fix.dat", f"{d}/codelen_matches_comp{c}.dat")
        combine_DL.main(c, lk)
    open(marker, "w").write(f"{len(rows)} rows\n")


def make_pool(a):
    lo, _, hi = a.comps.partition("-")
    gals = [g.strip() for g in open(a.galaxy_file) if g.strip()]
    os.makedirs(a.make_pool, exist_ok=True)
    with open(f"{a.make_pool}/tasks.jsonl", "w") as f:
        for c in range(int(hi or lo), int(lo) - 1, -1):   # longest first
            for g in gals:
                for phys in ("--use-physical-scale", "--no-physical-scale"):
                    cmd = [sys.executable, f"{HERE}/rescore_galaxy_params.py", "--comp", str(c), "--galaxy", g, phys, "--data-file",
                           a.data_file, "--run-name", a.run_name, "--fn-library-dir", a.fn_library_dir] + ["--fit-ml"] * a.fit_ml
                    f.write(json.dumps(dict(id=f"c{c}{phys[1:5]}/{g}", stage="match", after=[], cmd=cmd)) + "\n")
    print(f"{a.make_pool}/tasks.jsonl written")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comp", type=int)
    p.add_argument("--galaxy")
    p.add_argument("--data-file", default="ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt")
    p.add_argument("--run-name", default="mightee")
    p.add_argument("--fn-library-dir", required=True)
    p.add_argument("--fit-ml", action="store_true")
    p.add_argument("--use-physical-scale", dest="use_physical_scale", action="store_true", default=True)
    p.add_argument("--no-physical-scale", dest="use_physical_scale", action="store_false")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--make-pool", metavar="DIR")
    p.add_argument("--comps", default="1-8")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    a = p.parse_args()
    a.data_file = os.path.abspath(a.data_file)
    make_pool(a) if a.make_pool else rescore(a)
