"""Halo masses (r200, M200) of the MIGHTEE galaxies from the ESR functions, weighted by description length.

  run     per galaxy and selected function: fit (test_all.optimise_fun_direct_nm), sample the posterior
          with NUTS (shape params, rho0, rs, Inc, D, f; same likelihood and priors as the ESR fits), and
          compute M(<r), r200 and M200 for every sample
  table   mix the functions with weights P_rel = exp(-(DL - DL_best)) from the ranking table and give
          M200, r200 (median, 16th, 84th percentiles) per galaxy
  submit  one cluster job (addqueue) per galaxy running `run`

Functions are taken in ranking order until their cumulative P_rel reaches --prel-cut (0.9999), at most
--max-functions (20). M200 is the dark-matter mass only; Delta = 200 rho_crit(z) (--delta, --ref);
flat LCDM with H0 = 70, Om0 = 0.3. Each result also gives M(<R_last) and frac_extrap = 1 - M(<R_last)/M200.
Units: kpc, Msun/kpc^3, Msun.

    python3 mightee_masses.py run    --ranking <table.dat> --galaxy J095923.2+024137
    python3 mightee_masses.py run    --ranking <table.dat> --all --workers 4
    python3 mightee_masses.py submit --ranking <table.dat> --queue redwood --mem 6
    python3 mightee_masses.py table  --ranking <table.dat>

Outputs in --out (default masses_output/): <galaxy>/f<k>.{npz,json}, selection.csv,
masses_per_function.csv, masses_mixture.csv. Finished galaxy/function pairs are skipped (--rerun to redo).
"""
import os

# One thread per process, set before numpy/jax are imported (several processes run at once).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"
MAX_FUN_PARAMS = 4            # ESR pads the shape parameters to 4 slots, then rho0, rs

# HMC settings (as plot_posterior_hmc.py, the posterior check of the paper)
NUM_WARMUP, NUM_SAMPLES = 1500, 2000
TARGET_ACCEPT, MAX_TREE_DEPTH = 0.98, 12
# Flat prior box on log10|param| (Msun/kpc^3 and kpc): rs from 0.01 kpc (<< smallest radius)
# to 1e4 kpc (>> largest), rho0 wide enough for the measured combinations at those limits.
PRIOR_BOX = {"rho0": (2.0, 13.0), "rs": (-2.0, 4.0), "shape": (-5.0, 5.0)}
SIGMA_BOX = 8.0               # Inc, D, f sampled within +/- 8 sigma of their catalogue prior

# Mass profile grid (kpc)
R_MIN, R_MAX, N_GRID = 1e-6, 1e4, 3000
INNER_R, INNER_TOL = 1e-3, 0.01   # flag if more than 1% of M200 sits inside 1 pc (cusp too steep)

COSMO_H0, COSMO_OM0 = 70.0, 0.3


# ----------------------------------------------------------------------------------------
# ranking table -> functions and weights
# ----------------------------------------------------------------------------------------
def select_functions(ranking, prel_cut, max_functions):
    rows = []
    with open(ranking, newline="") as f:
        for r in csv.reader(f, delimiter=";"):
            dl = float(r[3])
            if np.isfinite(dl):
                rows.append({"function": r[1].strip(), "comp": int(r[2]), "DL": dl})
    if not rows:
        raise SystemExit(f"no finite rows in {ranking}")
    rows.sort(key=lambda r: r["DL"])
    w = np.exp(-(np.array([r["DL"] for r in rows]) - rows[0]["DL"]))
    w /= w.sum()
    sel, cum = [], 0.0
    for r, wi in zip(rows, w):
        if cum >= prel_cut or len(sel) >= max_functions:
            break
        sel.append(dict(r, prel=float(wi)))
        cum += wi
    for k, s in enumerate(sel):
        s["k"] = k
        s["weight"] = s["prel"] / cum
    return sel, float(cum)


# ----------------------------------------------------------------------------------------
# cosmology
# ----------------------------------------------------------------------------------------
def rho_ref(z, ref):
    """Critical (or mean matter) density at z, in Msun/kpc^3."""
    from astropy.cosmology import FlatLambdaCDM
    import astropy.units as u
    cosmo = FlatLambdaCDM(H0=COSMO_H0, Om0=COSMO_OM0)
    rc = cosmo.critical_density(z).to(u.Msun / u.kpc ** 3).value
    return rc * (cosmo.Om(z) if ref == "mean" else 1.0)


# ----------------------------------------------------------------------------------------
# HMC model (same priors as plot_posterior_hmc.py with Inc, D and f sampled)
# ----------------------------------------------------------------------------------------
def run_hmc(fop, active_names, signs, start_log, prior, gal_start, seed, num_warmup, num_samples):
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    boxes = [PRIOR_BOX.get(n, PRIOR_BOX["shape"]) for n in active_names]

    def zbox(mean, sd, lo, hi):
        return max((lo - mean) / sd, -SIGMA_BOX), min((hi - mean) / sd, SIGMA_BOX)

    inc_box = zbox(prior["inc_mean"], prior["inc_sd"], 0.0, 90.0)
    d_box = zbox(prior["d_mean"], prior["d_sd"], 0.0, np.inf)
    f_box = zbox(1.0, prior["f_sd"], 0.0, np.inf)
    sites = [f"log10_abs_p{i}" for i in range(len(active_names))]

    def model():
        logs = [numpyro.sample(s, dist.Uniform(*b)) for s, b in zip(sites, boxes)]
        theta = jnp.stack([signs[i] * 10.0 ** logs[i] for i in range(len(logs))])
        inc = numpyro.deterministic("Inc", prior["inc_mean"] + prior["inc_sd"] * numpyro.sample("inc_z", dist.Uniform(*inc_box)))
        d = numpyro.deterministic("D", prior["d_mean"] + prior["d_sd"] * numpyro.sample("d_z", dist.Uniform(*d_box)))
        f = numpyro.deterministic("f_ml", 1.0 + prior["f_sd"] * numpyro.sample("f_z", dist.Uniform(*f_box)))
        nll = fop(jnp.concatenate([theta, jnp.stack([inc, d, f])]))
        numpyro.deterministic("nll", nll)
        numpyro.factor("loglike", -nll)

    eps = 1e-3   # start strictly inside the boxes
    init = {s: float(np.clip(c, lo + eps, hi - eps)) for s, c, (lo, hi) in zip(sites, start_log, boxes)}
    inc0, d0, f0 = gal_start
    init["inc_z"] = float(np.clip((inc0 - prior["inc_mean"]) / prior["inc_sd"], inc_box[0] + eps, inc_box[1] - eps))
    init["d_z"] = float(np.clip((d0 - prior["d_mean"]) / prior["d_sd"], d_box[0] + eps, d_box[1] - eps))
    init["f_z"] = float(np.clip((f0 - 1.0) / prior["f_sd"], f_box[0] + eps, f_box[1] - eps))

    kernel = NUTS(model, init_strategy=numpyro.infer.init_to_value(values={k: jnp.asarray(v) for k, v in init.items()}),
                  target_accept_prob=TARGET_ACCEPT, dense_mass=True, max_tree_depth=MAX_TREE_DEPTH)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed))
    s = mcmc.get_samples()
    stats = numpyro.diagnostics.summary({k: np.asarray(s[k])[None] for k in sites + ["inc_z", "d_z", "f_z"]},
                                        group_by_chain=True)
    theta = np.stack([signs[i] * 10.0 ** np.asarray(s[sites[i]]) for i in range(len(sites))], axis=1)
    gal = np.stack([np.asarray(s["Inc"]), np.asarray(s["D"]), np.asarray(s["f_ml"])], axis=1)
    diag = {"n_divergent": int(np.sum(mcmc.get_extra_fields()["diverging"])),
            "max_r_hat": float(max(v["r_hat"] for v in stats.values())),
            "min_n_eff": float(min(v["n_eff"] for v in stats.values())),
            "nll_min_samples": float(np.min(np.asarray(s["nll"])))}
    return theta, gal, diag


# ----------------------------------------------------------------------------------------
# mass profile, r200, M200 for every sample
# ----------------------------------------------------------------------------------------
def masses_from_samples(eq_numpy, nshape, theta, r_last, target, chunk=250):
    """theta: (N, nshape + 2) = shape params, rho0, rs. r_last: (N,) last data radius (kpc).
    Returns r200, M200, M(<r_last), M(<INNER_R) arrays (NaN where r200 is not defined)."""
    import jax.numpy as jnp
    r = np.geomspace(R_MIN, R_MAX, N_GRID)
    lnr = np.log(r)
    out = {k: np.full(len(theta), np.nan) for k in ("r200", "M200", "M_Rlast", "M_inner")}
    for a in range(0, len(theta), chunk):
        t = theta[a:a + chunk]
        rho0, rs = t[:, nshape], t[:, nshape + 1]
        u = r[None, :] / rs[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fu = eq_numpy(jnp.asarray(u), *[jnp.asarray(t[:, i][:, None]) for i in range(nshape)])
            fu = np.broadcast_to(np.asarray(fu, dtype=float), u.shape)
            dm_dlnr = 4.0 * np.pi * r[None, :] ** 3 * rho0[:, None] * fu      # dM/dln r
            # cumulative trapezoid in ln r, plus M(<R_MIN) ~ dM/dlnr(R_MIN) (a cusp no steeper
            # than r^-2; larger inner contributions are flagged through M_inner below)
            seg = 0.5 * (dm_dlnr[:, 1:] + dm_dlnr[:, :-1]) * np.diff(lnr)[None, :]
            M = np.concatenate([dm_dlnr[:, :1], dm_dlnr[:, :1] + np.cumsum(seg, axis=1)], axis=1)
            rho_mean = M / (4.0 / 3.0 * np.pi * r[None, :] ** 3)
        good = np.all(np.isfinite(M), axis=1) & np.all(fu >= 0, axis=1)
        below = rho_mean < target
        for j in range(len(t)):
            if not good[j] or below[j, 0] or not below[j].any():
                continue      # negative/non-finite density, or no crossing inside the grid
            i = int(np.argmax(below[j]))           # first radius where the mean density < target
            x0, x1 = np.log(rho_mean[j, i - 1] / target), np.log(rho_mean[j, i] / target)
            lr = lnr[i - 1] + x0 / (x0 - x1) * (lnr[i] - lnr[i - 1])
            r200 = float(np.exp(lr))
            out["r200"][a + j] = r200
            out["M200"][a + j] = 4.0 / 3.0 * np.pi * r200 ** 3 * target
            out["M_Rlast"][a + j] = float(np.exp(np.interp(np.log(r_last[a + j]), lnr, np.log(np.maximum(M[j], 1e-300)))))
            out["M_inner"][a + j] = float(np.exp(np.interp(np.log(INNER_R), lnr, np.log(np.maximum(M[j], 1e-300)))))
    return out


# ----------------------------------------------------------------------------------------
# one galaxy, one function
# ----------------------------------------------------------------------------------------
def safe(name):
    return name.replace("/", "_").replace("+", "p")


def run_one(galaxy, fn, args, seed):
    out_dir = os.path.join(args.out, safe(galaxy))
    os.makedirs(out_dir, exist_ok=True)
    npz, js = os.path.join(out_dir, f"f{fn['k']}.npz"), os.path.join(out_dir, f"f{fn['k']}.json")
    if os.path.exists(js) and not args.rerun:
        with open(js) as f:
            if json.load(f).get("function") == fn["function"]:
                print(f"[{galaxy}] f{fn['k']} done already: {fn['function']}", flush=True)
                return
    t0 = time.time()
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import esr.fitting.test_all as test_all
    import esr.fitting.match as match_mod
    from esr.fitting.dm_likelihood import MIGHTEELikelihood

    res = {"galaxy": galaxy, "function": fn["function"], "comp": fn["comp"], "DL": fn["DL"],
           "weight": fn["weight"], "status": "ok"}
    try:
        lk = MIGHTEELikelihood(data_file=args.data_file, name=galaxy, run_name=f"masses_tmp/{safe(galaxy)}",
                               data_dir=HERE, use_physical_scale=True, fit_ml=True,
                               fn_library_dir=args.fn_library_dir)
        # a) best fit (start of the chain), with the ESR optimiser and settings
        fit = test_all.optimise_fun_direct_nm(fn["function"], lk, tmax=60, pmin=-6, pmax=10,
                                              try_integration=False, log_opt=True,
                                              max_param_shape=MAX_FUN_PARAMS, method="DIRECT")
        nll_fit, full, inc, d, f_ml = fit[0], np.asarray(fit[1], float), fit[5], fit[6], fit[9]
        _, eq, integrated = lk.run_sympify(fn["function"], tmax=60, try_integration=False)
        nshape = int(lk.nparam_shape)
        eq_numpy = match_mod.make_lambdified_eq(eq, nshape)
        theta_ml = np.concatenate([full[:nshape], full[MAX_FUN_PARAMS:MAX_FUN_PARAMS + 2]])
        active = [f"a{i}" for i in range(nshape)] + ["rho0", "rs"]
        start_log, signs = [], []
        for name, v in zip(active, theta_ml):
            ok = np.isfinite(v) and v != 0
            start_log.append(float(np.log10(abs(v))) if ok else float(np.mean(PRIOR_BOX.get(name, PRIOR_BOX["shape"]))))
            signs.append(float(np.sign(v)) if ok else 1.0)
        res.update(nshape=nshape, nll_fit=float(nll_fit), theta_fit=[float(v) for v in theta_ml],
                   inc_fit=float(inc), d_fit=float(d), f_fit=float(f_ml), active_names=active)

        # b) posterior
        loss = lk.get_wrapped_like(lk.get_loss(eq_numpy, integrated, value="evaluate", include_priors=True))

        def fop(th):
            return loss(jnp.asarray(th, dtype=jnp.float64), lk.xvar, lk.yvar, lk.yerr_lo, lk.yerr_hi)

        prior = {"inc_mean": float(lk.inc_true), "inc_sd": float(lk.e_inc),
                 "d_mean": float(lk.distance_true), "d_sd": float(lk.e_d), "f_sd": float(lk.sigma_frac_ml)}
        theta, gal, diag = run_hmc(fop, active, signs, start_log, prior,
                                   (float(inc), float(d), float(f_ml) if np.isfinite(f_ml) else 1.0),
                                   seed, args.num_warmup, args.num_samples)
        res.update(diag)
        res["ml_check"] = diag["nll_min_samples"] - float(nll_fit)   # < 0: the chain found a better fit

        # c) masses; radii scale with the sampled distance (R = theta_obs * D)
        import pandas as pd   # redshift from the catalogue (one value per galaxy)
        cat = pd.read_csv(os.path.join(HERE, args.data_file), sep=None, engine="python")
        z = float(cat.loc[cat["Galaxy"] == galaxy, "z"].iloc[0])
        target = args.delta * rho_ref(z, args.ref)
        r_last = float(np.max(np.asarray(lk.xvar))) * gal[:, 1] / float(lk.distance_true)
        m = masses_from_samples(eq_numpy, nshape, theta, r_last, target)
        frac_extrap = 1.0 - m["M_Rlast"] / m["M200"]
        np.savez_compressed(npz, theta=theta, Inc=gal[:, 0], D=gal[:, 1], f_ml=gal[:, 2], r_last=r_last,
                            r200=m["r200"], M200=m["M200"], M_Rlast=m["M_Rlast"], M_inner=m["M_inner"],
                            frac_extrap=frac_extrap)
        ok = np.isfinite(m["M200"])
        res.update(z=z, rho_target=target, delta=args.delta, ref=args.ref,
                   frac_no_r200=float(1 - ok.mean()),
                   frac_inner_flag=float(np.mean(m["M_inner"][ok] / m["M200"][ok] > INNER_TOL)) if ok.any() else np.nan)
        for key in ("M200", "r200", "M_Rlast"):
            v = m[key][ok]
            res[key] = [float(x) for x in np.percentile(v, [16, 50, 84])] if len(v) else None
        res["frac_extrap_median"] = float(np.median(frac_extrap[ok])) if ok.any() else None
    except Exception as e:  # keep going with the other functions
        res.update(status="failed", error=f"{type(e).__name__}: {e}")
    res["seconds"] = round(time.time() - t0, 1)
    with open(js, "w") as f:
        json.dump(res, f, indent=1)
    msg = (f"M200 = {res['M200'][1]:.3e} Msun, frac_extrap {res['frac_extrap_median']:.2f}, "
           f"div {res['n_divergent']}, r_hat {res['max_r_hat']:.3f}") if res.get("M200") else res.get("error", "no M200")
    print(f"[{galaxy}] f{fn['k']} {fn['function']} (w={fn['weight']:.3f}): {msg}  ({res['seconds']} s)", flush=True)


def run_galaxy(task):
    galaxy, args, seed = task
    sel, _ = select_functions(args.ranking, args.prel_cut, args.max_functions)
    for fn in sel:
        run_one(galaxy, fn, args, seed)
    return galaxy


def galaxies_from(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


# ----------------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------------
def cmd_run(args):
    sel, cum = select_functions(args.ranking, args.prel_cut, args.max_functions)
    print(f"{len(sel)} functions, covering {cum:.4f} of the total weight:")
    for s in sel:
        print(f"  f{s['k']:<3} w={s['weight']:.4f}  dDL={s['DL'] - sel[0]['DL']:6.2f}  comp {s['comp']}  {s['function']}")
    gals = galaxies_from(args.galaxy_file)
    if args.galaxy:
        if args.galaxy not in gals:
            raise SystemExit(f"{args.galaxy} not in {args.galaxy_file}")
        todo = [args.galaxy]
    elif args.all:
        todo = gals
    else:
        raise SystemExit("give --galaxy NAME or --all")
    tasks = [(g, args, gals.index(g)) for g in todo]
    if args.workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for g in pool.imap_unordered(run_galaxy, tasks):
                print(f"finished {g}", flush=True)
    else:
        for t in tasks:
            run_galaxy(t)


def cmd_submit(args):
    gals = galaxies_from(args.galaxy_file)
    base = [sys.executable, os.path.abspath(__file__), "run", "--ranking", os.path.abspath(args.ranking),
            "--out", os.path.abspath(args.out), "--prel-cut", str(args.prel_cut),
            "--max-functions", str(args.max_functions), "--num-warmup", str(args.num_warmup),
            "--num-samples", str(args.num_samples), "--delta", str(args.delta), "--ref", args.ref,
            "--data-file", args.data_file, "--galaxy-file", os.path.abspath(args.galaxy_file)]
    if args.fn_library_dir:
        base += ["--fn-library-dir", args.fn_library_dir]
    if args.rerun:
        base += ["--rerun"]
    for g in gals:
        cmd = ["addqueue", "-q", args.queue, "-n", "1", "-m", str(args.mem), "--group", "mightee_masses"] + base + ["--galaxy", g]
        if args.dry_run:
            print(" ".join(shlex.quote(c) for c in cmd))
        else:
            subprocess.run(cmd, check=True)
    print(f"{'Would submit' if args.dry_run else 'Submitted'} {len(gals)} jobs.")


def weighted_mixture(per_fn, key, rng, n_draw):
    """Draw n_draw samples from the functions in proportion to their weights (renormalised over
    the functions that have samples). Returns samples (NaNs dropped) and the NaN fraction."""
    usable = [(w, s[key]) for w, s in per_fn if s is not None and len(s[key])]
    if not usable:
        return np.array([]), np.nan
    w = np.array([u[0] for u in usable]); w /= w.sum()
    pick = rng.choice(len(usable), size=n_draw, p=w)
    draws = np.concatenate([rng.choice(usable[i][1], size=int((pick == i).sum())) for i in range(len(usable))])
    return draws[np.isfinite(draws)], float(np.mean(~np.isfinite(draws)))


def cmd_table(args):
    sel, cum = select_functions(args.ranking, args.prel_cut, args.max_functions)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "selection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "function", "comp", "DL", "dDL", "P_rel", "weight"])
        for s in sel:
            w.writerow([s["k"], s["function"], s["comp"], s["DL"], s["DL"] - sel[0]["DL"], s["prel"], s["weight"]])
    rng = np.random.default_rng(0)
    per_rows, mix_rows, missing = [], [], []
    for g in galaxies_from(args.galaxy_file):
        per_fn = []
        for s in sel:
            base = os.path.join(args.out, safe(g), f"f{s['k']}")
            if not os.path.exists(base + ".json"):
                missing.append((g, s["k"]))
                per_fn.append((s["weight"], None))
                continue
            with open(base + ".json") as f:
                j = json.load(f)
            d = np.load(base + ".npz") if j.get("status") == "ok" and os.path.exists(base + ".npz") else None
            per_fn.append((s["weight"], d))
            per_rows.append([g, s["k"], s["function"], s["weight"], j.get("status")]
                            + (j.get("M200") or [np.nan] * 3) + (j.get("r200") or [np.nan] * 3)
                            + (j.get("M_Rlast") or [np.nan] * 3)
                            + [j.get("frac_extrap_median"), j.get("frac_no_r200"), j.get("frac_inner_flag"),
                               j.get("n_divergent"), j.get("max_r_hat"), j.get("ml_check")])
        row = [g]
        for key in ("M200", "r200", "M_Rlast", "frac_extrap"):
            v, fnan = weighted_mixture(per_fn, key, rng, args.n_draw)
            row += list(np.percentile(v, [16, 50, 84])) if len(v) else [np.nan] * 3
            if key == "M200":
                row.append(fnan)
        n_ok = sum(d is not None for _, d in per_fn)
        row += [n_ok, sum(w for w, d in per_fn if d is not None)]
        mix_rows.append(row)
    with open(os.path.join(args.out, "masses_per_function.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["galaxy", "k", "function", "weight", "status", "M200_16", "M200_50", "M200_84",
                    "r200_16", "r200_50", "r200_84", "M_Rlast_16", "M_Rlast_50", "M_Rlast_84",
                    "frac_extrap_median", "frac_no_r200", "frac_inner_flag", "n_divergent", "max_r_hat", "ml_check"])
        w.writerows(per_rows)
    with open(os.path.join(args.out, "masses_mixture.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["galaxy", "M200_16", "M200_50", "M200_84", "frac_no_r200", "r200_16", "r200_50", "r200_84",
                    "M_Rlast_16", "M_Rlast_50", "M_Rlast_84", "frac_extrap_16", "frac_extrap_50", "frac_extrap_84",
                    "n_functions_ok", "weight_ok"])
        w.writerows(mix_rows)
    print(f"{len(sel)} functions (cover {cum:.4f} of the weight), {len(mix_rows)} galaxies -> {args.out}/masses_mixture.csv")
    if missing:
        gm = sorted({g for g, _ in missing})
        print(f"WARNING: {len(missing)} galaxy/function results missing ({len(gm)} galaxies), e.g. {gm[:5]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "table", "submit"])
    p.add_argument("--ranking", required=True, help="across-comp ranking table (.dat) with the functions and DLs")
    p.add_argument("--out", default="masses_output")
    p.add_argument("--galaxy", help="run: one galaxy")
    p.add_argument("--all", action="store_true", help="run: every galaxy in --galaxy-file")
    p.add_argument("--workers", type=int, default=1, help="run --all: parallel processes")
    p.add_argument("--galaxy-file", default=os.path.join(HERE, "galaxy_names.txt"))
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--prel-cut", type=float, default=0.9999)
    p.add_argument("--max-functions", type=int, default=20)
    p.add_argument("--num-warmup", type=int, default=NUM_WARMUP)
    p.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    p.add_argument("--delta", type=float, default=200.0)
    p.add_argument("--ref", choices=["crit", "mean"], default="crit")
    p.add_argument("--n-draw", type=int, default=20000, help="table: mixture draws per galaxy")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--queue", default="redwood", help="submit: addqueue queue")
    p.add_argument("--mem", type=int, default=6, help="submit: GB per job")
    p.add_argument("--dry-run", action="store_true", help="submit: print the addqueue commands only")
    args = p.parse_args()
    args.out = os.path.abspath(args.out)
    {"run": cmd_run, "table": cmd_table, "submit": cmd_submit}[args.command](args)


if __name__ == "__main__":
    main()
