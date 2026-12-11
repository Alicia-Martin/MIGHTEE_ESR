"""
Checks 2 and 3 for the stellar mass-to-light systematic (no production code changed).

Model, per galaxy (same forward model as dm_likelihood.get_loss, plus Upsilon):
    v_bar^2(r) = (D/D_true) [ Ups * (r/r_ref)^beta * v_star^2 + v_gas^2 ]
    v_pred     = sqrt(v_bar^2 + v_DM^2(r D/D_true)) * sin(Inc),  data v_raw = v_obs sin(inc_cat)
    priors: Inc, D as production; ln Ups ~ N(0, sig_ups ln10); beta ~ N(0, SIG_BETA)
r_ref = geometric-mean radius of the galaxy's points (decorrelates beta from Ups).
v_DM^2 comes from MIGHTEELikelihood.get_pred (dm component), so the halo is
computed exactly as in production. Catalogue: v_bar_total^2 = v_stars^2 + v_gas_total^2.

Settings:
    base   Ups = 1, beta = 0               (current likelihood)
    s05    sig_ups = 0.05 dex, beta = 0    \
    s10    sig_ups = 0.10 dex, beta = 0     > check 3 (does the ranking move?)
    s20    sig_ups = 0.20 dex, beta = 0    /
    grad   sig_ups = 0.10 dex, beta free   check 2 (is beta constrained by the data?)

Reported loss = -logL(data) + all priors, the same quantity production calls -logL.
Codelen is not recomputed (all profiles here have only rho0, rs).

    python ml_systematics_check.py fit --workers 2      # resumable, ~/mightee_ml_check/fits.jsonl
    python ml_systematics_check.py summary
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"
OUT = os.path.expanduser("~/mightee_ml_check")
LN10 = 2.302585092994046
SIG_BETA = 0.5

PROFILES = {
    "ESR1": "1/(x**2 + x)",
    "ESR2": "1/(x*(x + 1/x))",
    "ESR3": "1/(x**2 + 1/x)",
    "NFW": "1/(x*(x + 1)**2)",
    "Burkert": "1/((x + 1)*(x**2 + 1))",
}
# name: (sig_ups in dex or None for fixed Ups=1, beta free)
SETTINGS = {"base": (None, False), "s05": (0.05, False), "s10": (0.10, False),
            "s20": (0.20, False), "grad": (0.10, True)}


def fit_galaxy(galaxy):
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    import numpy as np
    import pandas as pd
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from esr.fitting.dm_likelihood import MIGHTEELikelihood
    from esr.fitting.test_all import lambdify_equation

    df = pd.read_csv(DATA_FILE, sep=None, engine="python")
    g = df[df["Galaxy"] == galaxy].sort_values("Radius_arcsec")
    v_star2 = jnp.asarray(g["v_stars"].to_numpy() ** 2)
    vg = g["v_gas_total"].to_numpy()
    v_gas2 = jnp.asarray(vg * np.abs(vg))

    out = []
    for pname, fcn in PROFILES.items():
        lk = MIGHTEELikelihood(data_file=DATA_FILE, name=galaxy, run_name="ml_check",
                               use_physical_scale=True)
        _, eq, integrated = lk.run_sympify(fcn, try_integration=False)
        eq_numpy = lambdify_equation(eq, 0)
        x, y = lk.xvar, lk.yvar
        lo, hi = lk.yerr_lo, lk.yerr_hi
        sin_cat = np.sin(np.deg2rad(lk.inc_true))
        r_ref = float(np.exp(np.mean(np.log(np.asarray(x)))))
        lnx = jnp.log(x / r_ref)

        def loss(p, sig_ups):
            # p = [ln rho0, ln rs, Inc, D, ln Ups, beta]
            theta = jnp.exp(p[:2])
            Inc, D, lnU, beta = p[2], p[3], p[4], p[5]
            _, dm_v2, _ = lk.get_pred(x, theta, eq_numpy, integrated=integrated, D=D, Inc=None,
                                      return_components=True)
            vbar2 = (D / lk.distance_true) * (jnp.exp(lnU + beta * lnx) * v_star2 + v_gas2)
            v_pred = jnp.sqrt(jnp.maximum(vbar2 + dm_v2, 0.0)) * jnp.sin(jnp.deg2rad(Inc))
            nll = jnp.sum(lk.neg_log_asymmetric_gaussian(y * sin_cat, v_pred, lo * sin_cat, hi * sin_cat))
            nll = nll + lk._neg_log_truncated_gaussian(Inc, lk.inc_true, lk.e_inc, 0.0, 90.0)
            nll = nll + lk._neg_log_truncated_gaussian(D, lk.distance_true, lk.e_d, 0.0, np.inf)
            # Gaussian priors without their normalisation (same constant for every profile;
            # zero when Ups or beta is held fixed at 0)
            return nll + 0.5 * (lnU / (sig_ups * LN10)) ** 2 + 0.5 * (beta / SIG_BETA) ** 2

        vg_fun = jax.jit(jax.value_and_grad(loss))
        hess = jax.jit(jax.hessian(loss))

        # starts: grid in rs, rho0 so the halo roughly makes up v_obs^2 - v_bar^2 at the last point
        r_max = float(x[-1])
        need = max(float(y[-1] ** 2 - lk.v_bar[-1] ** 2), 0.3 * float(y[-1] ** 2))
        starts = []
        for lrs in np.log(r_max) + np.linspace(-3, 4, 8):
            t = jnp.exp(jnp.array([0.0, lrs]))
            _, dm1, _ = lk.get_pred(x, t, eq_numpy, integrated=integrated, return_components=True)
            starts.append([np.log(need / max(float(dm1[-1]), 1e-300)), lrs])

        prev = None
        for sname, (sig_dex, beta_free) in SETTINGS.items():
            free = np.array([True, True, True, True, sig_dex is not None, beta_free])
            sig = 1e-3 if sig_dex is None else sig_dex  # value irrelevant when Ups is fixed
            const = np.zeros(6)

            def f(q):
                p = const.copy(); p[free] = q
                v, gr = vg_fun(jnp.asarray(p), sig)
                v = float(v)
                if not np.isfinite(v):
                    return 1e30, np.zeros(free.sum())
                return v, np.nan_to_num(np.asarray(gr)[free])

            # wide rho0/rs bounds: some fits run off to rs -> inf limits (ln rs ~ 500), and the
            # next setting starts from the previous optimum, so it must stay reachable
            bounds = np.array([(-1000, 1000), (-1000, 1000),(1.0, 89.9), (0.3 * lk.distance_true, 3 * lk.distance_true),
                               (-3, 3), (-5, 5)])[free]
            inits = [np.array(s + [lk.inc_true, lk.distance_true, 0.0, 0.0]) for s in starts]
            if prev is not None:
                inits.insert(0, prev.copy())
            best = None
            for p0 in inits:
                p0 = p0.copy(); p0[2] = min(max(p0[2], 1.5), 89.5)
                q0 = np.clip(p0[free], bounds[:, 0], bounds[:, 1])
                r = minimize(f, q0, jac=True, method="L-BFGS-B", bounds=bounds)
                r = minimize(lambda q: f(q)[0], r.x, method="Nelder-Mead",
                             options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9})
                if best is None or r.fun < best.fun:
                    best = r
            p = const.copy(); p[free] = best.x
            prev = p
            # marginal widths of ln Ups and beta from the Hessian (Laplace)
            H = np.asarray(hess(jnp.asarray(p), sig))[np.ix_(free, free)]
            try:
                cov = np.linalg.inv(H)
                sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            except np.linalg.LinAlgError:
                sd = np.full(free.sum(), np.nan)
            sd_full = np.full(6, np.nan); sd_full[free] = sd
            out.append({"galaxy": galaxy, "profile": pname, "setting": sname, "loss": float(best.fun),
                        "params": [float(v) for v in p], "sd": [None if not np.isfinite(v) else float(v) for v in sd_full],
                        "n": int(len(x)), "f_star": float(np.median(np.asarray(v_star2) / np.asarray(lk.v_bar) ** 2))})
    return out


def cmd_fit(a):
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fits.jsonl")
    done = {json.loads(l)["galaxy"] for l in open(path)} if os.path.exists(path) else set()
    gals = [g for g in open(os.path.join(HERE, "galaxy_names.txt")).read().split() if g not in done]
    if a.galaxies:
        gals = [g for g in a.galaxies.split(",") if g not in done]
    print(f"{len(gals)} galaxies to do", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool, open(path, "a") as fo:
        for k, rows in enumerate(pool.imap_unordered(fit_galaxy, gals), 1):
            for r in rows:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            b = {r["profile"]: r["loss"] for r in rows if r["setting"] == "base"}
            print(f"{k}/{len(gals)} {rows[0]['galaxy']:<26} base ESR1 {b['ESR1']:.2f} NFW {b['NFW']:.2f}", flush=True)


def cmd_summary(a):
    import numpy as np
    import pandas as pd
    rows = [json.loads(l) for l in open(os.path.join(OUT, "fits.jsonl"))]
    df = pd.DataFrame(rows)
    gal = sorted(df.galaxy.unique())
    lines = [f"{len(gal)} galaxies, {len(df)} fits"]

    # validation: base ESR1 vs production refit with the same likelihood
    ref = {r["galaxy"]: r["nll"] for r in map(json.loads, open(os.path.expanduser("~/mightee_inc_test/cuspT.jsonl")))}
    b = df[(df.profile == "ESR1") & (df.setting == "base")].set_index("galaxy").loss
    d = np.array([b[g] - ref[g] for g in b.index if ref.get(g) is not None])
    lines.append(f"\nvalidation ESR1 base - production cuspT: sum {d.sum():+.2f}, median {np.median(d):+.3f}, "
                 f"min {d.min():+.2f}, max {d.max():+.2f}  (negative = this fit found a better optimum)")

    # check 3: summed loss per profile and setting, relative to the best profile in each setting
    piv = df.pivot_table(index="profile", columns="setting", values="loss", aggfunc="sum")[list(SETTINGS)]
    lines.append("\nCHECK 3: summed -logL (incl. priors) minus best profile, per setting")
    lines.append((piv - piv.min()).round(2).to_string())
    lines.append("\nsummed -logL relative to base (negative = Ups/beta improve the fit)")
    lines.append(piv.sub(piv["base"], axis=0).round(2).to_string())
    for big in (6, 8):
        sub = df[df.n >= big]
        if sub.galaxy.nunique():
            p2 = sub.pivot_table(index="profile", columns="setting", values="loss", aggfunc="sum")[list(SETTINGS)]
            lines.append(f"\n  galaxies with >= {big} points ({sub.galaxy.nunique()}): minus best profile")
            lines.append((p2 - p2.min()).round(2).to_string())

    # posterior on Ups (s10) and beta (grad) for the best profile
    lines.append("\nCHECK 2: is beta constrained? (setting grad, prior beta ~ N(0, %.1f))" % SIG_BETA)
    for prof in ("ESR1", "NFW"):
        s = df[(df.profile == prof) & (df.setting == "grad")]
        beta = np.array([p[5] for p in s.params]); sd = np.array([v[5] if v[5] else np.nan for v in s.sd])
        ok = np.isfinite(sd) & (sd > 0)
        shrink = sd[ok] / SIG_BETA
        w = 1 / sd[ok] ** 2
        mean = np.sum(w * beta[ok]) / w.sum()
        # Laplace sd includes the prior; the data-only information is 1/sd^2 - 1/SIG_BETA^2
        info = np.clip(1 / sd[ok] ** 2 - 1 / SIG_BETA ** 2, 0, None)
        lines.append(f"  {prof}: {ok.sum()} galaxies; posterior sd / prior sd: median {np.median(shrink):.2f}, "
                     f"10% {np.percentile(shrink, 10):.2f}; galaxies with sd < 0.5 prior: {(shrink < 0.5).sum()}")
        lines.append(f"    beta: median {np.median(beta):+.3f}, precision-weighted mean {mean:+.3f} +- {w.sum() ** -0.5:.3f}; "
                     f"|beta/sd| > 2 in {(np.abs(beta[ok] / sd[ok]) > 2).sum()} galaxies")
        lines.append(f"    data-only information on beta summed over galaxies -> sd {info.sum() ** -0.5 if info.sum() > 0 else np.inf:.3f}")
        dl = (df[(df.profile == prof) & (df.setting == "grad")].set_index("galaxy").loss
              - df[(df.profile == prof) & (df.setting == "s10")].set_index("galaxy").loss)
        lines.append(f"    loss(grad) - loss(s10): sum {dl.sum():+.2f}, galaxies improving by > 2: {(dl < -2).sum()}")
    for prof in ("ESR1", "NFW"):
        for sname in ("s05", "s10", "s20"):
            s = df[(df.profile == prof) & (df.setting == sname)]
            lu = np.array([p[4] for p in s.params]) / LN10
            sd = np.array([v[4] if v[4] else np.nan for v in s.sd]) / LN10
            sig = SETTINGS[sname][0]
            lines.append(f"  log10 Ups {prof} {sname}: median {np.median(lu):+.3f}, mean {lu.mean():+.3f}, "
                         f"scatter {lu.std():.3f} dex; posterior sd / prior: median {np.nanmedian(sd) / sig:.2f}; "
                         f"|lnU| at > 2 prior sd: {(np.abs(lu) > 2 * sig).sum()}")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "summary"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--galaxies", default="")
    a = ap.parse_args()
    (cmd_fit if a.step == "fit" else cmd_summary)(a)


if __name__ == "__main__":
    main()
