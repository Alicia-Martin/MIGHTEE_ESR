"""Global/local re-fit (as nested_global_local.py: same likelihood, same codelen, same output columns) with
restarts of BOTH the global and the local parameters.

  locals   each galaxy: Levenberg-Marquardt from many random starts (rs log-uniform, rho0 matched to the data,
           Inc/D/f around their catalogue values) plus the all-local fit and the best solution so far
  globals  Nelder-Mead from: the median of the all-local fits, the value found by nested_global_local.py
           (--previous folder, if any) and the best of many random values; the solution with the lowest DL is kept

Every MPI rank fits whole candidates on its own, taking the next free one (claim files in <out-dir>/claims),
so any number of jobs can run at once on the same list. A candidate already in <out-dir> is not repeated.
If jobs were killed: delete <out-dir>/claims when NO job is running, and launch again.
"""
import argparse, csv, glob, itertools, json, math, os, time
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
import sympy
import jax, jax.numpy as jnp
from mpi4py import MPI
from scipy.optimize import minimize
import esr.fitting.match as match
from esr.fitting.dm_likelihood import MIGHTEELikelihood
from combine_all_galaxies import galaxy_out_dir, max_param_total, resolve_fn_dir
from dedup import galaxy_weight
from nested_global_local import load_candidates
from screen_global_local import load_allfcn_and_aifeyn

rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
FIELDS = ["comp", "row", "function", "global_idx", "global_values", "DL_mixed", "DL_local", "DL_optimistic",
          "negloglike_sum", "codelen_local", "codelen_global", "aifeyn", "outer_evals", "outer_converged",
          "global_floored", "global_integral_fallback", "seconds", "starts", "negloglike_fp"]
BADGAL = 1e4   # -logL of a galaxy with no valid point, so that the search can still move
# --physical: rho(r) = rho0 f(r/rs) must be >= 0 and must not blow up at ANY radius, not only on the data grid.
# The enclosed mass and the physical rule are in esr/fitting/mass_integral.py, shared with the per-galaxy fitter.
from esr.fitting.mass_integral import SEGS, HDATA, RESOLVED, XG, JUMP, simpson, mass_grid, enclosed_mass, physical as physical_rule


class Data:
    """all galaxies, padded and grouped by the size of their radial grid"""
    def __init__(self, LK):
        self.LK = LK
        self.w = np.array([galaxy_weight(k.name) for k in LK])   # duplicate-rule fingerprint (dedup.py)
        for k in LK:
            k.run_sympify("1/(x**2 + x)", try_integration=False)   # builds extended_R
        ln = lambda k, v, m, s, hi: float(k._neg_log_truncated_gaussian(v, m, s, 0.0, hi))
        self.const = np.array([ln(k, k.inc_true, k.inc_true, k.e_inc, 90.0) + ln(k, k.distance_true, k.distance_true, k.e_d, np.inf)
                               + ln(k, 1.0, 1.0, k.sigma_frac_ml, np.inf) for k in LK])
        ng = np.array([len(k.extended_R) for k in LK])
        npt = np.array([len(k.xvar) for k in LK])
        grids = [mass_grid(np.asarray(k.xvar, float)) for k in LK]
        pad = lambda a, L, v: np.concatenate([np.asarray(a, float), np.full(L - len(a), v)])
        self.buckets = []
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 10**9)):     # by number of data points (grid size)
            ii = np.where((npt > lo) & (npt <= hi))[0]
            if not len(ii):
                continue
            n, m = max(len(grids[i][0]) for i in ii), npt[ii].max()
            d = {q: [] for q in "R W W2 tail Ro v lo hi vb2 vs2 mask inc ei D ed sf sc const".split()}
            for i in ii:
                k, (R, W, W2, tail) = LK[i], grids[i]
                M, sc = len(k.xvar), np.sin(np.deg2rad(k.inc_true))
                assert np.all(np.diff(k.xvar) >= 0) and k.xvar[0] > 0
                Wp, W2p = np.zeros((m, n)), np.zeros((m, n))
                Wp[:M, :len(R)], W2p[:M, :len(R)] = W, W2
                for q, v in dict(R=pad(R, n, R[-1]), W=Wp, W2=W2p, tail=pad(tail, n, 0), Ro=pad(k.xvar, m, 1), v=pad(k.yvar * sc, m, 0),
                                 lo=pad(k.yerr_lo * sc, m, 1), hi=pad(k.yerr_hi * sc, m, 1), vb2=pad(k.v_bar**2, m, 1),
                                 vs2=pad(k.v_star**2, m, 0), mask=pad(np.ones(M), m, 0), inc=k.inc_true, ei=k.e_inc,
                                 D=k.distance_true, ed=k.e_d / k.distance_true, sf=k.sigma_frac_ml, sc=sc,
                                 const=self.const[i]).items():
                    d[q].append(v)
            self.buckets.append((ii, {q: jnp.asarray(np.array(v)) for q, v in d.items()}))
        # subset for the first look at each random value: >= 5 points and a short grid (~38 galaxies)
        self.quick = []
        for ii, dat in self.buckets:
            s = np.where((npt[ii] >= 5) & (ng[ii] <= 512))[0]
            if len(s):
                self.quick.append((ii[s], {q: w[s] for q, w in dat.items()}))


class Candidate:
    """z = [ln rho0, ln rs, Inc, D/D_cat, f, asinh(local shape parameters)] for each galaxy, at globals g"""
    def __init__(self, fcn, gidx, data, seed, physical=False):
        self.data, self.gidx = data, list(gidx)
        lk = data.LK[0]
        self.fcn, eq, _ = lk.run_sympify(fcn, tmax=5, try_integration=False)
        self.n = n = lk.nparam_shape
        self.lidx = [j for j in range(n) if j not in self.gidx]
        self.nz = 5 + len(self.lidx)
        self.rng = np.random.default_rng(seed)
        fn, G = match.make_lambdified_eq(eq, n), lk.G
        fn_alt = None if lk.eq_diff_alt is None else match.make_lambdified_eq(sympy.together(eq), n)   # see dm_likelihood.check_density
        gpos, lpos = {j: i for i, j in enumerate(self.gidx)}, {j: i for i, j in enumerate(self.lidx)}

        def shape(z, g):
            return [g[gpos[j]] if j in gpos else jnp.sinh(z[5 + lpos[j]]) for j in range(n)]

        xg = jnp.asarray(XG)

        def phys(a, form):   # f >= 0, defined and no pole for every x > 0
            return physical_rule(jnp.broadcast_to(jnp.asarray(form(xg, *a), float), xg.shape))

        def dm1(a, rs, d, dat):   # v_DM^2 for rho0 = 1 (inf if the mass diverges or is not resolved), f on the grid
            r = dat["R"] * d
            f = jnp.broadcast_to(jnp.asarray(fn(r / rs, *a), float), r.shape)
            fa = None if fn_alt is None else jnp.broadcast_to(jnp.asarray(fn_alt(r / rs, *a), float), r.shape)
            m = enclosed_mass(lambda rr: fn(rr / rs, *a), dat["W"], dat["W2"], r,
                              None if fn_alt is None else (lambda rr: fn_alt(rr / rs, *a)))
            return G * m / (dat["Ro"] * d), f, fa

        def resid(a, rho0, rs, inc, d, fm, dat):
            dm, f, fa = dm1(a, rs, d, dat)
            v2 = d * (dat["vb2"] + (fm - 1) * dat["vs2"]) + rho0 * dm
            vp = jnp.sqrt(jnp.maximum(v2, 1e-12)) * jnp.sin(jnp.deg2rad(inc))
            r = jnp.where(dat["mask"] > 0, (dat["v"] - vp) / jnp.where(vp >= dat["v"], dat["hi"], dat["lo"]), 0.0)
            pr = jnp.array([(inc - dat["inc"]) / dat["ei"], (d - 1) / dat["ed"], (fm - 1) / dat["sf"]])
            ok = (jnp.all(jnp.isfinite(rho0 * dm)) & (rho0 > 0) & (rs > 0) & (inc >= 0) & (inc <= 90)
                  & (d > 0) & (fm >= 0))
            # as dm_likelihood.check_density: the written form OR the combined form (sympy.together) passes, each
            # finite and >= 0 on the grid and (local shape parameters, checked for every galaxy) physical
            def ok_form(fv, form):
                o = jnp.all(jnp.isfinite(fv) & (fv >= 0))
                return o & phys(a, form) if (physical and self.lidx) else o
            okf = ok_form(f, fn)
            if fn_alt is not None:
                okf = okf | ok_form(fa, fn_alt)
            ok = ok & okf
            return jnp.concatenate([r, pr]), ok

        def rz(z, g, dat):
            return resid(shape(z, g), jnp.exp(z[0]), jnp.exp(z[1]), z[2], z[3], z[4], dat)

        def finish(r, ok):
            c = 0.5 * jnp.sum(r * r)
            return jnp.where(ok & jnp.isfinite(c), c, jnp.inf)

        jac = jax.jacfwd(lambda z, g, dat: rz(z, g, dat)[0])
        free = jnp.full(len(self.lidx), jnp.inf)
        zlo = jnp.concatenate([jnp.array([-jnp.inf, -jnp.inf, 1e-3, 1e-2, 0.0]), -free])
        zhi = jnp.concatenate([jnp.array([jnp.inf, jnp.inf, 90.0, jnp.inf, jnp.inf]), free])

        def lm(z, g, dat, nit):
            def body(s, _):
                z, c, lam = s
                r, _ok = rz(z, g, dat)
                J = jac(z, g, dat)
                J = jnp.where(jnp.isfinite(J), J, 0.0)
                A = J.T @ J
                st = jnp.linalg.solve(A + jnp.diag(lam * jnp.diag(A) + 1e-9), -J.T @ r)
                st = jnp.where(jnp.isfinite(st), st, 0.0)
                st = st.at[:2].set(jnp.clip(st[:2], -3, 3)).at[5:].set(jnp.clip(st[5:], -1, 1))
                zn = jnp.clip(z + st, zlo, zhi)
                cn = finish(*rz(zn, g, dat))
                acc = cn < c
                return (jnp.where(acc, zn, z), jnp.where(acc, cn, c),
                        jnp.where(acc, jnp.maximum(lam / 5, 1e-9), jnp.minimum(lam * 4, 1e9))), None
            (z, c, _), _ = jax.lax.scan(body, (z, finish(*rz(z, g, dat)), 1e-2), None, length=nit)
            return z, c

        def fill(z, g, dat):   # ln rho0 -> the amplitude that matches the data, times the random factor already in z[0]
            dm, _, _ = dm1(shape(z, g), jnp.exp(z[1]), 1.0, dat)
            t = jnp.maximum(dat["v"]**2 / dat["sc"]**2 - dat["vb2"], 0.1 * dat["v"]**2)
            return z.at[0].add(jnp.sum(jnp.where(dat["mask"] > 0, jnp.log(t) - jnp.log(dm), 0.0)) / jnp.sum(dat["mask"]))

        # -logL in the pipeline's own parameters [shape, rho0, rs, Inc, D, f], for the codelen
        def nll_theta(th, dat):
            r, ok = resid([th[j] for j in range(n)], th[n], th[n + 1], th[n + 2], th[n + 3] / dat["D"], th[n + 4], dat)
            return finish(r, ok) + dat["const"]

        # the same with rho0 and rs in units of their best fit (rr = [rho0, rs], th[n:n+2] = 1 there). ln(|theta|/Delta)
        # does not depend on the units, but rho0 ~ 1e159 makes d2/drho0^2 underflow to 0, which looked like a free parameter
        def nll_unit(th, rr, dat):
            return nll_theta(th.at[n:n + 2].multiply(rr), dat)

        self.nll_theta, self.nll_unit, self.dm1 = nll_theta, nll_unit, dm1
        # all shape parameters global: the condition depends on g only, checked once per g in total()/quick()
        def phys_either(a):
            return phys(a, fn) | phys(a, fn_alt) if fn_alt is not None else phys(a, fn)
        self.phys_g = jax.jit(lambda g: phys_either([g[gpos[j]] for j in range(n)])) if physical and not self.lidx else None
        self.lm = jax.jit(jax.vmap(jax.vmap(lm, (0, None, None, None)), (0, None, 0, None)), static_argnums=3)
        self.fill = jax.jit(jax.vmap(jax.vmap(fill, (0, None, None)), (0, None, 0)))
        self.nll_b = jax.jit(jax.vmap(nll_theta))
        self.hess_b = jax.jit(jax.vmap(jax.hessian(nll_unit)))

    def rand(self, dat, S):
        N, r = len(dat["inc"]), self.rng
        z = np.zeros((N, S, self.nz))
        z[..., 0] = r.normal(0, 0.7, (N, S))
        z[..., 1] = np.log(10) * r.uniform(-4, 5, (N, S))
        for j, mu, s in ((2, np.asarray(dat["inc"])[:, None], "ei"), (3, 1.0, "ed"), (4, 1.0, "sf")):
            z[..., j] = mu + 0.5 * np.asarray(dat[s])[:, None] * r.normal(size=(N, S))
        z[..., 2] = np.clip(z[..., 2], 5, 89.9)
        z[..., 3:5] = np.clip(z[..., 3:5], 0.1, None)
        if self.lidx:
            z[..., 5:] = np.arcsinh(r.choice([-1, 1], (N, S, len(self.lidx))) * 10**r.uniform(-1.3, 1, (N, S, len(self.lidx))))
        return z

    def total(self, g, S, nit, warm=()):
        """sum over galaxies of the best -logL over the local starts; (value, all galaxies valid, locals)"""
        g = jnp.asarray(g, float)
        val, Z = np.full(len(self.data.LK), np.inf), np.zeros((len(self.data.LK), self.nz))
        if self.phys_g is not None and not bool(self.phys_g(g)):
            return BADGAL * len(self.data.LK), False, (np.array(warm[0]) if len(warm) else Z)
        for ii, dat in self.data.buckets:
            st = [w[ii][:, None] for w in warm] + [np.asarray(self.fill(jnp.asarray(self.rand(dat, S)), g, dat))]
            z, c = self.lm(jnp.asarray(np.concatenate(st, 1)), g, dat, nit)
            c = np.where(np.isfinite(c), c, np.inf)
            k = (np.arange(len(ii)), c.argmin(1))
            val[ii], Z[ii] = c[k], np.asarray(z)[k]
        val = val + self.data.const
        ok = bool(np.all(np.isfinite(val)))
        return float(np.where(np.isfinite(val), np.minimum(val, BADGAL), BADGAL).sum()), ok, Z

    def quick(self, g):
        """sum of the best -logL over the galaxies of data.quick only, to compare random values of g"""
        g, tot = jnp.asarray(g, float), 0.0
        if self.phys_g is not None and not bool(self.phys_g(g)):
            return BADGAL * len(self.data.LK)
        for ii, dat in self.data.quick:
            z = self.fill(jnp.asarray(self.rand(dat, 8)), g, dat)
            c = np.asarray(self.lm(z, g, dat, 15)[1])
            tot += np.where(np.isfinite(c), np.minimum(c, BADGAL), BADGAL).min(1).sum()
        return float(tot)

    def theta(self, g, Z):
        th = np.zeros((len(Z), self.n + 5))
        th[:, self.gidx] = g
        if self.lidx:
            th[:, self.lidx] = np.sinh(Z[:, 5:])
        th[:, self.n:self.n + 2] = np.exp(Z[:, :2])
        th[:, self.n + 2] = Z[:, 2]
        th[:, self.n + 3] = Z[:, 3] * np.array([k.distance_true for k in self.data.LK])
        th[:, self.n + 4] = Z[:, 4]
        return th

    def price(self, g, Z):
        """nll, local codelen, global codelen, floored, integral fallback, fingerprint sum_g w_g nll_g (dedup.py)"""
        n, th = self.n, self.theta(g, Z)
        rr = th[:, n:n + 2].copy()
        tu = th.copy()
        tu[:, n:n + 2] = 1.0
        extra = np.arange(n, n + 5)
        local = np.r_[np.array(self.lidx, int), extra]
        nll = cl = fpv = 0.0
        fg, pf = np.zeros(len(self.gidx)), th.copy()
        dats = {}
        for ii, dat in self.data.buckets:
            H, v = np.asarray(self.hess_b(jnp.asarray(tu[ii]), jnp.asarray(rr[ii]), dat)), np.asarray(self.nll_b(jnp.asarray(th[ii]), dat))
            for b, i in enumerate(ii):
                di = dats[i] = {q: w[b] for q, w in dat.items()}
                try:
                    c, l, p, _ = match.compute_function_codelen(
                        self.fcn, tu[i], H[b], np.array(self.lidx, int), extra, local, np.array([], int),
                        lambda q, di=di, ri=jnp.asarray(rr[i]): self.nll_unit(jnp.asarray(q, float), ri, di), float(v[b]), number_points=10**3,
                        prior_idx=extra[2:],   # Inc, D, f: real priors
                        prior_sigma=[float(di["ei"]), float(di["ed"] * di["D"]), float(di["sf"])])
                    p = np.array(p, float)
                    p[n:n + 2] *= rr[i]
                except (OverflowError, FloatingPointError, ValueError) as err:
                    print(f"codelen failed for {self.fcn}: {err}", flush=True)
                    c, l, p = np.inf, np.inf, th[i]
                cl, nll, pf[i] = cl + c, nll + l, p
                fpv += self.data.w[i] * l
                fg = fg + np.diag(H[b])[self.gidx]
        Sigma = np.full(len(g), np.inf)
        ok = np.isfinite(fg) & (fg > 0)
        Sigma[ok] = 1 / np.sqrt(fg[ok])
        integral = False
        if not np.all(ok) and np.isfinite(nll + cl):
            integral = True
            pfb = [(jnp.asarray(pf[ii]), dat) for ii, dat in self.data.buckets]
            gi = jnp.array(self.gidx)
            def fop(q):
                q = jnp.asarray(q, float)
                return sum(jnp.sum(jax.vmap(lambda t, d: self.nll_theta(t.at[gi].set(q), d))(t, d)) for t, d in pfb)
            try:
                Sigma = match.get_sigma_from_integral(np.array(g, float), Sigma, fop, float(fop(g)),
                                                      active_idx=np.where(~ok)[0], fcn_i=self.fcn, number_points=10**3)
            except OverflowError:
                nll = np.inf
            Sigma = np.where(np.isnan(Sigma), np.inf, Sigma)
        Delta, gcl, floored = math.sqrt(12) * Sigma, 0.0, []
        for j, gj in enumerate(g):
            if gj == 0:
                continue
            if not np.isfinite(Delta[j]) or Delta[j] <= 0 or abs(gj) < Delta[j]:
                floored.append(j)
                gcl += math.log(2)
            else:
                gcl += math.log(2) + math.log(abs(gj) / Delta[j])
        return nll, cl, gcl, floored, integral, fpv


def fit(cand, data, allocal, previous, a):
    t0 = time.time()
    c = Candidate(cand["function"], cand["global_idx"], data, seed=cand["row"], physical=a.physical)
    ng, evals = len(c.gidx), [0]
    inits, Zl = [], None
    P = allocal.get((cand["comp"], cand["row"])) if allocal else None
    if P is not None:                       # P[galaxy] = [shape (n), rho0, rs, Inc, D, f]
        n = c.n
        with np.errstate(all="ignore"):
            Zl = np.column_stack([np.log(P[:, n]), np.log(P[:, n + 1]), P[:, n + 2],
                                  P[:, n + 3] / np.array([k.distance_true for k in data.LK]), P[:, n + 4],
                                  np.arcsinh(P[:, c.lidx])])
        bad = ~np.all(np.isfinite(Zl), axis=1)
        Zl[bad] = np.array([0, 0, 45, 1, 1] + [0.1] * len(c.lidx))
        g = np.nanmedian(np.where(np.isfinite(P[:, c.gidx]), P[:, c.gidx], np.nan), axis=0)
        if np.all(np.isfinite(g)):
            inits.append(("all-local", g))
    k = (cand["comp"], cand["row"], tuple(cand["global_idx"]))
    if k in previous:
        inits.append(("previous", np.array(previous[k])))
    warm0 = () if Zl is None else (Zl,)
    starts = []
    for nm, g in inits:
        v, ok, Z = c.total(g, 8, 25, warm0)
        starts.append((v, nm, g, Z))
    def rand_g():        # each global: 60% ordinary (0.05-10), 40% very small or large (1e-12 - 1e6), random sign
        w = c.rng.random(ng) < 0.6
        return c.rng.choice([-1, 1], ng) * 10**np.where(w, c.rng.uniform(-1.3, 1, ng), c.rng.uniform(-12, 6, ng))
    look = sorted(((c.quick(g), tuple(g)) for g in (rand_g() for _ in range(a.n_scan * ng))), key=lambda t: t[0])
    # full look at the best ones, at most 4 with the same signs and orders of magnitude (so that they differ)
    pick, kinds = [], {}
    for q, g in look:
        key = tuple((int(np.sign(x)), int(np.clip(np.floor(np.log10(abs(x)) / 2), -2, 1))) for x in g)
        if kinds.get(key, 0) < 2 and len(pick) < 2 * a.n_starts:
            kinds[key] = kinds.get(key, 0) + 1
            pick.append(np.array(g))
    scan = []
    for g in pick:
        v, ok, Z = c.total(g, 8, 25, warm0)
        scan.append((v, "random", g, Z))
    starts += sorted(scan, key=lambda t: t[0])
    def nm(st, rep, maxfev):    # one Nelder-Mead from st, updated in place; rep "log": fixed signs, any scale; "asinh": can change sign
        def f(g):
            evals[0] += 1
            if not np.all(np.isfinite(g)):
                return BADGAL * len(data.LK)
            v, ok, Z = c.total(g, 3, 20, (st["Z"],))
            if v < st["v"]:
                st.update(v=v, Z=Z, g=np.array(g))
            return v
        g = np.where(st["g"] == 0, 1e-12, st["g"])
        sg = np.sign(g)
        to = (lambda t: sg * 10.0**np.clip(t, -290, 290)) if rep == "log" else (lambda t: np.sinh(np.clip(t, -600, 600)))
        x = np.log10(np.abs(g)) if rep == "log" else np.arcsinh(g)
        o = minimize(lambda t: f(to(t)), x, method="Nelder-Mead", options=dict(
            maxfev=maxfev, xatol=1e-4, fatol=0.02,
            initial_simplex=np.vstack([x] + [x + (0.15 if rep == "log" else 0.25) * np.eye(ng)[j] for j in range(ng)])))
        st["conv"] = bool(o.success)

    # short fit of every start, then a full fit of the best distinct ones
    S = [dict(v=v, name=nm_, g=np.array(g, float), Z=Z, conv=False) for v, nm_, g, Z in starts]
    for st in S:
        nm(st, "log" if ng > 1 or st["g"][0] != 0 else "asinh", 25 * ng)
    S.sort(key=lambda t: t["v"])
    best = []
    for st in S:
        if len(best) < a.n_starts and all(abs(st["v"] - b["v"]) > 0.5 for b in best):
            best.append(st)
    runs = []
    for st in best:
        nm(st, "asinh", 60 + 30 * ng)
        nm(st, "log", 60 + 30 * ng)
        v, ok, Z = c.total(st["g"], 48, 80, (st["Z"],) + warm0)
        runs.append([v, st["name"], st["g"], Z, ok, st["conv"]])
    runs.sort(key=lambda r: r[0])
    # the lowest DL of the distinct solutions (a slightly better -logL can cost hundreds of nats of codelen)
    priced, seen = [], []
    for r in runs:
        if r[4] and r[0] < runs[0][0] + 300 and all(abs(r[0] - w) > 0.5 for w in seen):
            seen.append(r[0])
            pr = c.price(r[2], r[3])
            if np.isfinite(sum(pr[:3])):
                priced.append((sum(pr[:3]), r, pr))
    if priced:
        _, (v, nm_, g, Z, ok, conv), (nll, cl, gcl, fl, integ, fpv) = min(priced, key=lambda t: t[0])
    else:
        (v, nm_, g, Z, ok, conv), (nll, cl, gcl, fl, integ, fpv) = runs[0], (np.inf, np.inf, np.inf, [], False, np.nan)
    return dict(global_values=g, negloglike_sum=nll, codelen_local=cl, codelen_global=gcl, floored=fl, integral=integ,
                negloglike_fp=fpv,
                evals=evals[0], converged=conv, seconds=round(time.time() - t0, 1),
                starts="|".join(f"{r[1]}:{r[0]:.2f}" for r in runs))


def load_allocal(cands, galaxies, a, base_run):
    """{(comp,row): array(galaxies, [shape (n), rho0, rs, Inc, D, f])}; each rank reads some galaxies, all share"""
    out = {}
    from esr.generation import simplifier
    for comp in sorted({c["comp"] for c in cands}):
        fn = {c["row"]: c["function"] for c in cands if c["comp"] == comp}
        mpt = max_param_total(comp, True)
        mine = {}
        for i in range(rank, len(galaxies), size):
            p = os.path.join(galaxy_out_dir(a.data_dir, base_run, "rhoTrue", galaxies[i], comp), f"codelen_matches_comp{comp}.dat")
            got, last = {}, max(fn)
            with open(p) as f:
                for r, line in enumerate(itertools.islice(f, last + 1)):
                    if r in fn:
                        x = np.array(line.split(), float)
                        if len(x) != 3 + 2 * mpt + 6:
                            raise ValueError(f"{p}: {len(x)} columns, expected {3 + 2 * mpt + 6}")
                        n = simplifier.count_params([fn[r]], 4)[0]
                        b = 3 + 2 * mpt
                        got[r] = np.r_[x[3:3 + n], x[3 + mpt - 2:3 + mpt], x[b:b + 3]]
            if set(got) != set(fn):
                raise ValueError(f"{p}: rows missing")
            mine[i] = got
        every = {}
        for d in MPI.COMM_WORLD.allgather(mine):
            every.update(d)
        for r in fn:
            out[(comp, r)] = np.array([every[i][r] for i in range(len(galaxies))])
    return out


def rows_in(folder):
    for p in glob.glob(os.path.join(folder, "mixed_results_*.csv")) if folder else []:
        for r in csv.DictReader(open(p, newline=""), delimiter=";"):
            try:
                yield (int(r["comp"]), int(r["row"]), tuple(int(j) for j in r["global_idx"].split(","))), r
            except (TypeError, ValueError, AttributeError):
                continue


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--previous", default=None, help="folder with nested_global_local.py results, used as starting values")
    p.add_argument("--n-scan", type=int, default=100, help="random values looked at, per global parameter")
    p.add_argument("--n-starts", type=int, default=4, help="distinct solutions fitted in full")
    p.add_argument("--galaxy-file", default="galaxy_names.txt")
    p.add_argument("--data-file", default="ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt")
    p.add_argument("--data-dir", default=os.getcwd())
    p.add_argument("--run-name", default="mightee_fml")
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--no-all-local", action="store_true", help="do not read the all-local fits (tests)")
    p.add_argument("--physical", action="store_true", help="the density must be >= 0 and must not blow up at every "
                   "radius (0 < x < 1e30), not only on the data grid (same rule as positivity_check.py)")
    a = p.parse_args()
    fn_dir = resolve_fn_dir(a.fn_library_dir)
    galaxies = [l.strip() for l in open(a.galaxy_file) if l.strip()]
    cands = load_candidates(a.candidates, a.start, a.end)
    data = Data([MIGHTEELikelihood(data_file=a.data_file, name=g, run_name=f"mixed_{g}", data_dir=os.getcwd(),
                 use_physical_scale=True, fn_library_dir=fn_dir, fit_ml=True) for g in galaxies])
    allocal = {} if a.no_all_local else load_allocal(cands, galaxies, a, a.run_name)
    previous = {}
    if a.previous:
        for k, r in rows_in(a.previous):
            try:
                g, dl = [float(v) for v in r["global_values"].split(",")], float(r["DL_mixed"])
            except (TypeError, ValueError, AttributeError):
                continue
            if np.isfinite(dl) and np.all(np.isfinite(g)) and (k not in previous or dl < previous[k][0]):
                previous[k] = (dl, g)
        previous = {k: v[1] for k, v in previous.items()}
    done = {k for k, _ in rows_in(a.out_dir)}
    claims = os.path.join(a.out_dir, "claims")
    os.makedirs(claims, exist_ok=True)
    if rank == 0:
        print(f"{len(cands)} candidates ({len(done)} already done), {len(galaxies)} galaxies, {size} ranks, "
              f"{len(previous)} previous fits as starts", flush=True)
    aif, out = {}, os.path.join(a.out_dir, f"mixed_results_{os.uname().nodename}_{os.getpid()}_{int(time.time())}.csv")
    for c in cands:
        k = (c["comp"], c["row"], tuple(c["global_idx"]))
        if k in done:
            continue
        try:
            os.close(os.open(os.path.join(claims, f"{k[0]}_{k[1]}_{'-'.join(map(str, k[2]))}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if c["comp"] not in aif:
            aif[c["comp"]] = load_allfcn_and_aifeyn(fn_dir, c["comp"])[1]
        af = float(aif[c["comp"]][c["row"]])
        try:
            r = fit(c, data, allocal, previous, a)
        except Exception as err:          # one bad function must not kill the other ranks
            print(f"FAILED comp={k[0]} row={k[1]} {c['function']} global={list(k[2])}: {err!r}", flush=True)
            continue
        dl = r["negloglike_sum"] + r["codelen_local"] + r["codelen_global"] + af
        new = not os.path.exists(out)
        with open(out, "a", newline="") as f:
            w = csv.writer(f, delimiter=";")
            if new:
                w.writerow(FIELDS)
            w.writerow([k[0], k[1], c["function"], ",".join(map(str, k[2])), ",".join(f"{v:.17g}" for v in r["global_values"]),
                        f"{dl:.4f}", f"{c['DL_local']:.4f}", f"{c['DL_optimistic']:.4f}", f"{r['negloglike_sum']:.4f}",
                        f"{r['codelen_local']:.4f}", f"{r['codelen_global']:.4f}", f"{af:.4f}", r["evals"], r["converged"],
                        ",".join(map(str, r["floored"])), r["integral"], r["seconds"], r["starts"], f"{r['negloglike_fp']:.6f}"])
        print(f"comp={k[0]} row={k[1]} {c['function']} global={list(k[2])} -> g={[float(f'{v:.5g}') for v in r['global_values']]}  "
              f"DL_mixed={dl:.2f}  -logL={r['negloglike_sum']:.2f}  [{r['starts']}]  {r['seconds']}s", flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
