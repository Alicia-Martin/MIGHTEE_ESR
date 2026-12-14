"""Enclosed mass and physical-density rule, shared by the per-galaxy fitter (dm_likelihood.py), the re-fit code
(nested_global_local_restarts.py) and the checks (mass_integral_check.py), so that all compute the same thing.

Enclosed mass M(<R) = int 4 pi r^3 rho d(ln r):
- Simpson in ln r on a log grid from 1e-40 r_1 (r_1 = first data radius) to each data radius. Segments (lower, upper
  limit in log10(r / r_1), largest step in ln r): [-40, -37] (the "tail", used to measure the inner slope), [-37, -8],
  then fine up to r_1 and between the data radii. Richardson extrapolation from all points and every other point,
  m + (m - m2) / 15.
- Below 1e-40 r_1 the integrand 4 pi r^3 rho is taken as the power law r^s fitted to the tail, which adds
  y(r_0) / s analytically (r_0 = 1e-40 r_1). s is measured on the inner and the outer half of the tail; for
  rho ~ r^-g, s = 3 - g.
- The mass diverges (fit rejected) only if s <= SMIN, i.e. the inner slope of rho is -3 or steeper.
- Not resolved (fit rejected): all points and every other point differ by > RESOLVED (relative), or the two tail
  slopes give inner masses differing by > RESOLVED of M(r_1) (the tail is not a power law), or the integrand is not
  finite on the grid.

Physical density: f(x) >= 0, defined and no pole for every x = r/rs in [1e-8, 1e30] (same rule as positivity_check.py).
Inside the fits (cheap, every likelihood call): a pole is log f at a grid point more than JUMP above both neighbours,
or f overflowing to +inf. Steep monotonic rises and one-sided cliffs are allowed; exact-0 values are rounding.
The careful check for the final tables (positivity_check.py) adds refined_pole: log f growing by more than JUMP
inside the bracket of one of the sharpest grid local maxima (golden-section search), for poles between grid points.
"""
import numpy as np
import jax
import jax.numpy as jnp

SEGS = ((-40, -37, 0.25), (-37, -8, 0.1), (-8, 0, 0.02))
HDATA = 0.02
RESOLVED = 1e-4
SMIN = 1e-6          # inner slope of 4 pi r^3 rho below which the mass diverges (rho slope -3 + 1e-6)
XG = np.logspace(-8, 30, 3801)
JUMP = 5.0
REFINE_K = 16       # grid local maxima refined per check
REFINE_ITER = 60    # golden-section steps (bracket shrinks to 0.618^60 ~ 3e-13 of 2 grid steps)
GOLD = (np.sqrt(5) - 1) / 2


def _npoints(a, b, h):
    """points of a segment [a, b] (ln r) with step <= h: 4k + 1, so that every other point is also Simpson"""
    return 4 * max(1, int(np.ceil((b - a) / h / 4))) + 1


NT = _npoints(0.0, (SEGS[0][1] - SEGS[0][0]) * np.log(10), SEGS[0][2])   # points in the tail (first in the grid)
IM = (NT - 1) // 2                                                          # middle point of the tail


def simpson(a, b, n, step=1):
    """Simpson weights on n points uniform in [a, b], using every step-th point (n - 1 divisible by 2 step)"""
    w = np.zeros(n)
    w[::step] = 2
    w[step:-1:2 * step] = 4
    w[0] = w[-1] = 1
    return w * (b - a) / (n - 1) * step / 3


def mass_grid(R):
    """grid r (kpc); W, W2 (M x N): M(R_i) - M(r_0) = W_i . (4 pi r^3 rho(r)) with all / every other point; tail
    weights (Simpson over [r_0, 1e-37 r_1], not used by enclosed_mass)"""
    l1, ln10 = np.log(R[0]), np.log(10)
    lims = [(l1 + a * ln10, l1 + b * ln10, h) for a, b, h in SEGS]
    lims += [(np.log(R[i]), np.log(R[i + 1]), HDATA) for i in range(len(R) - 1)]
    ns = [_npoints(a, b, h) for a, b, h in lims]
    assert ns[0] == NT
    u = np.concatenate([np.linspace(a, b, n) for (a, b, _), n in zip(lims, ns)])
    out = []
    for step in (1, 2):
        W, row, j = np.zeros((len(R), len(u))), np.zeros(len(u)), 0
        for k, ((a, b, _), n) in enumerate(zip(lims, ns)):
            row[j:j + n] += simpson(a, b, n, step)
            j += n
            if k >= len(SEGS) - 1:
                W[k - len(SEGS) + 1] = row
        out.append(W)
    tail = np.zeros(len(u))
    tail[:ns[0]] = simpson(*lims[0][:2], ns[0])
    return np.exp(u), out[0], out[1], tail


def mass_terms(f, W, W2, r, xp=jnp):
    """(M(<R_i) for rho = f on the grid r (from mass_grid, possibly rescaled), diverges, not resolved).
    xp = jnp (inside fits) or np (checks)."""
    y = 4 * np.pi * r**3 * f                     # integrand in ln r
    finite = xp.all(xp.isfinite(y))
    ys = xp.where(xp.isfinite(y), y, 0.0)
    m, m2 = W @ ys, W2 @ ys
    # inner tail below r_0: y = y0 (r / r_0)^s  ->  int_{-inf}^{ln r_0} y d(ln r) = y0 / s
    y0, y1, y2 = ys[0], ys[IM], ys[NT - 1]
    lr = xp.log(r)
    pos = (y0 > 0) & (y1 > 0) & (y2 > 0)
    lg = lambda v: xp.log(xp.where(v > 0, v, 1.0))
    s_in = xp.where(pos, (lg(y1) - lg(y0)) / (lr[IM] - lr[0]), 1.0)
    s_out = xp.where(pos, (lg(y2) - lg(y1)) / (lr[NT - 1] - lr[IM]), 1.0)
    if xp is jnp:   # no derivative through the tail slopes: y0 can be ~1e-160, d2 log y0 is then 0/0 (nan Hessian)
        s_in, s_out = jax.lax.stop_gradient(s_in), jax.lax.stop_gradient(s_out)
    diverges = pos & (s_in <= SMIN)
    inner = xp.where(pos & ~diverges, y0 / xp.where(s_in > SMIN, s_in, 1.0), 0.0)
    inner_out = xp.where(pos & (s_out > SMIN), y0 / xp.where(s_out > SMIN, s_out, 1.0), xp.inf)
    mass = m + (m - m2) / 15 + inner
    unresolved = (~finite | ((y0 > 0) & ~pos)
                  | xp.any(xp.abs(m2 - m) > RESOLVED * xp.abs(m + inner))
                  | (pos & ~diverges & (xp.abs(inner_out - inner) > RESOLVED * xp.abs(mass[0]))))
    err = xp.max(xp.abs(m2 - m) / xp.where(mass != 0, xp.abs(mass), 1.0))   # relative error estimate
    return mass, diverges, unresolved, err


def mass_terms_either(f, f_alt, W, W2, r, xp=jnp):
    """mass_terms for the function as written (f), or for the combined form f_alt (sympy.together, same function)
    if the written form is not resolved and the combined one is: rounding (e.g. -1/(x + 1) + 1/x at x ~ 1e15) can
    spoil one form. Arrays (checks, numpy). Returns (mass, diverges, unresolved)."""
    m1, d1, u1, _ = mass_terms(f, W, W2, r, xp)
    if f_alt is None:
        return m1, d1, u1
    m2, d2, u2, _ = mass_terms(f_alt, W, W2, r, xp)
    use2 = u1 & ~u2
    return xp.where(use2, m2, m1), xp.where(use2, d2, d1), u1 & u2


def enclosed_mass(fn, W, W2, r, fn_alt=None):
    """M(<R_i), inf if the mass diverges or is not resolved (jax, inside the fits). fn(r) gives the density on the
    grid; fn_alt (combined form) is evaluated only if the written form is not resolved (lax.cond: the unused form is
    neither computed nor differentiated, so its overflow cannot make the Hessian nan)."""
    def one(form):
        f = jnp.broadcast_to(jnp.asarray(form(r), dtype=jnp.float64), r.shape)
        mass, diverges, unresolved, _ = mass_terms(f, W, W2, r)
        return mass, diverges, unresolved

    mass, diverges, unresolved = one(fn)
    if fn_alt is None:
        return jnp.where(diverges | unresolved, jnp.inf, mass)
    bad = lambda m, d, u: jnp.where(d | u, jnp.inf, m)
    return jax.lax.cond(unresolved, lambda: bad(*one(fn_alt)), lambda: bad(mass, diverges, unresolved))


def _logpos(v, xp):
    """log f, -inf where f <= 0"""
    return xp.where(v > 0, xp.log(xp.where(v > 0, v, 1.0)), -xp.inf)


def spikes(f, xp=jnp):
    """Pole sitting on a grid point: log f there exceeds BOTH direct neighbours by > JUMP (exact-0 neighbours are
    rounding and ignored; a one-sided cliff is not a pole), or f overflowing to +inf after a finite positive value.
    Boolean array on XG."""
    lf = _logpos(f, xp)
    pad = xp.full(1, xp.inf)
    left = xp.concatenate([pad, lf[:-1]])
    right = xp.concatenate([lf[1:], pad])
    left = xp.where(xp.isneginf(left), xp.inf, left)
    right = xp.where(xp.isneginf(right), xp.inf, right)
    bad = xp.isfinite(lf) & (lf - xp.maximum(left, right) > JUMP)
    to_inf = xp.concatenate([xp.zeros(1, bool), xp.isposinf(f[1:]) & xp.isfinite(f[:-1]) & (f[:-1] > 0)])
    return bad | to_inf


def refined_pole(f, fn, xp=jnp):
    """Pole between grid points: the REFINE_K grid local maxima of log f with the sharpest drop to a neighbour
    (smooth maxima have almost none) are refined by REFINE_ITER golden-section steps in ln x on [x_(i-1), x_(i+1)];
    a pole if log f grows by > JUMP above the grid value or becomes nan / +inf there. Negative values met while
    refining are treated as rounding. f = fn(XG); fn(x) evaluates the density at any x. Fixed shapes (jit-safe)."""
    lf = _logpos(f, xp)
    a0, b0, c0 = lf[:-2], lf[1:-1], lf[2:]
    ismax = xp.isfinite(b0) & (b0 >= a0) & (b0 >= c0)
    drop = xp.where(ismax, b0 - xp.minimum(xp.where(xp.isneginf(a0), b0, a0), xp.where(xp.isneginf(c0), b0, c0)), -1.0)
    k = min(REFINE_K, len(drop))
    idx = xp.argsort(-drop)[:k]
    use = drop[idx] > 0
    lx = xp.log(xp.asarray(XG))
    a, b, top = lx[idx], lx[idx + 2], b0[idx]

    def val(u):
        v = xp.broadcast_to(xp.asarray(fn(xp.exp(u)), float), u.shape)
        return xp.where(xp.isnan(v), xp.inf, _logpos(v, xp))

    c, d = b - GOLD * (b - a), a + GOLD * (b - a)
    fc, fd = val(c), val(d)
    best = xp.maximum(top, xp.maximum(fc, fd))

    def step(_, st):
        a, b, c, d, fc, fd, best = st
        left = fc > fd
        b, a = xp.where(left, d, b), xp.where(left, a, c)
        c, d = b - GOLD * (b - a), a + GOLD * (b - a)
        fc, fd = val(c), val(d)
        return a, b, c, d, fc, fd, xp.maximum(best, xp.maximum(fc, fd))

    st = (a, b, c, d, fc, fd, best)
    if xp is jnp:   # a compiled loop: unrolling 60 steps made the jitted graphs large and slow to compile
        st = jax.lax.fori_loop(0, REFINE_ITER, step, st)
    else:
        for i in range(REFINE_ITER):
            st = step(i, st)
    best = st[6]
    return xp.any(use & (~xp.isfinite(best) | (best - top > JUMP)))


def physical(f, fn=None, xp=jnp):
    """f = fn(XG): >= 0, defined and no pole (on a grid point, by overflow, or, if fn is given, between grid points)"""
    ok = xp.all(f >= 0) & ~xp.any(xp.isnan(f)) & ~xp.any(spikes(f, xp))
    if fn is not None:
        ok = ok & ~refined_pole(f, fn, xp)
    return ok
