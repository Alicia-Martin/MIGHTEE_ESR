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

Physical density: f(x) >= 0, defined, and log f never rises by more than JUMP in one step of XG (2.3% in x), for every
x = r/rs in [1e-8, 1e30] (same rule as positivity_check.py). A step starting from an exact 0 is rounding, not a pole.
"""
import numpy as np
import jax.numpy as jnp

SEGS = ((-40, -37, 0.25), (-37, -8, 0.1), (-8, 0, 0.02))
HDATA = 0.02
RESOLVED = 1e-4
SMIN = 1e-6          # inner slope of 4 pi r^3 rho below which the mass diverges (rho slope -3 + 1e-6)
XG = np.logspace(-8, 30, 3801)
JUMP = 5.0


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
    diverges = pos & (s_in <= SMIN)
    inner = xp.where(pos & ~diverges, y0 / xp.where(s_in > SMIN, s_in, 1.0), 0.0)
    inner_out = xp.where(pos & (s_out > SMIN), y0 / xp.where(s_out > SMIN, s_out, 1.0), xp.inf)
    mass = m + (m - m2) / 15 + inner
    unresolved = (~finite | ((y0 > 0) & ~pos)
                  | xp.any(xp.abs(m2 - m) > RESOLVED * xp.abs(m + inner))
                  | (pos & ~diverges & (xp.abs(inner_out - inner) > RESOLVED * xp.abs(mass[0]))))
    return mass, diverges, unresolved


def enclosed_mass(f, W, W2, r):
    """M(<R_i), inf if the mass diverges or is not resolved (jax, used inside the fits)"""
    mass, diverges, unresolved = mass_terms(f, W, W2, r)
    return jnp.where(diverges | unresolved, jnp.inf, mass)


def physical(f):
    """f evaluated on XG: >= 0, defined and no pole / blow-up"""
    return (jnp.all(f >= 0) & ~jnp.any(jnp.isnan(f))
            & ~jnp.any((jnp.diff(jnp.log(f)) > JUMP) & (f[:-1] > 0)))
