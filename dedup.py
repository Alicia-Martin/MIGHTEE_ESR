"""Duplicate rule for the ranking tables, shared by every script that builds one.

Two rows are the same fit (the same function written differently, or padded with a no-op term at a higher
complexity) only if they give the same -logL in every galaxy. Checked with two numbers per row:
  negloglike  the -logL summed over galaxies                       -> must agree within NLL_TOL
  fp          the fingerprint sum_g w_g * (-logL_g), w_g in [1, 2]  -> must agree within FP_TOL
              fixed per galaxy (from its name)
Different functions with nearly the same summed -logL differ in how it is shared between galaxies, so their
fingerprints differ by ~ the per-galaxy differences (nats). Rows without a fingerprint (nan) are compared by the
summed -logL only. Of the duplicates, the row with the lowest DL is kept.
"""
import math
import zlib

NLL_TOL, FP_TOL = 0.01, 0.02


def galaxy_weight(name):
    """fixed weight in [1, 2) for one galaxy"""
    return 1.0 + (zlib.crc32(name.strip().encode()) % 1000003) / 1000003.0


def dedup(rows):
    """rows (dicts with DL, negloglike and optionally fp) -> the rows that are not duplicates, sorted by DL"""
    kept, bins = [], {}
    for r in sorted(rows, key=lambda r: r["DL"]):
        nll, fp = r["negloglike"], r.get("fp", math.nan)
        if not math.isfinite(nll):
            kept.append(r)
            continue
        b, dup = math.floor(nll / NLL_TOL), False
        for k in (q for bb in (b - 1, b, b + 1) for q in bins.get(bb, ())):
            kfp = k.get("fp", math.nan)
            if abs(k["negloglike"] - nll) < NLL_TOL and (
                    not (math.isfinite(fp) and math.isfinite(kfp)) or abs(kfp - fp) < FP_TOL):
                dup = True
                break
        if not dup:
            kept.append(r)
            bins.setdefault(b, []).append(r)
    return kept


def fp_of(row_fields, i):
    """fingerprint from column i of a table row, nan if absent"""
    try:
        return float(row_fields[i])
    except (IndexError, ValueError, TypeError):
        return math.nan
