"""
Single-break detection by BIC model comparison (dBIC).

For each series y(t) two models are compared:

  null : y = a + b t                                   (2 parameters)
  break: y = a                   for t <  k
         y = a + s + r (t - k)   for t >= k            (4 parameters, k counted as one)

k is scanned over every valid time step with >= min_side valid observations before it and
>= min_side valid observations from k on (inclusive). The k with the lowest break-model SSE is
the break time. dBIC = BIC_null - BIC_break; positive values favour a break
(> 10 is "very strong" on the Kass & Raftery 1995 scale; see the README for caveats).

`fit_breaks` is vectorised: the pre-break segment is a constant and the post-break segment
a line, so SSE for every candidate k of every series comes from cumulative sums.
`fit_series` is the plain per-series reference implementation (slow, easy to read); the
tests check that the two give identical results.
"""
from __future__ import annotations

import numpy as np

__all__ = ["bic", "fit_breaks", "fit_series"]


def bic(sse, n, p):
    """Gaussian BIC up to a constant: n log(SSE/n) + p log(n)."""
    return n * np.log(np.maximum(sse, 1e-12) / n) + p * np.log(n)


def _line_sse(n, sx, sy, sxx, sxy, syy):
    with np.errstate(invalid="ignore", divide="ignore"):
        cxx = sxx - sx * sx / n
        cxy = sxy - sx * sy / n
        cyy = syy - sy * sy / n
        slope = cxy / cxx
        sse = cyy - cxy * slope
        icpt = (sy - slope * sx) / n
    return sse, slope, icpt


def fit_breaks(t, Y, min_side: int = 3) -> dict:
    """Fit the null and single-break models to many series at once.

    Parameters
    ----------
    t : (T,) array of times (e.g. years), increasing.
    Y : (T,) or (T, N) array of values; NaN marks a missing observation.
    min_side : minimum number of valid observations on each side of the break
        (before k, and from k on inclusive). A series needs >= 2*min_side + 2 valid values.

    Returns
    -------
    dict of (N,) arrays (scalars if Y was 1-D):
        break_year : first time step after the change (k); NaN if no fit
        step       : s, jump at k (post-break intercept minus pre-break mean)
        recovery   : r, slope after the break (units per time step)
        a_pre      : pre-break mean
        trend      : slope b of the null model
        dbic       : BIC_null - BIC_break (positive favours a break)
        n          : number of valid observations
    """
    t = np.asarray(t, float)
    Y = np.asarray(Y, float)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    if Y.shape[0] != t.size:
        raise ValueError(f"Y has {Y.shape[0]} time steps but t has {t.size}")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")

    M = np.isfinite(Y)
    W = M.astype(float)
    Y0 = np.where(M, Y, 0.0)
    T = t[:, None]
    n = W.sum(0)

    # null model, x centred for numerical stability
    tc = T - t.mean()
    sse0, b0, _ = _line_sse(n, (W * tc).sum(0), Y0.sum(0), (W * tc ** 2).sum(0),
                            (Y0 * tc).sum(0), (Y0 ** 2).sum(0))

    def cs(a):
        return np.cumsum(a, 0)

    def rcs(a):
        return np.cumsum(a[::-1], 0)[::-1]

    # pre: strictly before k; post: from k on (inclusive)
    n_pre = cs(W) - W
    sy_pre = cs(Y0) - Y0
    syy_pre = cs(Y0 ** 2) - Y0 ** 2
    n_po, sy_po, syy_po = rcs(W), rcs(Y0), rcs(Y0 ** 2)
    st_po, stt_po, sty_po = rcs(W * T), rcs(W * T ** 2), rcs(Y0 * T)

    with np.errstate(invalid="ignore", divide="ignore"):
        a_pre = sy_pre / n_pre
        sse_pre = syy_pre - sy_pre * sy_pre / n_pre
        K = T  # post segment uses x = t - k
        sx = st_po - K * n_po
        sxx = stt_po - 2 * K * st_po + K ** 2 * n_po
        sxy = sty_po - K * sy_po
        sse_po, r, c = _line_sse(n_po, sx, sy_po, sxx, sxy, syy_po)
    sse1 = sse_pre + sse_po
    ok = M & (n_pre >= min_side) & (n_po >= min_side) & (n >= 2 * min_side + 2)
    sse1 = np.where(ok, sse1, np.inf)
    kbest = np.argmin(sse1, 0)
    cols = np.arange(Y.shape[1])
    has = np.isfinite(sse1[kbest, cols])
    out = {
        "break_year": np.where(has, t[kbest], np.nan),
        "step": np.where(has, c[kbest, cols] - a_pre[kbest, cols], np.nan),
        "recovery": np.where(has, r[kbest, cols], np.nan),
        "a_pre": np.where(has, a_pre[kbest, cols], np.nan),
        "trend": np.where(has, b0, np.nan),
        "n": n,
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        out["dbic"] = np.where(
            has, bic(sse0, n, 2) - bic(np.where(has, sse1[kbest, cols], 1.0), n, 4), np.nan)
    if squeeze:
        out = {k: v[0] for k, v in out.items()}
    return out


def fit_series(t, y, min_side: int = 3):
    """Reference implementation for one series. Returns (break_year, step, recovery, dbic)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(y)
    if n < 2 * min_side + 2:
        return (np.nan,) * 4
    X0 = np.column_stack([np.ones(n), t - t.mean()])
    sse0 = np.sum((y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]) ** 2)
    best = (np.inf, None, None)
    for k in t:
        post = (t >= k).astype(float)
        if post.sum() < min_side or (1 - post).sum() < min_side:
            continue
        X1 = np.column_stack([np.ones(n), post, post * (t - k)])
        beta = np.linalg.lstsq(X1, y, rcond=None)[0]
        sse = np.sum((y - X1 @ beta) ** 2)
        if sse < best[0]:
            best = (sse, k, beta)
    sse1, k, beta = best
    dbic = bic(sse0, n, 2) - bic(sse1, n, 4)
    return k, beta[1], beta[2], dbic
