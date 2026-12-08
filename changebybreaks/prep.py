"""
Preparing image time series for `fit_breaks`, and turning fits into a change mask.

Typical workflow for an image stack of one index (e.g. Landsat NDVI):

    A = annual_composite(X, dates, years, months=(5, 10))   # (n_years, rows, cols)
    R = relative_to_reference(A, ref_mask)                  # remove signal shared by all pixels
    res = fit_stack(years, R)                               # dict of (rows, cols) arrays
    changed = flag_changes(res, dbic_min=10, step_min=0.05, sign=-1)
"""
from __future__ import annotations

import warnings

import numpy as np

from .breakfit import fit_breaks

__all__ = ["annual_composite", "relative_to_reference", "fit_stack", "flag_changes"]


def annual_composite(X, dates, years, months=(5, 10), stat="median"):
    """Per-pixel annual value from all observations within a month window.

    X      : (n_obs, ...) array, NaN = missing (cloud, fill...). Mask before calling.
    dates  : length n_obs sequence of dates (anything numpy.datetime64 accepts).
    years  : years to composite.
    months : inclusive (first, last) month; first > last wraps the year end, e.g. (11, 3)
             assigns Nov-Dec of year y-1 and Jan-Mar of year y to year y.
    stat   : "median" or "mean".
    A year with no valid observation stays NaN (never interpolated).
    """
    X = np.asarray(X, float)
    d = np.asarray(dates, dtype="datetime64[D]")
    if d.size != X.shape[0]:
        raise ValueError("dates and the first axis of X differ in length")
    yr = d.astype("datetime64[Y]").astype(int) + 1970
    mo = d.astype("datetime64[M]").astype(int) % 12 + 1
    m0, m1 = months
    if m0 <= m1:
        in_win, comp_yr = (mo >= m0) & (mo <= m1), yr
    else:
        in_win = (mo >= m0) | (mo <= m1)
        comp_yr = np.where(mo >= m0, yr + 1, yr)
    f = {"median": np.nanmedian, "mean": np.nanmean}[stat]
    years = np.asarray(years)
    A = np.full((len(years),) + X.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, y in enumerate(years):
            sel = in_win & (comp_yr == y)
            if sel.any():
                A[i] = f(X[sel], axis=0)
    return A


def relative_to_reference(A, ref_mask=None, min_ref=1):
    """Subtract, for each time step, the median over reference pixels.

    A        : (T, ...) array.
    ref_mask : boolean array of shape A.shape[1:], True for reference pixels
               (e.g. the surrounding landscape). None = use every pixel.
    min_ref  : time steps with fewer valid reference pixels than this become NaN.
    Returns (R, ref) where R = A - ref and ref is the (T,) reference median.
    """
    A = np.asarray(A, float)
    flat = A.reshape(A.shape[0], -1)
    if ref_mask is not None:
        flat = flat[:, np.asarray(ref_mask, bool).ravel()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(flat, axis=1)
    ref[np.isfinite(flat).sum(1) < min_ref] = np.nan
    return A - ref.reshape((-1,) + (1,) * (A.ndim - 1)), ref


def fit_stack(t, A, min_side=3, chunk=200_000):
    """Run fit_breaks on a (T, rows, cols) or (T, N) stack; returns arrays of shape A.shape[1:]."""
    A = np.asarray(A, float)
    shp = A.shape[1:]
    flat = A.reshape(A.shape[0], -1)
    parts = [fit_breaks(t, flat[:, i:i + chunk], min_side=min_side)
             for i in range(0, flat.shape[1], chunk)]
    return {k: np.concatenate([p[k] for p in parts]).reshape(shp) for k in parts[0]}


def flag_changes(res, dbic_min=10.0, step_min=0.0, sign=-1):
    """Boolean change mask: dbic > dbic_min and a step of at least step_min in direction sign.

    sign = -1 keeps drops (e.g. NDVI loss), +1 keeps rises, 0 ignores the direction
    (|step| >= step_min).
    """
    dbic, step = np.asarray(res["dbic"]), np.asarray(res["step"])
    with np.errstate(invalid="ignore"):
        if sign == 0:
            big = np.abs(step) >= step_min
        else:
            big = sign * step >= step_min
        return (dbic > dbic_min) & big
