import numpy as np
import pytest

from changebybreaks import (annual_composite, fit_breaks, fit_series, fit_stack, flag_changes,
                            relative_to_reference)


def _synthetic(seed=0, N=400):
    rng = np.random.default_rng(seed)
    t = np.arange(1984, 2016)
    Y = rng.normal(0, 0.03, (len(t), N))
    kk = rng.integers(1988, 2012, N)
    has = rng.random(N) < 0.5
    Y += np.where(t[:, None] >= kk, -0.12 + 0.005 * (t[:, None] - kk), 0) * has
    Y[rng.random(Y.shape) < 0.2] = np.nan
    Y[:, :5] = np.nan          # all missing
    Y[:20, 5] = np.nan         # too short
    return t, Y, kk, has


def test_vectorised_matches_reference():
    t, Y, _, _ = _synthetic()
    v = fit_breaks(t, Y)
    ref = np.array([fit_series(t, Y[:, j]) for j in range(Y.shape[1])], float)
    for i, k in enumerate(["break_year", "step", "recovery", "dbic"]):
        np.testing.assert_allclose(v[k], ref[:, i], atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("min_side", [2, 3, 5])
def test_min_side_matches_reference(min_side):
    t, Y, _, _ = _synthetic(seed=1, N=100)
    v = fit_breaks(t, Y, min_side=min_side)
    ref = np.array([fit_series(t, Y[:, j], min_side) for j in range(Y.shape[1])], float)
    np.testing.assert_allclose(v["break_year"], ref[:, 0], equal_nan=True)
    np.testing.assert_allclose(v["dbic"], ref[:, 3], atol=1e-8, equal_nan=True)


def test_recovers_clean_break():
    t = np.arange(2000, 2030, dtype=float)
    y = np.where(t >= 2012, -0.2 + 0.01 * (t - 2012), 0.0)
    y = y + np.random.default_rng(3).normal(0, 0.005, t.size)
    r = fit_breaks(t, y)
    assert r["break_year"] == 2012
    assert abs(r["step"] + 0.2) < 0.02
    assert abs(r["recovery"] - 0.01) < 0.003
    assert r["dbic"] > 10


def test_no_break_on_trend():
    t = np.arange(2000, 2030, dtype=float)
    rng = np.random.default_rng(4)
    d = np.array([fit_breaks(t, 0.003 * t + rng.normal(0, 0.02, t.size))["dbic"]
                  for _ in range(200)])
    assert np.mean(d > 10) < 0.05


def test_short_series_is_nan():
    r = fit_breaks(np.arange(7.0), np.arange(7.0))
    assert np.isnan(r["break_year"]) and np.isnan(r["dbic"])


def test_stack_shape_and_flag():
    t, Y, kk, has = _synthetic(seed=2, N=60)
    res = fit_stack(t, Y.reshape(len(t), 6, 10))
    assert res["dbic"].shape == (6, 10)
    m = flag_changes(res, dbic_min=10, step_min=0.05, sign=-1).ravel()
    assert m[has].mean() > m[~has].mean()


def test_annual_composite_and_relative():
    dates = np.array(["2001-06-01", "2001-07-01", "2001-01-15", "2002-08-01"], "datetime64[D]")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0], [5.0, np.nan]])
    A = annual_composite(X, dates, [2001, 2002, 2003], months=(5, 10))
    np.testing.assert_allclose(A, [[2.0, 3.0], [5.0, np.nan], [np.nan, np.nan]])
    R, ref = relative_to_reference(A)
    np.testing.assert_allclose(ref, [2.5, 5.0, np.nan])
    np.testing.assert_allclose(R[0], [-0.5, 0.5])


def test_annual_composite_wraps_year_end():
    dates = np.array(["2001-12-01", "2002-02-01", "2002-06-01"], "datetime64[D]")
    A = annual_composite(np.array([1.0, 3.0, 50.0]), dates, [2002], months=(11, 3))
    np.testing.assert_allclose(A, [2.0])
