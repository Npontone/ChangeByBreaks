# ChangeByBreaks

Per-pixel detection of a single abrupt change in annual image time series (e.g. Landsat NDVI),
by comparing a "trend only" model with a "step + recovery" model using BIC (ΔBIC).
For each pixel it returns whether there was a break, **when** it happened, **how big** the step was, and
the **recovery rate** afterwards. No prior knowledge of where or when changes happened is needed.

Pure NumPy and vectorised: about a million 40-year pixel series fit in seconds.

## Install

```bash
pip install git+https://github.com/Npontone/ChangeByBreaks.git
# or, from a clone:
pip install -e ".[test]"  &&  pytest
```

## Method

**1. Annual composite.** For pixel *p* and year *t*, A(p, t) = median of all clear observations
within a season window (e.g. May–October). Years with no clear observation stay missing (no
interpolation). → `annual_composite`

**2. Relative series.** R(p, t) = A(p, t) − median over reference pixels of A(·, t).
This removes variation that all pixels share: inter-annual weather and sensor transitions
(e.g. Landsat 5 → 7 → 8 offsets). The reference can be the whole scene or a mask of the
surrounding landscape. → `relative_to_reference`

**3. Two models per pixel**, fitted by OLS on the valid years:

| model | form | parameters |
|---|---|---|
| null | y = a + b·t | 2 |
| break | y = a for t < k;  y = a + s + r·(t − k) for t ≥ k | 4 (a, s, r, and k) |

The break year *k* is scanned over every valid year with at least `min_side` valid years before
it and at least `min_side` from *k* on. The *k* with the lowest SSE is kept. Then

  ΔBIC = BIC_null − BIC_break,  BIC = n·ln(SSE/n) + p·ln(n)

and positive ΔBIC favours the break model (> 10 is "very strong" on the Kass & Raftery 1995 scale).
→ `fit_breaks` / `fit_stack`

**4. Flag changes.** For example, ΔBIC > 10 and NDVI step ≤ −0.05. → `flag_changes`

Because the pre-break segment is a constant and the post-break segment a line, the SSE for every
candidate *k* of every pixel comes from cumulative sums, with no loop over pixels. `fit_series` is a
plain per-series implementation, and the tests check that both give identical results.

## Usage

```python
import numpy as np
from changebybreaks import annual_composite, relative_to_reference, fit_stack, flag_changes

# X: (n_obs, rows, cols) index values, NaN where cloud/shadow/snow/fill; dates: (n_obs,)
years = np.arange(1984, 2025)
A = annual_composite(X, dates, years, months=(5, 10))      # (n_years, rows, cols)
R, ref = relative_to_reference(A, ref_mask=None)            # or a boolean (rows, cols) mask
res = fit_stack(years, R, min_side=3)
changed = flag_changes(res, dbic_min=10, step_min=0.05, sign=-1)   # NDVI drops

res["break_year"]   # first year after the change
res["step"]         # s: jump at the break (index units)
res["recovery"]     # r: slope after the break (index units / year)
res["dbic"]         # evidence for the break model
```

With a GeoTIFF stack (needs `rasterio`):

```python
import rasterio
with rasterio.open("ndvi_stack.tif") as src:
    X = src.read().astype(float); prof = src.profile
X[X == prof["nodata"]] = np.nan
# ... steps above ...
prof.update(count=4, dtype="float32", nodata=np.nan)
with rasterio.open("breaks.tif", "w", **prof) as dst:
    for i, k in enumerate(["break_year", "step", "recovery", "dbic"], 1):
        dst.write(res[k].astype("float32"), i); dst.set_band_description(i, k)
```

`examples/demo_synthetic.py` runs end to end on simulated data.

## Parameters

| name | suggested | role |
|---|---|---|
| `months` | (5, 10) | season window for the annual composite (wraps the year end if first > last) |
| `min_side` | 3 | minimum valid years on each side of the break |
| `dbic_min` | 10 | evidence threshold |
| `step_min` | 0.05 | minimum step size (index units) |
| `sign` | −1 | direction of change to keep (−1 drops, +1 rises, 0 either) |

## Assumptions and limitations (please read)

1. **ΔBIC is a ranking, not a calibrated test.** BIC assumes independent residuals. Annual composites
   are usually positively autocorrelated, which inflates ΔBIC. Also, choosing the best *k* among many
   candidates helps the break model fit noise. Counting *k* as one parameter only partly corrects for this. A formal
   unknown-break-date test would use supF critical values (Andrews 1993) or a permutation test.
   **Thresholds should be calibrated on your own data**, e.g. against known-change and
   known-stable pixels.
2. **One break per pixel.** A pixel with two events (e.g. clearing and later restoration) gets one
   compromise *k*. To look for a second break, refit the segment after the first one.
3. **Linear recovery.** Real recovery often levels off, so *r* is an average and depends on where the
   window ends.
4. **Relative, not absolute.** A change that affects the whole reference area at once is removed in
   step 2. What you choose as the reference defines what "no change" means.
5. **Equal weighting of years.** A year composited from 2 scenes counts as much as one from 12.
6. **Sensor harmonisation matters.** For example, with Roy et al. (2016) ETM+/TM → OLI coefficients,
   the intercepts make dark water look vegetated before 2013. Mask water (e.g. NDVI < 0 in any
   year) before using it as a reference.
7. **Breaks often precede recorded dates.** The method dates when the index changed, which may be
   earlier than an administrative or survey date (e.g. vegetation clearing before an official
   "opening" year).

## Related methods

A simplified single-break relative of BFAST (Verbesselt et al. 2010), LandTrendr (Kennedy et al.
2010) and CCDC (Zhu & Woodcock 2014). It differs from them in removing the reference-wide signal first and
in choosing between models by BIC.

## References

- Andrews (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica* 61, 821–856.
- Kass & Raftery (1995). Bayes factors. *JASA* 90, 773–795.
- Kennedy, Yang & Cohen (2010). LandTrendr. *Remote Sens. Environ.* 114, 2897–2910.
- Roy et al. (2016). Landsat-7 to Landsat-8 reflectance and NDVI continuity. *Remote Sens. Environ.* 185, 57–70.
- Schwarz (1978). Estimating the dimension of a model. *Ann. Stat.* 6, 461–464.
- Verbesselt et al. (2010). Detecting trend and seasonal changes in satellite image time series. *Remote Sens. Environ.* 114, 106–115.
- Zhu & Woodcock (2014). Continuous change detection and classification (CCDC). *Remote Sens. Environ.* 144, 152–171.

## Author

Nicholas Pontone. If you use this, please get in touch about citation.
