"""Synthetic demo: 50x50 pixel stack, a disturbed block with a step drop and slow recovery.

Run:  python examples/demo_synthetic.py
"""
import numpy as np

from changebybreaks import fit_stack, flag_changes, relative_to_reference

rng = np.random.default_rng(42)
years = np.arange(1985, 2021)
T, H, W = len(years), 50, 50

# shared year-to-year signal (weather, sensor changes) + pixel noise
shared = rng.normal(0, 0.04, T)[:, None, None]
A = 0.7 + shared + rng.normal(0, 0.02, (T, H, W))

# disturbed block: NDVI drops by 0.25 in 2003, recovers 0.008/yr
t = years[:, None, None]
block = np.zeros((H, W), bool)
block[15:30, 20:40] = True
A += np.where((t >= 2003) & block, -0.25 + 0.008 * (t - 2003), 0)

A[rng.random(A.shape) < 0.1] = np.nan       # missing years (clouds)

R, ref = relative_to_reference(A)            # here: all pixels as reference
res = fit_stack(years, R)
changed = flag_changes(res, dbic_min=10, step_min=0.05, sign=-1)

print(f"flagged inside block : {changed[block].mean():.0%}")
print(f"flagged outside block: {changed[~block].mean():.1%}")
print(f"median break year    : {np.nanmedian(res['break_year'][changed & block]):.0f}")
print(f"median step          : {np.nanmedian(res['step'][changed & block]):.3f}")
print(f"median recovery/yr   : {np.nanmedian(res['recovery'][changed & block]):.4f}")
