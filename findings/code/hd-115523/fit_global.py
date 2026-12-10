#!/usr/bin/env python3
"""Global search (differential evolution) for the HD 115523 binary model on phase-binned TESS S37+S64 eclipse windows,
then a least-squares polish on all unbinned points. Radius ratio k is scanned on a grid to expose the k degeneracy."""
import numpy as np, pandas as pd, json, ellc, time, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import differential_evolution, least_squares
P0, T1 = 9.066125, 2458573.27661
D = pd.read_csv('fit_data.csv'); H = D[D.sector.isin([37, 64])]
ph = ((H.bjd - T1)/P0 + 0.25) % 1 - 0.25
bins = np.concatenate([np.arange(-0.03, 0.03, 0.0005), np.arange(0.61, 0.675, 0.0005)])
idx = np.digitize(ph, bins); g = pd.DataFrame(dict(ph=ph, f=H.flux, i=idx)).groupby('i').agg(ph=('ph', 'mean'), f=('f', 'mean'), n=('f', 'size'), s=('f', 'std'))
g = g[g.n >= 4]; g['e'] = np.maximum(g.s/np.sqrt(g.n), 1.5e-4); pb, fb, eb = g.ph.values, g.f.values, g.e.values
print('binned points', len(g), 'median err', np.median(eb))
def lc(ph_, rsum, k, J, incl, fc, fs, dphi, u1, u2, grid='sparse'):
    return ellc.lc(ph_ - dphi, radius_1=rsum/(1+k), radius_2=rsum*k/(1+k), sbratio=J, incl=incl, t_zero=0, period=1, f_c=fc, f_s=fs,
                   ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2], shape_1='sphere', shape_2='sphere', grid_1=grid, grid_2=grid, verbose=0)
t0 = time.time(); lc(pb, 0.1, 1, 0.9, 87, 0.39, 0.41, 0, 0.25, 0.3); print('model ms', 1e3*(time.time()-t0))
U = (0.25, 0.30)   # fixed quadratic limb darkening, F dwarf in the TESS band (approximate; freed in the polish)
def chi(p, k):
    m = lc(pb, p[0], k, p[1], p[2], p[3], p[4], p[5], *U)
    return 1e12 if not np.all(np.isfinite(m)) else float(np.sum(((fb-m)/eb)**2))
rows = []
for k in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.9):
    r = differential_evolution(chi, [(0.06, 0.16), (0.4, 2.5), (84, 90), (0.25, 0.5), (0.25, 0.55), (-0.003, 0.003)], args=(k,), seed=1, tol=1e-7, maxiter=250, popsize=18, polish=True)
    rows.append(dict(k=k, chi2=r.fun, chi2_red=r.fun/(len(pb)-7), rsum=r.x[0], J=r.x[1], incl=r.x[2], fc=r.x[3], fs=r.x[4], dphi=r.x[5], e=r.x[3]**2+r.x[4]**2, omega=np.degrees(np.arctan2(r.x[4], r.x[3])), L2_L1=r.x[1]*k**2))
    print({a: round(float(b), 5) for a, b in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv('fit_kscan.csv', index=False)
