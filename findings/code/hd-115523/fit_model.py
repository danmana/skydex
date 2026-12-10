#!/usr/bin/env python3
"""Fit an eccentric detached-binary model (ellc, spherical stars) to the TESS eclipses of HD 115523.
Stage 1: least squares from several starting points. Writes fit_best.json and fit_data.csv."""
import numpy as np, pandas as pd, json, ellc, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import least_squares
P0, T1, PH2 = 9.066125, 2458573.27661, 0.64245
d = pd.concat([pd.read_csv(f"tess/s{s}.csv") for s in (10, 37, 64)]).sort_values('bjd').reset_index(drop=True)
texp = {10: 1800/86400, 37: 600/86400, 64: 120/86400}
# keep +-0.32 d around every eclipse, normalise each window with a straight line through its out-of-eclipse points
parts = []
for k, off in (('p', 0.0), ('s', PH2)):
    n = np.round((d.bjd - T1 - off*P0)/P0); dt = d.bjd - (T1 + off*P0 + n*P0)
    for nn in np.unique(n[np.abs(dt) < 0.32]):
        w = d[(n == nn) & (np.abs(dt) < 0.32)].copy(); x = dt[w.index].values; w = w.reset_index(drop=True)
        oot = np.abs(x) > 0.16
        if oot.sum() < 6 or (x.min() > -0.12) or (x.max() < 0.12): continue
        c = np.polyfit(x[oot], w.flux[oot], 1); w['flux'] = w.flux/np.polyval(c, x); w['win'] = f"{k}{int(nn)}"
        w['err'] = np.std(w.flux[oot]); parts.append(w)
D = pd.concat(parts); D['texp'] = D.sector.map(texp); D['nint'] = D.sector.map({10: 9, 37: 5, 64: 1})
D.to_csv('fit_data.csv', index=False); print('points', len(D), 'windows', D.win.nunique(), D.groupby('sector').size().to_dict())
t, f, e = D.bjd.values, D.flux.values, D.err.values
def model(p, t=t, texp=D.texp.values, nint=D.nint.values):
    rsum, k, J, incl, fc, fs, t0, per, u1, u2 = p
    r1 = rsum/(1+k); r2 = rsum*k/(1+k)
    return ellc.lc(t, radius_1=r1, radius_2=r2, sbratio=J, incl=incl, t_zero=t0, period=per, f_c=fc, f_s=fs, ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2],
                   t_exp=texp, n_int=nint, shape_1='sphere', shape_2='sphere', grid_1='default', grid_2='default', verbose=0)
def resid(p):
    m = model(p)
    if not np.all(np.isfinite(m)): return np.full(len(t)+2, 1e3)
    return np.concatenate([(f-m)/e, [(p[8]-0.25)/0.10, (p[9]-0.30)/0.10]])   # loose limb-darkening priors (F dwarf, TESS band)
lo = [0.02, 0.3, 0.3, 80, -0.9, -0.9, T1-0.05, P0-0.001, 0.0, 0.0]; hi = [0.4, 3.0, 3.0, 90, 0.9, 0.9, T1+0.05, P0+0.001, 0.8, 0.8]
best = None
for k0 in (0.7, 1.0, 1.4):
    for sgn in (1, -1):
        for fs0 in (0.37, -0.37):
            p0 = [0.12, k0, 0.9, 87.5, sgn*0.41, fs0, T1, P0, 0.25, 0.30]
            try: r = least_squares(resid, p0, bounds=(lo, hi), x_scale=[0.01, 0.1, 0.1, 0.5, 0.05, 0.05, 1e-3, 1e-5, 0.1, 0.1])
            except Exception as ex: print('fail', ex); continue
            chi = np.sum(r.fun[:-2]**2); print(f"start k={k0} fc={sgn*0.41:+.2f} fs={fs0:+.2f} -> chi2/N={chi/len(t):.3f}  " + ' '.join(f"{v:.5f}" for v in r.x[:6]), flush=True)
            if best is None or chi < best[0]: best = (chi, r.x)
chi, p = best; names = ['rsum', 'k', 'J', 'incl', 'fc', 'fs', 't0', 'period', 'u1', 'u2']
e_ = p[4]**2 + p[5]**2; w_ = np.degrees(np.arctan2(p[5], p[4])) % 360
print('BEST chi2/N', chi/len(t)); print({n: round(float(v), 6) for n, v in zip(names, p)}); print('e', round(e_, 4), 'omega', round(w_, 1), 'r1', p[0]/(1+p[1]), 'r2', p[0]*p[1]/(1+p[1]), 'L2/L1', p[2]*p[1]**2)
json.dump(dict(zip(names, map(float, p))), open('fit_best.json', 'w'), indent=1)
