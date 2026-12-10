#!/usr/bin/env python3
"""MCMC (emcee) for the HD 115523 binary model on the phase-binned TESS S37+S64 eclipses.
ellc convention: star 1 is the star eclipsed at the deeper eclipse. Free: rsum, k=r2/r1, J=S2/S1, incl, fc, fs, dphi, u1, u2 (shared quadratic LD, Gaussian priors)."""
import numpy as np, pandas as pd, json, ellc, emcee, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P0, T1 = 9.066125, 2458573.27661
D = pd.read_csv('fit_data.csv'); H = D[D.sector.isin([37, 64])]
ph = ((H.bjd - T1)/P0 + 0.25) % 1 - 0.25
bins = np.concatenate([np.arange(-0.03, 0.03, 0.0005), np.arange(0.61, 0.675, 0.0005)])
g = pd.DataFrame(dict(ph=ph, f=H.flux, i=np.digitize(ph, bins))).groupby('i').agg(ph=('ph', 'mean'), f=('f', 'mean'), n=('f', 'size'), s=('f', 'std'))
g = g[g.n >= 4]; pb, fb, eb = g.ph.values, g.f.values, np.maximum(g.s/np.sqrt(g.n), 1.5e-4).values
def lc(x, p, grid='sparse'):
    rsum, k, J, incl, fc, fs, dphi, u1, u2 = p
    return ellc.lc(x - dphi, radius_1=rsum/(1+k), radius_2=rsum*k/(1+k), sbratio=J, incl=incl, t_zero=0, period=1, f_c=fc, f_s=fs,
                   ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2], shape_1='sphere', shape_2='sphere', grid_1=grid, grid_2=grid, verbose=0)
LO = np.array([0.05, 0.3, 0.3, 80, 0.1, 0.1, -0.005, 0, 0]); HI = np.array([0.2, 3.0, 4.0, 90, 0.7, 0.8, 0.005, 1, 1])
def lnp(p):
    if np.any(p <= LO) or np.any(p >= HI) or p[4]**2+p[5]**2 > 0.8: return -np.inf
    try: m = lc(pb, p)
    except Exception: return -np.inf
    if not np.all(np.isfinite(m)): return -np.inf
    return -0.5*np.sum(((fb-m)/eb)**2) - 0.5*((p[7]-0.25)/0.10)**2 - 0.5*((p[8]-0.30)/0.10)**2
ks = pd.read_csv('fit_kscan.csv').sort_values('chi2').iloc[0]
p0 = np.array([ks.rsum, ks.k, ks.J, ks.incl, ks.fc, ks.fs, ks.dphi, 0.25, 0.30])
r = minimize(lambda p: -lnp(p), p0, method='Nelder-Mead', options=dict(maxiter=6000, xatol=1e-7, fatol=1e-4)); p0 = r.x
print('polished chi2', np.sum(((fb-lc(pb, p0))/eb)**2), 'N', len(pb), dict(zip('rsum k J incl fc fs dphi u1 u2'.split(), np.round(p0, 5))), flush=True)
nw, nd = 40, 9; rng = np.random.default_rng(3)
start = p0 + rng.normal(0, 1, (nw, nd))*np.array([2e-4, 0.02, 0.02, 0.02, 1e-3, 1e-3, 2e-6, 0.02, 0.02])
s = emcee.EnsembleSampler(nw, nd, lnp); s.run_mcmc(start, 9000, progress=False)
try: tau = s.get_autocorr_time(tol=0); print('autocorr', np.round(tau), flush=True)
except Exception as ex: print(ex)
ch = s.get_chain(discard=4000, thin=20, flat=True); np.save('mcmc_chain.npy', ch)
rsum, k, J, incl, fc, fs = ch[:, :6].T
der = dict(r_small=rsum/(1+k), r_large=rsum*k/(1+k), k=k, J=J, incl=incl, e=fc**2+fs**2, omega=np.degrees(np.arctan2(fs, fc)), ecosw=np.sqrt(fc**2+fs**2)*fc, esinw=np.sqrt(fc**2+fs**2)*fs, L_ratio=J*k**2, rsum=rsum, u1=ch[:, 7], u2=ch[:, 8])
out = {n: [float(np.percentile(v, q)) for q in (16, 50, 84)] for n, v in der.items()}
for n, (a, b, c) in out.items(): print(f"{n:9s} {b:.5f}  +{c-b:.5f} -{b-a:.5f}")
json.dump(out, open('mcmc_summary.json', 'w'), indent=1)
best = ch[np.argmax([lnp(p) for p in ch[::25]])*25]; m = lc(pb, best, 'default')
fig, axs = plt.subplots(2, 2, figsize=(12, 6), sharex='col', gridspec_kw=dict(height_ratios=[3, 1]))
for j, (lo, hi, name) in enumerate(((-0.02, 0.02, 'deeper eclipse (smaller star eclipsed)'), (0.622, 0.663, 'shallower eclipse (larger star eclipsed)'))):
    w = (pb > lo) & (pb < hi); xx = np.linspace(lo, hi, 600)
    axs[0, j].errorbar(pb[w], fb[w], eb[w], fmt='.', ms=3, color='k', lw=0.5); axs[0, j].plot(xx, lc(xx, best, 'default'), color='crimson', lw=1); axs[0, j].set_title(name)
    axs[1, j].errorbar(pb[w], 1e3*(fb[w]-m[w]), 1e3*eb[w], fmt='.', ms=3, color='k', lw=0.5); axs[1, j].axhline(0, color='crimson', lw=1); axs[1, j].set_xlabel('orbital phase')
axs[0, 0].set_ylabel('normalised flux'); axs[1, 0].set_ylabel('residual (ppt)'); plt.suptitle('HD 115523: TESS sectors 37+64, binned, with best-fit eccentric binary model'); plt.tight_layout(); plt.savefig('fit_model.png', dpi=90)
