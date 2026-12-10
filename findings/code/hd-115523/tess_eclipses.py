#!/usr/bin/env python3
"""Measure each TESS eclipse of HD 115523: mid-time, depth, width; fit linear ephemerides for primary and secondary."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.concat([pd.read_csv(f"tess/s{s}.csv") for s in (10, 37, 64)]).sort_values('bjd').reset_index(drop=True)
def model(t, t0, D, w, p, c0, c1):  # symmetric generalised-Gaussian dip on a linear baseline
    return (c0 + c1*(t-t0)) * (1 - D*np.exp(-(np.abs(t-t0)/w)**p))
low = d[d.flux < 0.97]; grp = (low.bjd.diff() > 0.5).cumsum(); rows = []
for _, g in low.groupby(grp):
    tc = g.bjd.iloc[g.flux.values.argmin()]; w = d[(d.bjd > tc-0.45) & (d.bjd < tc+0.45)]
    cover = (w.bjd.min() < tc-0.2) and (w.bjd.max() > tc+0.2) and w.bjd.diff().max() < 0.06
    try:
        p, cov = curve_fit(model, w.bjd.values, w.flux.values, p0=[tc, 0.17, 0.08, 2.5, 1, 0], maxfev=20000); e = np.sqrt(np.diag(cov))
    except Exception: continue
    res = w.flux.values - model(w.bjd.values, *p)
    fwhm = 2*p[2]*np.log(2)**(1/p[3])
    rows.append(dict(sector=int(w.sector.iloc[0]), t0=p[0], t0_err=e[0], depth=p[1], depth_err=e[1], fwhm_h=24*fwhm, shape_p=p[3], rms=res.std(), complete=cover, n=len(w)))
E = pd.DataFrame(rows); E['kind'] = np.where(E.depth > E.depth.median(), 'primary', 'secondary')
out = {}
for k, g in E[E.complete].groupby('kind'):
    P0 = 9.0661; n = np.round((g.t0 - g.t0.iloc[0])/P0); A = np.vstack([np.ones_like(n), n]).T
    W = 1/np.maximum(g.t0_err.values, 2e-5)**2
    cov = np.linalg.inv(A.T @ (A*W[:, None])); T0, P = cov @ A.T @ (W*g.t0.values)
    oc = g.t0.values - (T0 + P*n); chi = np.sum(W*oc**2)/max(1, len(n)-2); sc = np.sqrt(max(chi, 1))
    out[k] = (T0, P, np.sqrt(cov[0, 0])*sc, np.sqrt(cov[1, 1])*sc)
    E.loc[g.index, 'epoch'] = n; E.loc[g.index, 'oc_min'] = oc*1440
    print(f"{k}: T0 = {T0:.5f} ± {np.sqrt(cov[0,0])*sc:.5f}, P = {P:.6f} ± {np.sqrt(cov[1,1])*sc:.6f} d, n = {len(n)}, O-C rms = {oc.std()*1440:.2f} min, depth = {g.depth.mean():.4f}, FWHM = {g.fwhm_h.mean():.2f} h")
pd.set_option('display.width', 200); print(E.round(5).to_string()); E.to_csv('tess_eclipse_times.csv', index=False)
(T1, P1, _, _), (T2, P2, _, _) = out['primary'], out['secondary']; P = P1
phi = ((T2 - T1)/P) % 1; print(f"secondary phase = {phi:.5f}")
d1, d2 = E[E.complete & (E.kind == 'primary')].fwhm_h.mean(), E[E.complete & (E.kind == 'secondary')].fwhm_h.mean()
ecw = np.pi/2*(phi-0.5); esw = (d2-d1)/(d2+d1); print(f"e cos w ≈ {ecw:.4f}  (first-order), e sin w ≈ {esw:.3f} (from width ratio {d2/d1:.3f}), e ≈ {np.hypot(ecw, esw):.3f}, w ≈ {np.degrees(np.arctan2(esw, ecw))%360:.0f} deg")
print(f"P_primary - P_secondary = {(P1-P2)*86400:.1f} ± {np.hypot(out['primary'][3], out['secondary'][3])*86400:.1f} s")
# folded plot
ph = ((d.bjd - T1)/P + 0.25) % 1 - 0.25
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[2, 1, 1]))
for s, c in ((10, 'tab:orange'), (37, 'tab:green'), (64, 'k')):
    m = d.sector == s
    for ax in axs: ax.plot(ph[m], d.flux[m], '.', ms=2 if s != 64 else 1, color=c, label=f"S{s}")
axs[0].set_xlabel(f"orbital phase (P = {P:.5f} d)"); axs[0].set_ylabel('normalised flux'); axs[0].legend(markerscale=4); axs[0].set_title('HD 115523, TESS sectors 10, 37, 64')
axs[1].set_xlim(-0.025, 0.025); axs[1].set_title(f"primary, depth {E[E.kind=='primary'].depth.mean()*100:.1f}%")
axs[2].set_xlim(phi-0.025, phi+0.025); axs[2].set_title(f"secondary at phase {phi:.4f}, depth {E[E.kind=='secondary'].depth.mean()*100:.1f}%")
plt.tight_layout(); plt.savefig('tess_folded.png', dpi=90)
