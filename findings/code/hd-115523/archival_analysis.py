#!/usr/bin/env python3
"""ASAS-3 (2000-2009) and SuperWASP (2006-2008) for HD 115523: V-band depths, eclipse timings, long-baseline period, apsidal-motion test.
Timings are template fits: the TESS model eclipse shape, with free depth scale, zero point and time shift."""
import numpy as np, pandas as pd, ellc, io, re, json, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P, T1, PH2 = 9.066125, 2458573.27661, 0.64232       # TESS ephemeris (BJD_TDB), model secondary phase
ch = np.load('mcmc_chain.npy'); rsum, k, J, incl, fc, fs, dphi, u1, u2 = np.median(ch, axis=0)
xx = np.linspace(-0.06, 0.94, 100001)
mm = -2.5*np.log10(ellc.lc(xx - dphi, radius_1=rsum/(1+k), radius_2=rsum*k/(1+k), sbratio=J, incl=incl, t_zero=0, period=1, f_c=fc, f_s=fs, ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2], shape_1='sphere', shape_2='sphere', verbose=0))
def tmpl(ph): return np.interp(ph, xx, mm)            # TESS-band dimming in mag at orbital phase (-0.06..0.94)
DEPTH = {'pri': tmpl(0.0), 'sec': tmpl(PH2)}; CEN = {'pri': 0.0, 'sec': PH2}
def phase(t): return ((t - T1)/P + 0.06) % 1 - 0.06
def fit_eclipse(t, m, e, kind, fix_scale=None, win=0.035):
    """fit mag = m0 + s*template(phase - dt/P) near one eclipse; returns dict with dt (days), depth in mag, errors"""
    ph = phase(t); w = np.abs(ph - CEN[kind]) < win
    if w.sum() < 8: return None
    def f(tt, m0, s, dtm): return m0 + s*tmpl(phase(tt - dtm/1440))   # time shift in minutes so finite-difference steps are resolvable
    if fix_scale is None:
        try: p, c = curve_fit(f, t[w], m[w], p0=[np.median(m[w]), 1, 0.5], sigma=e[w], absolute_sigma=False, epsfcn=1e-5)
        except Exception: return None
        er = np.sqrt(np.diag(c)); return dict(n=int(w.sum()), n_in=int((tmpl(ph[w]) > 0.01).sum()), m0=p[0], scale=p[1], scale_err=er[1], depth=p[1]*DEPTH[kind], depth_err=er[1]*DEPTH[kind], dt=p[2]/1440, dt_err=er[2]/1440)
    try: p, c = curve_fit(lambda tt, m0, dt: f(tt, m0, fix_scale, dt), t[w], m[w], p0=[np.median(m[w]), 0.5], sigma=e[w], absolute_sigma=False, epsfcn=1e-5)
    except Exception: return None
    er = np.sqrt(np.diag(c)); return dict(n=int(w.sum()), n_in=int((tmpl(ph[w]) > 0.01).sum()), m0=p[0], dt=p[1]/1440, dt_err=er[1]/1440)
# ---------- ASAS-3 ----------
rows = []; ds = None
for line in open('archival/asas3_131802-2223.4.txt'):
    if line.startswith('#dataset'): ds = line.split('=')[1].strip()
    elif not line.startswith('#') and line.strip():
        f = line.split(); rows.append((float(f[0]) + 2450000, float(f[5]), float(f[10]), float(f[4]), f[11], ds))   # MAG_4 (largest aperture, smallest scatter for this bright star), MAG_3
A = pd.DataFrame(rows, columns=['hjd', 'mag', 'err', 'mag3', 'grade', 'ds']); A = A[A.grade.isin(['A', 'B']) & (A.mag < 20)]
A['bjd'] = A.hjd + 64.6/86400      # HJD_UTC -> ~BJD_TDB (TT-UTC = 64.2 s in 2004; +32.184 included; helio/bary difference < 4 s ignored)
print('ASAS-3: grade A/B points', len(A), 'datasets', A.ds.value_counts().to_dict(), 'span', round(A.hjd.min(), 1), round(A.hjd.max(), 1))
for d, g in A.groupby('ds'): A.loc[g.index, 'mag'] = g.mag - (g.mag.median() - A.mag.median())   # align dataset zero points
pha = phase(A.bjd.values); oot = (np.abs(pha) > 0.02) & (np.abs(pha - PH2) > 0.03)
Vmax = np.median(A.mag[oot]); print(f"ASAS-3 V out of eclipse: median {Vmax:.3f}, rms {A.mag[oot].std():.3f}, n {oot.sum()}")
out = {'asas3_Vmax': float(Vmax)}
for kind in ('pri', 'sec'):
    r = fit_eclipse(A.bjd.values, A.mag.values, np.maximum(A.err.values, 0.01), kind)
    print(f"ASAS-3 {kind}: points in window {r['n']} (in eclipse {r['n_in']}), V depth {r['depth']:.3f} ± {r['depth_err']:.3f} mag (TESS {DEPTH[kind]:.3f}), V at minimum {Vmax + r['depth']:.3f}, time shift {r['dt']*1440:.1f} ± {r['dt_err']*1440:.1f} min at mean epoch {A.hjd.mean():.0f}")
    out[f'asas3_{kind}'] = r
# ---------- SuperWASP ----------
W = pd.read_csv('archival/wasp_1SWASP_J131801.91-222323.1.csv'); W.columns = ['hjd', 'cam', 'mag', 'err']; W = W[(W.err > 0) & (W.err < 0.02) & np.isfinite(W.mag)]
W['bjd'] = W.hjd + 65.2/86400; W['night'] = np.floor(W.hjd - 0.5).astype(int)
phw = phase(W.bjd.values); ootw = (np.abs(phw) > 0.02) & (np.abs(phw - PH2) > 0.03)
for (c, n), g in W.groupby(['cam', 'night']):       # remove nightly zero-point offsets using out-of-eclipse points where available
    o = g[ootw[W.index.get_indexer(g.index)]] if False else g
W['oot'] = ootw; med = W[W.oot].groupby('cam').mag.median(); W['mag'] = W.mag - W.cam.map(med).fillna(W.mag.median()) + W[W.oot].mag.median()
print('SuperWASP: points', len(W), 'cameras', W.cam.unique().tolist(), 'nights', W.night.nunique(), 'oot rms', round(W[W.oot].mag.std(), 4))
tim = []
for kind in ('pri', 'sec'):
    r = fit_eclipse(W.bjd.values, W.mag.values, W.err.values, kind); out[f'wasp_{kind}'] = r
    print(f"SuperWASP {kind} (all nights): in-eclipse points {r['n_in']}, depth {r['depth']:.3f} ± {r['depth_err']:.3f} mag (TESS {DEPTH[kind]:.3f}), time shift {r['dt']*1440:.2f} ± {r['dt_err']*1440:.2f} min")
    ph = phase(W.bjd.values)
    for n, g in W[np.abs(ph - CEN[kind]) < 0.035].groupby('night'):
        if (tmpl(phase(g.bjd.values)) > 0.02).sum() < 25: continue
        rr = fit_eclipse(g.bjd.values, g.mag.values, g.err.values, kind, fix_scale=r['scale'])
        if rr and rr['dt_err'] < 0.01:
            E = np.round((g.bjd.mean() - T1 - CEN[kind]*P)/P); tim.append(dict(kind=kind, night=n, epoch=E, t_pred=T1 + CEN[kind]*P + E*P, dt_min=rr['dt']*1440, dt_err_min=rr['dt_err']*1440, n_in=rr['n_in']))
Tm = pd.DataFrame(tim); print(Tm.round(2).to_string()); Tm.to_csv('archival/wasp_eclipse_timings.csv', index=False)
# ---------- ASAS-SN (2014-2026) for completeness ----------
S = pd.read_csv('../scout/asassn/6194685653767515264.csv', comment='#'); S = S[(S.quality == 0) & (S.mag_err < 0.03)]
for b, g in S.groupby('band'):
    for kind in ('pri', 'sec'):
        r = fit_eclipse(g.bjd.values, g.mag.values, np.maximum(g.mag_err.values, 0.008), kind)
        if r: print(f"ASAS-SN {b} {kind}: in-eclipse {r['n_in']}, depth {r['depth']:.3f} ± {r['depth_err']:.3f}, shift {r['dt']*1440:.1f} ± {r['dt_err']*1440:.1f} min"); out[f'asassn_{b}_{kind}'] = r
json.dump(out, open('archival/archival_results.json', 'w'), indent=1, default=float)
# ---------- plots ----------
fig, axs = plt.subplots(2, 2, figsize=(13, 7))
for j, kind in enumerate(('pri', 'sec')):
    c = CEN[kind]; x = np.linspace(c-0.04, c+0.04, 400)
    ax = axs[0, j]; ph = phase(W.bjd.values); w = np.abs(ph - c) < 0.04; ax.plot(ph[w], W.mag[w], '.', ms=1.5, color='0.5'); ax.plot(x, out[f'wasp_{kind}']['m0'] + out[f'wasp_{kind}']['scale']*tmpl(x), 'r-', lw=1); ax.invert_yaxis(); ax.set_title(f"SuperWASP 2006-2008, {'Min I' if kind=='pri' else 'Min II'}"); ax.set_ylabel('SuperWASP mag')
    ax = axs[1, j]; ph = phase(A.bjd.values); w = np.abs(ph - c) < 0.04; ax.errorbar(ph[w], A.mag[w], A.err[w], fmt='o', ms=3, color='k', lw=0.6); ax.plot(x, out[f'asas3_{kind}']['m0'] + out[f'asas3_{kind}']['scale']*tmpl(x), 'r-', lw=1); ax.invert_yaxis(); ax.set_title(f"ASAS-3 V 2000-2009, {'Min I' if kind=='pri' else 'Min II'}"); ax.set_ylabel('V mag'); ax.set_xlabel('orbital phase')
fig.suptitle('HD 115523: minima in archival data, folded with the TESS elements (red: TESS eclipse shape, scaled in depth)', fontsize=11); plt.tight_layout(); plt.savefig('archival/archival_eclipses.png', dpi=85); plt.savefig('vsx_minima_plot.png', dpi=100)
