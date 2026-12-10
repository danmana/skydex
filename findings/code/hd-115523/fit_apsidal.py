#!/usr/bin/env python3
"""Apsidal-motion fit for HD 115523. Times of minimum are computed exactly (no series expansion): for each cycle the periastron
longitude is w = w0 + wdot*E, the eclipse is at the true anomaly of minimum projected separation (inclination included), and the
time follows from Kepler's equation on the anomalistic period. Compared with the same model with wdot = 0. Run from star-search/hd115523."""
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import least_squares, minimize_scalar
from astropy.time import Time
E_FIX, I_FIX = 0.3539, np.radians(87.24)            # from the TESS light-curve model
T = pd.read_csv('apsidal/all_timings.csv'); T = T[~T.source.isin(['ASAS-3 (single block)', 'DASCH halves'])].copy()
T['err'] = np.where(T.source == 'TESS', np.maximum(T.err_d, 0.25/1440), T.err_d)       # 0.25 min floor on TESS (per-eclipse scatter)
T['yr'] = Time(T.t_min.values, format='jd').decimalyear
def t_min(kind, E, Tp0, Pa, w0, wdot, e=E_FIX, inc=I_FIX):
    w = w0 + wdot*E; target = (np.pi/2 if kind == 'pri' else 3*np.pi/2) - w
    f = lambda nu: (1 - np.sin(inc)**2*np.sin(nu + w)**2)/(1 + e*np.cos(nu))**2        # projected separation squared (units of p^2)
    nu = minimize_scalar(f, bounds=(target - 0.15, target + 0.15), method='bounded', options=dict(xatol=1e-11)).x
    Ea = 2*np.arctan2(np.sqrt(1 - e)*np.sin(nu/2), np.sqrt(1 + e)*np.cos(nu/2)); M = Ea - e*np.sin(Ea)
    M = M % (2*np.pi) if kind == 'sec' else M                                           # keep the secondary after the primary within a cycle
    return Tp0 + Pa*E + Pa*M/(2*np.pi)
TREF = 2458573.0          # fit the periastron epoch as a small offset from TREF so step tolerances are meaningful
def model(p, d, e=E_FIX):
    return np.array([t_min(k, E, TREF + p[0], p[1], p[2], p[3] if len(p) > 3 else 0.0, e) for k, E in zip(d.kind, d.epoch)])
def fit(d, free_wdot=True, e=E_FIX):
    best = None
    for w_start in np.radians([48, 52.4, 56]):
        p0 = [0.0, 9.066125, w_start] + ([0.0] if free_wdot else [])
        p0[0] = 2458573.2766 - t_min('pri', 0, TREF, p0[1], p0[2], 0.0, e)       # land the primary of cycle 0 on the observed one
        r = least_squares(lambda p: (d.t_min.values - model(p, d, e))/d.err.values, p0, x_scale=[1e-3, 1e-6, 1e-3] + ([1e-6] if free_wdot else []), xtol=1e-14, ftol=1e-13, gtol=1e-13, max_nfev=400)
        if best is None or r.cost < best.cost: best = r
    r = best; chi = float(np.sum(r.fun**2)); dof = len(d) - len(r.x); cov = np.linalg.inv(r.jac.T @ r.jac)*max(1, chi/dof)
    return r.x, np.sqrt(np.diag(cov)), chi, dof
def report(name, d):
    pA, eA, cA, dA = fit(d, True); pD, eD, cD, dD = fit(d, False)
    wd, we = pA[3], eA[3]; U = 2*np.pi/abs(wd)*pA[1]/365.25
    print(f"{name:34s} n={len(d):2d}  wdot = {wd*1e6:+.2f} ± {we*1e6:.2f} e-6 rad/cycle ({wd/we:+.1f} sigma) = {np.degrees(wd)*36525/pA[1]:.2f} deg/century, U ≈ {U:,.0f} yr | chi2 {cA:.1f}/{dA} vs no-turning {cD:.1f}/{dD} (delta {cD-cA:.1f})")
    return pA, eA, cA, dA, pD, cD, dD
print('timings used:'); print(T[['source', 'chunk', 'kind', 'yr', 'dt_min', 'err_min']].round(2).to_string(index=False))
res = report('ALL (1889-2026)', T)
for drop in ['DASCH', 'ASAS-3', 'SuperWASP', 'ASAS-SN V', 'ASAS-SN g', 'TESS']: report(f'without {drop}', T[T.source != drop])
report('TESS only', T[T.source == 'TESS']); report('TESS + SuperWASP', T[T.source.isin(['TESS', 'SuperWASP'])]); report('everything except TESS + SuperWASP', T[~T.source.isin(['TESS', 'SuperWASP'])])
pA, eA, cA, dA, pD, cD, dD = res
Ps = pA[1]*(1 - pA[3]/(2*np.pi)); print(f"\nbest fit: anomalistic P = {pA[1]:.7f} d, sidereal P = {Ps:.7f} d, w0 = {np.degrees(pA[2]):.3f} ± {np.degrees(eA[2]):.3f} deg at cycle 0 (2019.24), e fixed {E_FIX}")
for e_try in (0.350, 0.3539, 0.358):
    p, er, c, dof = fit(T, True, e_try); print(f"  e fixed at {e_try}: wdot = {p[3]*1e6:+.2f} ± {er[3]*1e6:.2f} e-6, w0 = {np.degrees(p[2]):.2f} deg, chi2 {c:.1f}")
# residual table and plot data
T['oc_A_min'] = (T.t_min - model(pA, T))*1440; T['oc_D_min'] = (T.t_min - model(pD, T))*1440; T.to_csv('apsidal/timings_with_residuals.csv', index=False)
# theory: relativistic + classical (tidal and rotational) apsidal rates
print('\nexpected rates (rad/cycle):')
e = E_FIX; f2 = (1 + 1.5*e**2 + e**4/8)/(1 - e**2)**5; g2 = 1/(1 - e**2)**2; rot2 = (1 + e)/(1 - e)**3     # pseudo-synchronous rotation at periastron
r1, r2 = 0.0605, 0.0398
for Mtot, q in ((2.4, 0.72), (2.7, 0.72), (3.2, 0.72)):
    a_km = ((Mtot*(9.0661/365.25)**2)**(1/3))*1.495979e8; gr = 6*np.pi*1.4766*Mtot/(a_km*(1 - e**2))
    out = []
    for k21, k22 in ((0.003, 0.010), (0.005, 0.015), (0.008, 0.020)):          # assumed internal-structure constants: larger (F) star, smaller (G) star
        c1 = k21*r1**5*(15*f2*q + rot2*g2*(1 + q)); c2 = k22*r2**5*(15*f2/q + rot2*g2*(1 + 1/q)); out.append(2*np.pi*(c1 + c2))
    print(f"  total mass {Mtot} Msun: GR {gr*1e6:.2f}e-6; classical {out[0]*1e6:.2f}-{out[2]*1e6:.2f}e-6 (mid {out[1]*1e6:.2f}); total {(gr+out[0])*1e6:.1f}-{(gr+out[2])*1e6:.1f}e-6; GR share {gr/(gr+out[1])*100:.0f}%")
json.dump(dict(wdot=pA[3], wdot_err=eA[3], Pa=pA[1], Ps=Ps, w0_deg=float(np.degrees(pA[2])), chi2_A=cA, dof_A=dA, chi2_D=cD, dof_D=dD), open('apsidal/apsidal_fit.json', 'w'), indent=1)
