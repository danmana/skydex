#!/usr/bin/env python3
"""Long-baseline ephemerides for HD 115523: TESS (2019-2023) + SuperWASP nights (2006-2008) + ASAS-3 (2000-2009, one mean timing).
Separate linear fits for primary and secondary minima; their period difference measures apsidal motion."""
import numpy as np, pandas as pd, json
P, T1, PH2 = 9.066125, 2458573.27661, 0.64232
T = pd.read_csv('tess_eclipse_times.csv'); T = T[T.complete]
W = pd.read_csv('archival/wasp_eclipse_timings.csv'); R = json.load(open('archival/archival_results.json'))
A = pd.read_csv('archival/wasp_1SWASP_J131801.91-222323.1.csv')
res = {}
for kind, name, c in (('pri', 'primary', 0.0), ('sec', 'secondary', PH2)):
    t = list(T[T.kind == name].t0); e = list(np.maximum(T[T.kind == name].t0_err, 3e-4)); src = ['TESS']*len(t)   # 0.4 min floor on TESS errors
    w = W[W.kind == kind]; t += list(w.t_pred + w.dt_min/1440); e += list(np.hypot(w.dt_err_min, 2.0)/1440); src += ['WASP']*len(w)   # 2 min systematic floor for single WASP nights
    E3 = np.round((2453386 - T1 - c*P)/P); t.append(T1 + c*P + E3*P + R[f'asas3_{kind}']['dt']); e.append(R[f'asas3_{kind}']['dt_err']); src.append('ASAS-3')
    t, e = np.array(t), np.array(e); E = np.round((t - T1 - c*P)/P)
    Amat = np.vstack([np.ones_like(E), E]).T; Wt = 1/e**2; cov = np.linalg.inv(Amat.T @ (Amat*Wt[:, None])); T0, Pf = cov @ Amat.T @ (Wt*t)
    oc = (t - T0 - Pf*E)*1440; chi = np.sum((oc/(e*1440))**2); dof = len(t)-2; sc = max(1, np.sqrt(chi/dof))
    res[kind] = (T0, Pf, np.sqrt(cov[0, 0])*sc, np.sqrt(cov[1, 1])*sc)
    print(f"{name}: T0 = {T0:.5f} ± {np.sqrt(cov[0,0])*sc:.5f}, P = {Pf:.7f} ± {np.sqrt(cov[1,1])*sc:.7f} d, n = {len(t)}, chi2/dof = {chi/dof:.2f}")
    for s in ('WASP', 'ASAS-3', 'TESS'):
        m = np.array(src) == s; print(f"   {s}: n={m.sum()}, O-C mean {oc[m].mean():+.2f} min, rms {oc[m].std():.2f}")
    pd.DataFrame(dict(source=src, epoch=E, t_min=t, err_d=e, oc_min=oc)).to_csv(f'archival/timings_{name}.csv', index=False)
dP = res['pri'][1] - res['sec'][1]; dPe = np.hypot(res['pri'][3], res['sec'][3])
print(f"P_pri - P_sec = {dP*86400:.2f} ± {dPe*86400:.2f} s  ({dP/dPe:.1f} sigma)")
e_, w_ = 0.354, np.radians(52.4); esw = e_*np.sin(w_)
wdot = dP/((2*Pf/np.pi)*esw)         # rad per cycle, first order: d(T2-T1)/dE = -(2P/pi) e sin(w) dw/dE
U = 2*np.pi/abs(wdot)*Pf/365.25
print(f"apsidal rate ≈ {wdot:.2e} ± {dPe/((2*Pf/np.pi)*esw):.1e} rad/cycle = {np.degrees(wdot)*365.25/Pf*100:.2f} deg/century, apsidal period ≈ {U:.0f} yr")
for M in (2.0, 2.4, 2.8):
    a_km = ((M*(Pf/365.25)**2)**(1/3))*1.495979e8; gr = 6*np.pi*1.4766*M/(a_km*(1-e_**2)); print(f"   GR prediction for total mass {M} Msun: {gr:.2e} rad/cycle")
