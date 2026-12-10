#!/usr/bin/env python3
"""Robustness check: redo the TESS timings with the model eclipse shape averaged over each sector's exposure time
(30 min in sector 10, 10 min in sector 37, 2 min in sector 64), computed in flux as the instrument integrates it."""
import numpy as np, pandas as pd, ellc, warnings; warnings.filterwarnings('ignore')
P, T1, PH2 = 9.066125, 2458573.27661, 0.64232
ch = np.load('mcmc_chain.npy'); rsum, k, J, incl, fc, fs, dphi, u1, u2 = np.median(ch, axis=0)
xx = np.linspace(-0.08, 0.92, 200001)
fl = ellc.lc(xx - dphi, radius_1=rsum/(1+k), radius_2=rsum*k/(1+k), sbratio=J, incl=incl, t_zero=0, period=1, f_c=fc, f_s=fs, ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2], shape_1='sphere', shape_2='sphere', verbose=0)
phase = lambda t: ((t - T1)/P + 0.08) % 1 - 0.08
def tm(t, texp):                                     # exposure-averaged model flux at times t
    offs = np.linspace(-0.5, 0.5, 15)*texp; return np.mean([np.interp(phase(t + o), xx, fl) for o in offs], axis=0)
D = pd.read_csv('fit_data.csv'); TEXP = {10: 1800/86400, 37: 600/86400, 64: 120/86400}; rows = []
grid = np.arange(-6, 6.001, 0.01)/1440
for win, g in D.groupby('win'):
    t, f, e = g.bjd.values, g.flux.values, np.maximum(g.err.values, 2e-4); sec = int(g.sector.iloc[0]); out = {}
    for name, texp in (('instant', 1e-6), ('smeared', TEXP[sec])):
        c = np.array([np.sum(((f/np.sum(f*tm(t - d, texp)/e**2)*np.sum(tm(t - d, texp)**2/e**2) - tm(t - d, texp))/e)**2) for d in grid])   # free flux scale
        j = c.argmin(); red = max(1, c[j]/(len(t) - 2)); ok = c <= c[j] + red; out[name] = (grid[j]*1440, (grid[ok].max() - grid[ok].min())/2*1440)
    rows.append(dict(win=win, sector=sec, kind='pri' if win[0] == 'p' else 'sec', instant=out['instant'][0], smeared=out['smeared'][0], err=out['smeared'][1]))
R = pd.DataFrame(rows).sort_values(['kind', 'sector']); print(R.round(2).to_string(index=False))
print(R.groupby(['kind', 'sector'])[['instant', 'smeared']].mean().round(2)); R.to_csv('apsidal/tess_smear_check.csv', index=False)
