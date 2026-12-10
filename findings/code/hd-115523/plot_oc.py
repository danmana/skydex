#!/usr/bin/env python3
"""Plot eclipse arrival times of HD 115523 relative to a fixed-period clock, with the apsidal-motion fit."""
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = pd.read_csv('apsidal/timings_with_residuals.csv'); F = json.load(open('apsidal/apsidal_fit.json'))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
col = {'TESS': 'k', 'SuperWASP': '#2563eb', 'ASAS-3': '#9ca3af', 'ASAS-SN V': '#16a34a', 'ASAS-SN g': '#0d9488', 'DASCH': '#b45309'}
# drift of the secondary relative to the primary clock: dt_sec - (mean primary dt) ; model line from the fit residual difference
for ax, (lo, hi) in zip(axs, ((1885, 2030), (2001, 2027.5))):
    for kind, mk, off in (('pri', 's', 0), ('sec', 'o', 0)):
        for src, g in T[T.kind == kind].groupby('source'):
            if ax is axs[1] and src == 'DASCH': continue
            ax.errorbar(g.yr, g.dt_min, g.err_min, fmt=mk, ms=6 if kind == 'sec' else 5, color=col[src], mfc=col[src] if kind == 'sec' else 'white', lw=1.2, label=f"{src} ({'second' if kind=='sec' else 'first'} dip)" if ax is axs[1] else None)
    for kind, ls in (('sec', '-'), ('pri', '--')):
        g = T[(T.kind == kind)].sort_values('yr'); m = g.dt_min - g.oc_A_min; c = np.polyfit(g.yr, m, 1, w=1/g.err_min); x = np.array([lo, hi]); ax.plot(x, np.polyval(c, x), ls, color='crimson', lw=1.5, zorder=0)
    ax.axhline(0, color='0.6', lw=0.8, zorder=0); ax.set_xlim(lo, hi); ax.set_xlabel('Year'); ax.grid(alpha=0.25)
axs[0].set_ylabel('Arrival time relative to a fixed 9.066125-day clock (minutes)'); axs[0].set_title('All data, 1889–2026 (Harvard plates on the left)'); axs[0].set_ylim(-60, 110)
axs[1].set_title('2001–2026: first dip (open squares) holds, second dip (filled) drifts'); axs[1].set_ylim(-9, 13); axs[1].legend(fontsize=7.5, ncol=2, loc='upper right')
fig.suptitle(f"HD 115523: apsidal motion {F['wdot']*1e6:.2f} ± {F['wdot_err']*1e6:.2f} ×10⁻⁶ rad/cycle (red: fit; chi² {F['chi2_A']:.0f}/{F['dof_A']} vs {F['chi2_D']:.0f}/{F['dof_D']} without turning)", fontsize=11)
plt.tight_layout(); plt.savefig('apsidal/apsidal_oc.png', dpi=95)
