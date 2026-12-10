#!/usr/bin/env python3
"""Download TESS light curves of HD 115523 (TIC 422448310) and save normalised flux per sector."""
import lightkurve as lk, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sr = lk.search_lightcurve("TIC 422448310")
want = [(10, 'TESS-SPOC', 1800), (37, 'TESS-SPOC', 600), (64, 'SPOC', 120)]
fig, axs = plt.subplots(3, 1, figsize=(13, 8)); allrows = []
for ax, (sec, author, exp) in zip(axs, want):
    m = [i for i in range(len(sr)) if sr.author[i] == author and int(sr.exptime[i].value) == exp and f"Sector {sec}" in sr.mission[i]]
    lc = sr[m[0]].download(download_dir='tess', quality_bitmask='default')
    print(sec, author, exp, lc.meta.get('OBJECT'), 'program:', lc.meta.get('PROGRAM', lc.meta.get('PROPOSAL')), 'crowdsap', lc.meta.get('CROWDSAP'), 'Teff', lc.meta.get('TEFF'), 'rad', lc.meta.get('RADIUS'))
    for col in ('pdcsap_flux', 'sap_flux'):
        f = np.array(lc[col].value, float); t = np.array(lc.time.value, float) + 2457000; ok = np.isfinite(f)
        if col == 'pdcsap_flux': tt, ff = t[ok], f[ok]/np.nanmedian(f[ok])
    pd.DataFrame(dict(bjd=tt, flux=ff, sector=sec)).to_csv(f"tess/s{sec}.csv", index=False)
    ax.plot(tt-2457000, ff, '.', ms=1.5, color='k'); ax.set_title(f"Sector {sec} ({author}, {exp}s)  min flux {ff.min():.3f}", loc='left', fontsize=9); ax.set_ylabel('norm. flux')
axs[-1].set_xlabel('BJD - 2457000'); plt.tight_layout(); plt.savefig('tess_sectors.png', dpi=85)
