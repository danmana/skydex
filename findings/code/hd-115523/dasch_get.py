#!/usr/bin/env python3
"""Fetch the DASCH (Harvard plates) light curve of HD 115523 with daschlab and save it as CSV."""
import warnings; warnings.filterwarnings('ignore')
import daschlab, numpy as np
s = daschlab.open_session(source='dasch_session'); s.select_target(ra_deg=199.508002, dec_deg=-22.389754); s.select_refcat('apass')
rc = s.refcat(); print('refcat rows', len(rc)); print(rc[:3])
lc = s.lightcurve(rc[0]); print('lightcurve rows', len(lc), lc.colnames)
df = lc.to_pandas() if hasattr(lc, 'to_pandas') else None
if df is None:
    import pandas as pd; df = pd.DataFrame({c: np.ma.filled(np.ma.asarray(lc[c]), np.nan) for c in lc.colnames if lc[c].ndim == 1})
df.to_csv('dasch_lc.csv', index=False); print(df.shape)
