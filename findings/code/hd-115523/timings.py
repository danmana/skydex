#!/usr/bin/env python3
"""Eclipse timings for HD 115523 from every data set, all by one method: slide the TESS model eclipse shape in time over the points of a
chunk (a TESS eclipse, a SuperWASP season, a multi-year ASAS-3 / ASAS-SN block), with a free zero point per group (night, camera or window)
and the depth scale fixed per survey. Run from star-search/hd115523. Writes apsidal/all_timings.csv."""
import numpy as np, pandas as pd, ellc, warnings; warnings.filterwarnings('ignore')
P, T1, PH2 = 9.066125, 2458573.27661, 0.64232          # reference frame of the template (BJD_TDB); PH2 = model phase of the secondary minimum
ch = np.load('mcmc_chain.npy'); rsum, k, J, incl, fc, fs, dphi, u1, u2 = np.median(ch, axis=0)
xx = np.linspace(-0.08, 0.92, 200001)
mm = -2.5*np.log10(ellc.lc(xx - dphi, radius_1=rsum/(1+k), radius_2=rsum*k/(1+k), sbratio=J, incl=incl, t_zero=0, period=1, f_c=fc, f_s=fs, ld_1='quad', ldc_1=[u1, u2], ld_2='quad', ldc_2=[u1, u2], shape_1='sphere', shape_2='sphere', verbose=0))
tmpl = lambda ph: np.interp(ph, xx, mm); phase = lambda t: ((t - T1)/P + 0.08) % 1 - 0.08
CEN = {'pri': 0.0, 'sec': PH2}; WIN = 0.04; GRID = np.arange(-45, 45.01, 0.25)/1440; GRIDS = {'coarse': np.arange(-45, 45.01, 0.25)/1440, 'wide': np.arange(-240, 240.01, 2.0)/1440}
def chi_profile(t, m, e, g, kind, scale, GRID=GRID):
    """chi2 as a function of time shift, with a free zero point per group"""
    gi = pd.factorize(g)[0]; w = 1/e**2; out = np.empty(len(GRID))
    sw = np.bincount(gi, w)
    for j, dt in enumerate(GRID):
        r = m - scale*tmpl(phase(t - dt)); off = np.bincount(gi, w*r)/sw; out[j] = np.sum(w*(r - off[gi])**2)
    return out
def depth_scale(t, m, e, g, kind):
    """global depth scale for a survey: best scale at the best shift (coarse grid)"""
    best = (np.inf, 1)
    for s in np.arange(0.6, 1.25, 0.02):
        c = chi_profile(t, m, e, g, kind, s).min()
        if c < best[0]: best = (c, s)
    return best[1]
def timing(t, m, e, g, kind, scale, grid='coarse'):
    GRID = GRIDS[grid]; WINL = WIN if grid == 'coarse' else 0.07
    ph = phase(t); inw = np.abs(ph - CEN[kind]) < WINL; t, m, e, g = t[inw], m[inw], e[inw], np.asarray(g)[inw]
    nin = int((tmpl(phase(t)) > 0.02*scale).sum())
    if nin < 4: return None
    c = chi_profile(t, m, e, g, kind, scale, GRID); j = c.argmin()
    if grid == 'coarse' and 0 < j < len(GRID)-1:      # refine on a 0.01-minute grid, but only where the coarse profile is already narrow
        d0 = max(1, len(t) - len(np.unique(g)) - 1); okc = c <= c[j] + max(1.0, c[j]/d0)
        if (GRID[okc].max() - GRID[okc].min())*1440 < 2.5:
            GRID = GRID[j] + np.arange(-3, 3.001, 0.01)/1440; c = chi_profile(t, m, e, g, kind, scale, GRID); j = c.argmin()
    dof = max(1, len(t) - len(np.unique(g)) - 1); red = max(1.0, c[j]/dof)
    ok = c <= c[j] + red                        # delta chi2 = 1 after rescaling errors to reduced chi2 = 1
    lo, hi = GRID[ok].min(), GRID[ok].max(); err = max((hi - lo)/2, 0.02/1440)
    if j in (0, len(GRID)-1) or lo <= GRID[0] or hi >= GRID[-1]: return None      # unconstrained
    # depth of the eclipse signal actually sampled: require points on both branches or near the bottom
    tin = t[tmpl(phase(t)) > 0.02*scale]; E = np.round((np.median(tin) - T1 - CEN[kind]*P)/P)
    return dict(kind=kind, epoch=E, t_min=T1 + CEN[kind]*P + E*P + GRID[j], err_d=err, dt_min=GRID[j]*1440, err_min=err*1440, n_in=nin, n=len(t), red_chi2=c[j]/dof, t_mean=float(np.mean(tin)))
rows = []
def run(name, t, m, e, g, chunks, chunk_labels, grid='coarse', fixed_scale=None):
    for kind in ('pri', 'sec'):
        ph = phase(t); inw = np.abs(ph - CEN[kind]) < WIN
        s = fixed_scale[kind] if fixed_scale else depth_scale(t[inw], m[inw], e[inw], np.asarray(g)[inw], kind); print(f"{name} {kind}: depth scale vs TESS = {s:.2f}")
        for lab in np.unique(chunk_labels):
            sel = chunk_labels == lab; r = timing(t[sel], m[sel], e[sel], np.asarray(g)[sel], kind, s, grid)
            if r: r.update(source=name, chunk=str(lab), scale=s); rows.append(r)
# ---- TESS: one timing per eclipse window (windows already normalised) ----
D = pd.read_csv('fit_data.csv'); run('TESS', D.bjd.values, -2.5*np.log10(D.flux.values), np.maximum(D.err.values, 2e-4)*1.086, D.win.values, None, D.win.values)
# ---- SuperWASP: one timing per season, zero point per night and camera ----
W = pd.read_csv('archival/wasp_1SWASP_J131801.91-222323.1.csv'); W.columns = ['hjd', 'cam', 'mag', 'err']; W = W[(W.err > 0) & (W.err < 0.02) & np.isfinite(W.mag)]
W['bjd'] = W.hjd + 65.184/86400; W['g'] = W.cam.astype(str) + '_' + np.floor(W.hjd - 0.5).astype(int).astype(str); W['season'] = np.where(W.hjd < 2454050, '2006', np.where(W.hjd < 2454420, '2007', '2008'))
run('SuperWASP', W.bjd.values, W.mag.values, W.err.values, W.g.values, None, W.season.values)
# ---- ASAS-3: two blocks, zero point per dataset ----
r3 = []; ds = None
for line in open('archival/asas3_131802-2223.4.txt'):
    if line.startswith('#dataset'): ds = line.split('=')[1].strip()
    elif not line.startswith('#') and line.strip():
        f = line.split()
        if f[11] in 'AB' and float(f[5]) < 20: r3.append((float(f[0]) + 2450000, float(f[5]), max(float(f[10]), 0.015), ds))
A = pd.DataFrame(r3, columns=['hjd', 'mag', 'err', 'ds']); A['bjd'] = A.hjd + np.where(A.hjd < 2453736.5, 64.184, 65.184)/86400
A['blk'] = np.where(A.hjd < A.hjd.median(), 'ASAS-3 a', 'ASAS-3 b')
run('ASAS-3', A.bjd.values, A.mag.values, A.err.values, A.ds.values, None, A.blk.values)
A['blk'] = 'all'; n0 = len(rows); run('ASAS-3 (single block)', A.bjd.values, A.mag.values, A.err.values, A.ds.values, None, A.blk.values)
# ---- ASAS-SN: V as one block, g in three blocks, zero point per camera ----
S = pd.read_csv('../scout/asassn/6194685653767515264.csv', comment='#'); S = S[(S.quality == 0) & (S.mag_err < 0.03)]; S['err'] = np.maximum(S.mag_err, 0.008)
V = S[S.band == 'V']; run('ASAS-SN V', V.bjd.values, V.mag.values, V.err.values, V.camera.values, None, np.full(len(V), '2014-2018'))
G = S[S.band == 'g'].sort_values('bjd'); q = np.quantile(G.bjd, [1/3, 2/3]); G['blk'] = np.where(G.bjd < q[0], 'g1', np.where(G.bjd < q[1], 'g2', 'g3'))
run('ASAS-SN g', G.bjd.values, G.mag.values, G.err.values, G.camera.values, None, G.blk.values)
# ---- DASCH (Harvard plates, 1889-1989, B band): zero point per plate series and 15-year block; depth scale fixed to the V-band values ----
from astropy.time import Time as _T; from astropy.coordinates import SkyCoord as _SC, EarthLocation as _EL; import astropy.units as _u
H = pd.read_csv('apsidal/dasch_lc.csv'); H = H[np.isfinite(H.magcal_magdep) & (H.magcal_local_rms < 0.3) & (H.limiting_mag_local > 11.5)]
H = H[np.abs(H.magcal_magdep - H.magcal_magdep.median()) < 0.6]
_t = _T(H.jd.values, format='jd', scale='utc', location=_EL.of_site('greenwich')); H['bjd'] = (_t.tdb + _t.light_travel_time(_SC(199.508*_u.deg, -22.3898*_u.deg), 'barycentric')).jd
H['g'] = H.series.astype(str) + '_' + (np.floor((H.jd - 2411000)/5480)).astype(int).astype(str); H['err'] = np.maximum(H.magcal_local_rms, 0.08)
print('DASCH usable points', len(H), 'years', round(_T(H.jd.min(), format='jd').decimalyear), round(_T(H.jd.max(), format='jd').decimalyear))
H['blk'] = 'all'; run('DASCH', H.bjd.values, H.magcal_magdep.values, H.err.values, H.g.values, None, H.blk.values, grid='wide', fixed_scale={'pri': 0.88, 'sec': 1.02})
H['blk'] = np.where(H.jd < H.jd.median(), 'early', 'late'); run('DASCH halves', H.bjd.values, H.magcal_magdep.values, H.err.values, H.g.values, None, H.blk.values, grid='wide', fixed_scale={'pri': 0.88, 'sec': 1.02})
T = pd.DataFrame(rows); from astropy.time import Time
T['year'] = Time(T.t_mean.values, format='jd').decimalyear
pd.set_option('display.width', 250); print(T[['source', 'chunk', 'kind', 'year', 'epoch', 'dt_min', 'err_min', 'n_in', 'n', 'red_chi2']].round(2).to_string())
T.to_csv('apsidal/all_timings.csv', index=False)
