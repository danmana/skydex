#!/usr/bin/env python3
"""Total mass of HD 115523 without radial velocities: Gaia distance + brightness + temperature give the larger star's
radius in km; the eclipse model gives that radius as a fraction of the orbit; Kepler's third law then gives the total mass.
Monte Carlo over the inputs. Assumed (not measured) inputs are marked."""
import numpy as np, json
rng = np.random.default_rng(1); N = 200000
plx = rng.normal(3.9633, 0.022, N)                 # mas, Gaia DR4 (0.0098 formal, plus ~0.02 systematic)
G = rng.normal(10.035, 0.01, N)                    # out-of-eclipse G
AG = np.clip(rng.normal(0.10, 0.07, N), 0, None)   # extinction: Gaia DR3 GSP-Phot gives 0.14 for the blended pair (assumed range)
lr = rng.normal(4.0, 0.3, N)                       # large/small light ratio in G: 3.8 measured in the TESS band, slightly higher in G (assumed)
T = rng.normal(6450, 150, N)                       # K, larger star: F5/6V; Gaia gives 6376 K for the blend (assumed range)
BC = rng.normal(0.03, 0.03, N)                     # bolometric correction in G for a mid-F dwarf (assumed)
rfrac = rng.normal(0.0605, 0.0009, N); k = rng.normal(1.52, 0.03, N)     # light-curve model, formal errors inflated
P = 9.0661255/365.25
MG = G - AG + 5*np.log10(plx/100) + 2.5*np.log10(1 + 1/lr)               # larger star alone
L = 10**(0.4*(4.74 - (MG + BC))); R = np.sqrt(L)*(5772/T)**2; a = R/rfrac; Mtot = (a/215.032)**3/P**2; Rs = R/k
q = lambda x: np.percentile(x, [16, 50, 84])
out = {}
for n, x in (('L_large_Lsun', L), ('R_large_Rsun', R), ('R_small_Rsun', Rs), ('a_Rsun', a), ('a_AU', a/215.032), ('M_total_Msun', Mtot)):
    lo, m, hi = q(x); out[n] = [float(lo), float(m), float(hi)]; print(f"{n:14s} {m:.3f}  +{hi-m:.3f} -{m-lo:.3f}")
json.dump(out, open('mass_from_parallax.json', 'w'), indent=1)
for name, x in (('Teff', T), ('extinction', AG), ('light ratio', lr), ('r/a', rfrac), ('parallax', plx)): print(f"  mass vs {name}: corr {np.corrcoef(x, Mtot)[0,1]:+.2f}")
