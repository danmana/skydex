# HD 115523 analysis files

Run from a working directory laid out as the scripts expect (`tess/`, `archival/`), in this order:

1. `tess_get.py` downloads the TESS light curves of TIC 422448310 into `tess/s10.csv`, `tess/s37.csv`, `tess/s64.csv`.
2. `tess_eclipses.py` measures each eclipse and writes `tess_eclipse_times.csv`.
3. `fit_model.py` cuts the eclipse windows from the TESS files and writes `fit_data.csv` (its own least-squares fit is superseded by the next step); `fit_global.py` then searches over the radius ratio and writes `fit_kscan.csv`.
4. `fit_mcmc.py` runs the MCMC and writes `mcmc_summary.json`.
5. `archival_analysis.py` needs the ASAS-3 file `archival/asas3_131802-2223.4.txt`, the SuperWASP CSV `archival/wasp_1SWASP_J131801.91-222323.1.csv` and the ASAS-SN Sky Patrol V3 CSV (path set near the end of the script); it writes the SuperWASP timings.
6. `ephemeris_all.py` fits the long-baseline ephemerides (`timings_primary.csv`, `timings_secondary.csv`).
7. `mass_from_parallax.py` derives radii and total mass.
8. Apsidal motion: `dasch_get.py` fetches the Harvard plate light curve; `timings.py` re-times every eclipse with one template method and writes `all_timings.csv` (it expects the scripts' `apsidal/` output folder); `tess_smear_check.py` tests the effect of TESS exposure time; `fit_apsidal.py` fits the exact apsidal model and prints subset tests and expected rates; `plot_oc.py` draws the timing diagram.

The survey light curves themselves are not redistributed here; fetch them from the public archives named in the finding.
Analysis done with Claude (Anthropic AI model); not peer-reviewed.
