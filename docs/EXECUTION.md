# Execution guide

The repository runs on Python 3.11+ with ordinary scientific dependencies. For macOS, use a terminal and a virtual environment as specified in the root README. If running headlessly, set `MPLBACKEND=Agg`.

| Command | Purpose | Dependencies on outside observations |
| --- | --- | --- |
| `python -m microdim verify` | Reproduce the hCom2* benchmark, audit included records, test all modules | None |
| `python -m microdim smoke` | Fit a short masked binary model and traffic-weighted control | None |
| `python -m microdim figures` | Create plots from included tables | None |
| `python -m microdim pool --k 25 30 38` | Change resource state-variable count and refit | None |
| `python -m microdim hcom2 census --workers 4` | Complete single-link intervention census | None |
| `python -m microdim hcom2 leverage` | Predict high-impact links from training interventions | Fresh census records |
| `python -m microdim hcom2 ecology` | Ecological consequences of support proposals | Fresh training and census records |
| `python -m microdim hcom2 robustness --workers 4` | Multi-error tests and robustness | Fresh census records |
| `python -m microdim hcom2 storage` | Quantized support and strength encoding tests | None |
| `python -m microdim theory` | Resource reduction and interaction rank | None |
| `python -m microdim calibration` | Calibrated synthetic rank selection | None |
| `python -m microdim cohorts` | Group-aware predictive regression | Published cohort tables |
| `python -m microdim niche` | Abundance-based fitted niche dimension | Published cohort tables |
| `python -m microdim ho` | Independent 15-species ecological comparison | Published Ho archive |

For full-scale hCom2* grids, use `support-matrix-grid`, `support-ecology-grid`, `traffic-screen-grid`, `traffic-ecology-grid` and `traffic-controls` as described in the root README. Their runtime can be substantial. Generated raw runs are written outside the packaged reference tables.
