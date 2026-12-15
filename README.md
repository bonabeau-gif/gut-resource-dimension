# Gut microbial resource use: computational reproducibility package

Python code, analysis inputs, numerical results, and plotting programs for **Gut microbial resource use can be low-dimensional yet functionally complex**, by Eric Bonabeau.

The scientific questions are distinct: (1) how concentrated the singular-value spectrum of the measured consumption matrix is, (2) how accurately its binary interaction support and nonzero strengths can be predicted by latent models, (3) whether reduced representations preserve serial-dilution community predictions, (4) how network perturbations propagate, (5) how much of the resource state space can be pooled, (6) how observational predictive rank compares with a fitted niche dimension, and (7) how the identity of shared resources affects assembly in an independent 15-species system.

## Installation

Python 3.11 or newer, macOS/Linux/Windows. From the extracted folder:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[test]'
python -m microdim verify
python -m microdim figures
```

The verification and figure-generation commands require no data downloads, cloud APIs, network access, or neighboring project directories. They run from a clean extraction. Installation of ordinary Python dependencies may need internet access unless those dependencies are already installed.

## Reproduce the ecological experiments

The 63-by-98 hCom2* consumption and production matrices, measured abundance tables, numerical model, resource-refitting procedure, convergence checks, probabilistic support models, and link-leverage code are **included**.

```bash
python -m microdim smoke                # model fit / holdout / leakage smoke tests
python -m microdim hcom2 support        # fit a 5-dimensional Bernoulli support model
python -m microdim hcom2 traffic        # include traffic-weighting comparison
python -m microdim pool --k 25 30 38    # replace resources by model state-variable pools
```

Full research workloads are available as explicit commands. They may take considerable CPU time and generate many records:

```bash
python -m microdim hcom2 support-matrix-grid
python -m microdim hcom2 support-ecology-grid
python -m microdim hcom2 traffic-screen-grid
python -m microdim hcom2 traffic-ecology-grid
python -m microdim hcom2 traffic-controls
python -m microdim hcom2 census --workers 4
python -m microdim hcom2 leverage
python -m microdim hcom2 ecology
python -m microdim hcom2 robustness --workers 4
python -m microdim hcom2 storage
```

The ecological simulator fits resource parameters independently for each candidate consumption matrix. The functional-sufficiency rule requires retained improvement **G ≥ 0.95**, passage-three Pearson loss ≤ 0.03, and numerical convergence. A model receiving the measured support in full must not be interpreted as predicting missing links. Oracle diagnostics that use known support or ecological outcomes are marked as *retrospective*, not predictors.

## Other analyses

```bash
python -m microdim theory             # fast-resource reduction and rank checks
python -m microdim calibration        # reproducible synthetic rank-detection check
python -m microdim figures            # generate figures 2–7 from numerical records
```

The archive includes the result tables for the eight paired human cohorts and the 15-species resource-sharing experiments. Their full biological-data reruns use the corresponding published raw/processed input files. **Those external cohorts and the Ho et al. archived MATLAB dataset are not bundled.** Consequently, the package checks their reported statistics and regenerates figures offline, but it cannot recompute those two biological analyses from individual observations without obtaining the published inputs. `python -m microdim cohorts`, `python -m microdim niche`, and `python -m microdim ho` are the supplied analysis drivers for those data. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for exact coverage. No missing data are synthesized or silently substituted.

## Directory layout

| Path | Contents |
| --- | --- |
| `src/microdim/` | Installable Python library and command-line interface |
| `experiments/hcom2/src/` | Ecological link census, learning, leverage, robustness, storage and pooling |
| `experiments/hcom2/vendor/` | Included computational components and hCom2* data |
| `experiments/hcom2/frozen/` | Machine-readable numerical records for support, weighting, sensitivity and storage |
| `expected/` | Numerical results for cohorts, calibration, theory, hCom2* and Ho |
| `figures/main/` | Main figures (raster and vector, where derived from tabular results) |
| `scripts/` | Full experiment and plotting entry points |
| `tests/` | Numerical, integrity, leakage and scientific-invariant tests |
| `config/` | Cohort metadata, seeds and tolerances |
| `docs/` | Reproducibility, data dictionary and execution guidance |

## Reproducibility safeguards

A precomputed table is not presented as a fresh numerical simulation. The default `verify` command reproduces the hCom2* baseline with the complete included model, validates the packaged numerical records and executes the test suite. `figures` reconstructs plots from those records. The full experiment commands perform optimization and ecological refitting; they do not merely display stored CSVs.

The hCom2* passage-three benchmark is a reproduction-and-perturbation task from a calibrated source model, not prospective biological validation. Passage-four-to-six comparisons belong to the same serial-dilution system. Optimizer seeds and matrix partitions are not independent ecological replicates.

## License and scientific attribution

The authored Python utilities retain the MIT license from the source repository. The included biological tables and incorporated model implementations originate from the cited publications and carry their own attribution and redistribution requirements. Consult [`docs/PROVENANCE.md`](docs/PROVENANCE.md) before publishing the archive externally.
