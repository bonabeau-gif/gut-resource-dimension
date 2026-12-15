# hCom2* model and functional sufficiency

This directory contains a complete Python implementation and processed scientific inputs for the measured 63-strain, 98-resource hCom2* benchmark. It includes an independently refitted serial-dilution simulator, probabilistic binary support models, positive-strength models, resource-traffic controls, single-link interventions, leverage prediction, multi-link effects, sparse encoding and resource-state pooling.

From the project root:

```bash
python -m microdim hcom2 verify
python -m microdim hcom2 smoke
python -m microdim pool --k 25 30 38
python -m microdim hcom2 census --workers 4
```

`src/` contains experiment runners. `vendor/ecological_simulator/` holds the included data and model equations. `vendor/simulation_bridge/` applies the common ecological scoring rule. `vendor/logistic_support/` contains Bernoulli link models and conditional strengths. `vendor/weighted_support/` contains weighted-learning controls. `frozen/` contains numerical reference records, which are never used to optimize models.

The benchmark evaluates passage-three predictive improvement after re-estimating pool/resource parameters. Later passages are observations from the same serial-dilution experiment, and oracle procedures that consult unobserved truth are labeled retrospective controls. See the root reproducibility documentation for coverage and limitations.
