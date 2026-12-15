# Data and numerical outputs

| Location | Content |
| --- | --- |
| `experiments/hcom2/vendor/ecological_simulator/results/consumption_63x98.csv` | Measured uptake strengths, rows = strains, columns = resource clusters, zero = absent link in the processed input |
| `experiments/hcom2/vendor/ecological_simulator/results/production_inputs_63x98.csv` | Matrix of resource production factors matched to uptake table |
| `experiments/hcom2/vendor/ecological_simulator/results/hcom2_abundances_model_ready.csv` | Inoculum and measured passage abundances with replicate columns |
| `experiments/hcom2/vendor/ecological_simulator/results/baseline_metrics.csv` | Reference passage-three predictions, null and full-model benchmark |
| `expected/hcom2*.csv` | Matrix geometry, NMF, fixed-support strengths and ablation results |
| `expected/cohort_benchmark.csv` | Held-out reduced-rank, principal-components and ridge regression metrics |
| `expected/niche_dimensions.csv` | Model-defined niche estimates by cohort |
| `expected/rank*.csv` | Synthetic rank-detection signal thresholds |
| `expected/ho*.csv` | Assembly support control results for the 15-species system |
| `experiments/hcom2/frozen/hierarchical/` | Binary support likelihood, magnitude regression and ecological fit summaries |
| `experiments/hcom2/frozen/traffic/` | Weighted support losses, ecological outcomes, placebo comparisons |
| `experiments/hcom2/frozen/oracle/` | Single-link and oracle diagnostic outcome summaries |
| `experiments/hcom2/frozen/generalization/` | Blocked leverage scores, transfer, collective effects, storage and baseline summaries |
| `experiments/hcom2/frozen/resource_pools_computed.json` | Simulator-based state-variable pooling checks at 25, 29, 30 and 38 supplied pools |

Numerical records are not training inputs for their own scientific models. Except where explicitly specified in a simulation method, outputs must be computed from the measured matrices and labeled train sets, not from downstream test outcomes.
