# Main numerical figures

| Figure | Generating routine | Packaged input |
| --- | --- | --- |
| 1: conceptual diagram | Original graphic retained as static visual | `figures/main/figure1_concept.png` |
| 2: retained improvement and factorization | `scripts/build_manuscript_figures.py:fig2` | `expected/hcom2_nmf_selected_*.csv`, `expected/hcom2_support_selected_full.csv` |
| 3: leverage prediction and blocked testing | `fig3` | `experiments/hcom2/frozen/generalization/table2b_*.csv` |
| 4: ecology versus support-reconstruction errors | `fig4` | `experiments/hcom2/frozen/generalization/table3_*.csv` |
| 5: 15-species shared-resource comparison | `fig5` | `expected/ho_support_controls.csv` |
| 6: paired cohort regression | `fig6` | `expected/cohort_benchmark.csv` |
| 7: rank-detection sample-size calibration | `fig7` | `expected/rank_thresholds.csv` |

All generated figures have captions in the manuscript, not embedded titles within the plot area. The source script produces both 300-dpi PNG and editable-scale SVG. Figure 1 is a conceptual graphic, not a numerical simulation.
