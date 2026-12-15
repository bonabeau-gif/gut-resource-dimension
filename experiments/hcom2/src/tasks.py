"""Section 1: the ecological endpoints this simulator and dataset actually support.

The archived package evaluates one endpoint: passage-three log10 abundance RMSE.
The deposited abundance table `hcom2_abundances_model_ready.csv` carries measured
relative abundances for passages 0 through 6, three replicates each from passage
one onward. The archived fit uses passage one and passage two only
(`fit_resources(c, p, prev=p1, nxt=p2)`), and the archived evaluation covers
passages one to three.

Passages four, five and six are therefore **measured observations that were used
neither to fit the simulator nor in any archived analysis**. The upstream
`predict()` already takes a `passages` argument, default 3, so evaluating them
needs no change to the simulator: only a different value for an existing
parameter. Nothing about the resource fit, the zero handling, the convergence
gates or the passage-three metric is altered.

Endpoint provenance, which governs what any result may be called:

  passage 1, 2    the observations the resource vector was fitted to.
                  FIT-CONTAMINATED. Never a held-out task.
  passage 3       not used in the fit, but the endpoint the archived census,
                  model selection and published anchor are all defined on.
                  DEVELOPMENT.
  passage 4, 5, 6 measured, never used in fitting and never analysed upstream.
                  HELD-OUT TRANSFER.
  growth (p2->p3) a ratio endpoint mixing one fit passage and one development
                  passage. DEVELOPMENT.

None of these is an independent biological experiment. They are later passages of
the same serial-dilution experiment on the same community, so every evaluation
here is a **within-experiment held-out check**, not external validation. A
genuinely independent inoculum, medium or community is not available in this
workspace, and none is invented.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import upstream, RESULTS

_U = upstream()
sys.path.insert(0, str(_U['simulator'] / 'scripts'))
import model as _model
from baseline import PROTOCOLS, inputs

ARCHIVED = PROTOCOLS['archived_code']
MAX_PASSAGE = 6
N_REPLICATES = 3

# endpoint id -> (passage, metric, provenance class)
ENDPOINTS = {
    'p1_log10_rmse': (1, 'log10_rmse', 'FIT-CONTAMINATED'),
    'p2_log10_rmse': (2, 'log10_rmse', 'FIT-CONTAMINATED'),
    'p3_log10_rmse': (3, 'log10_rmse', 'DEVELOPMENT'),
    'p4_log10_rmse': (4, 'log10_rmse', 'HELD-OUT TRANSFER'),
    'p5_log10_rmse': (5, 'log10_rmse', 'HELD-OUT TRANSFER'),
    'p6_log10_rmse': (6, 'log10_rmse', 'HELD-OUT TRANSFER'),
    'p3_pearson': (3, 'pearson', 'DEVELOPMENT'),
    'p5_pearson': (5, 'pearson', 'HELD-OUT TRANSFER'),
    'growth_log10_rmse': (None, 'growth_log10_rmse', 'DEVELOPMENT'),
}
DEVELOPMENT_ENDPOINTS = [k for k, v in ENDPOINTS.items() if v[2] == 'DEVELOPMENT']
TRANSFER_ENDPOINTS = [k for k, v in ENDPOINTS.items() if v[2] == 'HELD-OUT TRANSFER']


def observations():
    """Measured geometric-mean relative abundance for passages 1..6, plus inoculum."""
    c, p, a, prev, nxt, obs3 = inputs()
    cols = {k: [f'p{k}_r{r}' for r in range(N_REPLICATES)] for k in range(1, MAX_PASSAGE + 1)}
    obs = np.column_stack([
        np.exp(np.log(a[cols[k]].values).mean(1)) for k in range(1, MAX_PASSAGE + 1)])
    # the archived three-passage block must be reproduced exactly
    assert np.allclose(obs[:, :3], obs3, atol=0, rtol=0), \
        'passage 1-3 observations differ from the upstream construction'
    return dict(C=np.asarray(c.values, float), P=np.asarray(p.values, float),
                prev=prev, nxt=nxt, inoculum=a.inoculum.values,
                obs=obs, strains=list(c.index.astype(str)),
                resources=list(c.columns.astype(str)))


def _metrics_all(obs, pred):
    out = {}
    npass = pred.shape[1]
    for k in range(npass):
        for name, v in _model.metrics(obs[:, k], pred[:, k]).items():
            out[f'p{k+1}_{name}'] = v
    if npass >= 3:
        out.update(_model.growth_metrics(obs[:, :3], pred[:, :3]))
    return out


def evaluate_matrix(C, P, D=None, passages=MAX_PASSAGE, inoculum=None, supply=None):
    """Refit resources on the frozen protocol, run `passages`, score every endpoint.

    `D` supplies the measured observations and inoculum. `inoculum` and `supply`
    override them for an explicitly labelled model-only synthetic condition; both
    default to the measured values, in which case nothing differs from the frozen
    pipeline except that more passages are run.
    """
    if D is None:
        D = observations()
    C = np.asarray(C, float)
    P = np.asarray(P, float) if supply is None else np.asarray(supply, float)
    active = np.any(C > 0, axis=0)
    info = dict(resources_supplied=int(C.shape[1]), resources_active=int(active.sum()),
                zero_consumption_rows=int((C.sum(1) == 0).sum()),
                failure='', model_converged=False, evaluated=False)
    if not active.any():
        info['failure'] = 'ValueError: No consumed resource remains'
        return info
    inoc = D['inoculum'] if inoculum is None else np.asarray(inoculum, float)
    try:
        import warnings
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter('always', RuntimeWarning)
            r, b, used_b, tr = _model.fit_resources(
                C[:, active], P[:, active], D['prev'].copy(), D['nxt'].copy(), **ARCHIVED)
            pred, fd = _model.predict(C[:, active], P[:, active], r, used_b,
                                      inoc.copy(), passages=passages)
        fit_change = tr[-1]['biomass_relative_change']
        fwd = max(z['fixed_point_relative_residual'] for z in fd)
        info.update(_metrics_all(D['obs'][:, :passages], pred),
                    model_converged=bool(fit_change < 1e-7 and fwd < 1e-4),
                    fit_relative_change=float(fit_change),
                    forward_relative_residual=float(fwd),
                    nonzero_resources=int((r > 0).sum()), fit_iterations=len(tr),
                    numerical_warning_count=len(warns), evaluated=True)
    except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
        info['failure'] = f'{type(exc).__name__}: {exc}'
    return info


def monoculture_null(C, P, D=None, passages=MAX_PASSAGE):
    """The frozen null: normalised monoculture biomass, constant across passages."""
    if D is None:
        D = observations()
    C = np.asarray(C, float); P = np.asarray(P, float)
    active = np.any(C > 0, axis=0)
    r, b, used_b, tr = _model.fit_resources(C[:, active], P[:, active],
                                            D['prev'].copy(), D['nxt'].copy(), **ARCHIVED)
    null = _model.biomass(C[:, active], r, ARCHIVED['biomass_mode'])
    null = null / null.sum()
    out = {}
    for k in range(passages):
        for name, v in _model.metrics(D['obs'][:, k], null).items():
            out[f'p{k+1}_{name}'] = v
    return out


def build_reference_table(out_path):
    """Full-matrix and monoculture-null values for every endpoint, per passage.

    Passages one to three must reproduce the published upstream anchors exactly.
    Passages four to six are computed here for the first time and are labelled as
    newly computed, not published.
    """
    import pandas as pd
    D = observations()
    full = evaluate_matrix(D['C'], D['P'], D)
    null = monoculture_null(D['C'], D['P'], D)
    up = pd.read_csv(upstream()['simulator'] / 'results/baseline_metrics.csv')
    rows = []
    for name, (passage, metric, prov) in ENDPOINTS.items():
        key = name
        pub_full = pub_null = None
        if passage is not None and passage <= 3:
            f = up[(up.protocol == 'archived_code') & (up.passage == passage)]
            n = up[(up.protocol == 'archived_code_monoculture_null') & (up.passage == passage)]
            if len(f):
                pub_full = float(f.iloc[0][metric])
            if len(n) and metric in n.columns:
                v = n.iloc[0][metric]
                pub_null = None if pd.isna(v) else float(v)
        rows.append(dict(
            endpoint=name, passage=passage, metric=metric, provenance=prov,
            full_matrix_value=full.get(key), monoculture_null_value=null.get(key),
            published_full_matrix_value=pub_full, published_null_value=pub_null,
            reproduces_published=(None if pub_full is None else
                                  bool(abs(full[key] - pub_full) < 1e-9)),
            source=('upstream baseline_metrics.csv' if pub_full is not None
                    else 'computed in this package (no published value exists)')))
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


if __name__ == '__main__':
    df = build_reference_table(RESULTS / 'tables/table1_endpoint_reference_values.csv')
    import pandas as pd
    pd.set_option('display.width', 200)
    print(df[['endpoint', 'provenance', 'full_matrix_value', 'monoculture_null_value',
              'published_full_matrix_value', 'reproduces_published']].to_string(index=False))
