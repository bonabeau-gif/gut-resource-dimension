#!/usr/bin/env python3
"""Run hCom2* scientific analyses and tests using included model inputs.

Saved numerical records are immutable; independently executed outputs are written
under experiments/hcom2/results/. The same resource-refitting and ecological
sufficiency conditions apply to every candidate consumption matrix.
"""
import argparse
import subprocess
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'experiments' / 'hcom2'
sys.path.insert(0, str(EXT / 'src'))
import sim
import numpy as np


def outputs():
    for d in ['results', 'results/raw_runs', 'results/audit', 'results/tables',
              'results/figures', 'results/locks']:
        (EXT / d).mkdir(parents=True, exist_ok=True)
    for family in ('logistic_support', 'weighted_support'):
        for sub in ('results', 'results/raw_runs', 'results/tables', 'results/figures'):
            (EXT/'vendor'/family/sub).mkdir(parents=True, exist_ok=True)


def verify():
    import pandas as pd
    c, p = sim.matrices()
    assert c.shape == p.shape == (63, 98)
    assert int((c > 0).sum()) == 2129
    ref = sim.evaluate(c, p)
    assert ref['model_converged'] and ref['sufficient']
    assert abs(ref['p3_log10_rmse'] - 1.696928102678867) < 1e-10
    assert abs(ref['p3_pearson'] - 0.7729526406542129) < 1e-10
    import hashlib
    for line in (EXT / 'SOURCE_CHECKSUMS.sha256').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        assert hashlib.sha256((EXT / relative).read_bytes()).hexdigest() == digest, relative
    files = list((EXT / 'frozen').rglob('*.csv'))
    assert len(files) == 21
    for f in files:
        d = pd.read_csv(f)
        assert len(d), f
    h = pd.read_csv(EXT / 'frozen/hierarchical/table2a_support_holdout.csv')
    assert 5 in set(h['k'])
    t = pd.read_csv(EXT / 'frozen/generalization/table6_additivity_by_error_set_size.csv')
    assert 100 in set(t['n_changed_cells'])
    records = [json.loads(l) for l in (EXT / 'frozen/generalization/storage_sufficiency.jsonl').read_text().splitlines() if l]
    passing = [r for r in records if r['sufficient']]
    best = min(passing, key=lambda r: r['payload_bytes'])
    assert best['payload_bytes'] == 2119
    print('PASS: full baseline, all 21 frozen tables, and storage record')
    print(f"  RMSE={ref['p3_log10_rmse']:.9f}; Pearson={ref['p3_pearson']:.8f}")
    print(f"  best tested sufficient sparse encoding: {best['payload_bytes']} bytes")
    return ref


def fit_support(smoke=False, traffic=False):
    """Re-execute the Bernoulli support / conditional strength models on one
    prespecified matrix-cell split, with identical sampling for weighted and
    unweighted arms. This is a diagnostic rerun, not the 15k-fit parameter grid.
    """
    import support_logistic as sl
    import support_weighted as sw
    import traffic_features as tf
    import strength_conditional as sc
    import reconstruction_policies as rp
    import validation_splits as vs
    import metrics as mt

    c, p = sim.matrices()
    support = c > 0
    train, held = vs.cell_split(c, seed=20261023, holdout_fraction=.2)
    k = 0 if smoke else 5
    maxiter = 40 if smoke else 5000
    common = dict(lam_x=1., lam_y=1., lam_bias=.01, maxiter=maxiter)
    prob, _, info = sl.fit(support.astype(float), train, k, seed=0, **common)
    metric = mt.probabilistic(support, prob, held)
    out = {'support_k': k, 'held_out_nll': metric['nll_per_entry'],
           'held_out_average_precision': metric['average_precision'],
           'optimizer_converged': info['optimizer_converged']}
    if traffic:
        proxies = tf.proxies(c, support, train)
        weight, _ = tf.cell_weights(support, train, proxies['traffic'], alpha=1.0)
        weighted_prob, _, w_info = sw.fit(support.astype(float), train, k, seed=0,
                                         cell_weight=weight, **common)
        weighted_metric = mt.probabilistic(support, weighted_prob, held)
        out['traffic_held_out_nll'] = weighted_metric['nll_per_entry']
        out['traffic_optimizer_converged'] = w_info['optimizer_converged']
    strength, _, _ = sc.fit(c, train & support, k=0 if smoke else 12, seed=0,
                            maxiter=maxiter)
    n_edges = rp.target_edge_count(train, support, c.size)
    shat = rp.density_calibrated(prob, n_edges)
    chat = rp.compose(shat, strength)
    if not smoke:  # an ecological call requires a well-optimized fit
        result = sim.evaluate(chat, p)
        out.update(p3_log10_rmse=result.get('p3_log10_rmse'),
                   retained_improvement=result.get('retained_improvement'),
                   sufficient=result.get('sufficient'))
    print(json.dumps(out, indent=2, allow_nan=False))
    return out


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument('task', choices=['verify', 'smoke', 'support', 'traffic',
                                     'census', 'leverage', 'ecology', 'robustness',
                                     'storage', 'support-matrix-grid', 'support-ecology-grid',
                                     'traffic-screen-grid', 'traffic-ecology-grid',
                                     'traffic-controls'], help='run a frozen-method analysis')
    pa.add_argument('--workers', type=int, default=4,
                    help='processes for full intervention census / robustness')
    args = pa.parse_args()
    if args.task == 'verify':
        verify(); return
    if args.task == 'smoke':
        verify(); fit_support(smoke=True, traffic=True); return
    outputs()
    if args.task in ('support', 'traffic'):
        fit_support(smoke=False, traffic=(args.task == 'traffic'))
    elif args.task == 'census':
        import run_census
        run_census.main(workers=args.workers)
    elif args.task == 'leverage':
        import run_leverage_prediction
        run_leverage_prediction.run()
    elif args.task == 'ecology':
        import run_ecological_consequences
        run_ecological_consequences.run()
    elif args.task == 'robustness':
        import run_robustness
        run_robustness.main(workers=args.workers)
    elif args.task.endswith('-grid') or args.task == 'traffic-controls':
        families = {'support-matrix-grid': ('logistic_support', 'matrix_cv.py'),
                    'support-ecology-grid': ('logistic_support', 'run_ecology.py'),
                    'traffic-screen-grid': ('weighted_support', 'train_evaluate.py'),
                    'traffic-ecology-grid': ('weighted_support', 'run_ecology.py'),
                    'traffic-controls': ('weighted_support', 'controls.py')}
        family, script = families[args.task]
        path = EXT / 'vendor' / family / 'src' / script
        import os
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        subprocess.run([sys.executable, str(path)], cwd=path.parents[1], env=env, check=True)
    elif args.task == 'storage':
        import run_storage_sufficiency
        from paths import RAW, AUDIT
        run_storage_sufficiency.main(RAW/'storage_sufficiency.jsonl', AUDIT/'storage_sufficiency_summary.json')


if __name__ == '__main__':
    main()
