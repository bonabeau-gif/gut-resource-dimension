"""Stage 0 parity gate and Stage 1 matrix-only screen.

No passage-three outcome is read anywhere in this module.
"""
import json, time, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import adapter as ad
import traffic_features as tf
import support_weighted as sw
import calibration as cal
import strength_regularized as sr

CFG = ad.config()
SM, TP, SP, POL = CFG['support_model'], CFG['traffic_proxy'], CFG['splits'], CFG['policies']
ARMS = SM['arms']
ALPHAS = SM['alpha_grid']
KS = SM['k_grid']
RIDGE = SM['ridge_grid']
PERM = tf.frozen_permutations(CFG['matrix']['resources'], SM['permutations_shortlist'],
                              SM['permutation_seed'])


def _matrix():
    c, p = ad.consumption()
    return c.values, p.values


def _masks(kind, split_seed, cv):
    if kind == 'full':
        train = ad.observed_mask(cv)
        return train, np.zeros_like(train)
    return ad.cell_split(cv, split_seed, SP['holdout_fraction'])


def cost_vector(cv, train, arm, perm_index=0):
    """Training-only resource cost for one arm. `unweighted` returns a flat vector."""
    pr = tf.proxies(cv, cv > 0, train,
                    permutation=PERM[perm_index] if arm == 'traffic_permuted' else None)
    if arm in ('unweighted', 'constant'):
        return pr['constant'], pr
    if arm == 'degree':
        return pr['degree'], pr
    if arm == 'traffic':
        return pr['traffic'], pr
    if arm == 'traffic_permuted':
        return pr['traffic_permuted'], pr
    raise ValueError(arm)


def fit_arm(cv, train, arm, alpha, k, seed, lam, perm_index=0):
    s = (cv > 0).astype(float)
    if arm == 'unweighted' or alpha == 0:
        weight = None
        winfo = dict(weight_kind='unweighted')
        cost = np.ones(cv.shape[1])
    else:
        cost, _ = cost_vector(cv, train, arm, perm_index)
        weight, winfo = tf.cell_weights(cv > 0, train, cost, alpha)
    p, theta, info = sw.fit(s, train, k, seed, cell_weight=weight, lam_x=lam, lam_y=lam,
                            lam_bias=SM['lambda_bias'], maxiter=SM['max_iterations'],
                            maxfun=SM['max_function_evaluations'],
                            ftol=SM['ftol'], gtol=SM['gtol'])
    info.update({'weight_' + a: b for a, b in winfo.items() if a != 'weight_kind'})
    return p, theta, info, cost


def _screen_job(args):
    phase, split_seed, arm, alpha, k, lam = args
    with threadpool_limits(limits=1):
        cv, _ = _matrix()
        s = cv > 0
        train, test = _masks('cell', split_seed, cv)
        # the evaluation-time traffic proxy is the TRAINING one, as required in Tier B
        train_cost, pr = cost_vector(cv, train, 'traffic')
        high = tf.high_traffic_mask(train_cost, 0.8)
        rows = []
        for init in range(SM['screening_inits']):
            p, theta, info, cost = fit_arm(cv, train, arm, alpha, k, init, lam)
            row = dict(phase=phase, split_seed=split_seed, arm=arm, alpha=alpha,
                       lam=lam, init=init, **info)
            row.update({'test_' + a: b for a, b in ad._mt.probabilistic(s.astype(float), p, test).items()})
            # decision-quality diagnostics on held-out cells, thresholds fixed a priori
            for pol, mask in (('threshold_0.5', p >= 0.5),
                              ('density_calibrated',
                               ad._rp.density_calibrated(p, ad._rp.target_edge_count(train, s, cv.size)))):
                b = ad._mt.binary(s, mask, test)
                row.update({f'{pol}_' + a: v for a, v in b.items()
                            if a in ('tp', 'fp', 'fn', 'precision', 'recall', 'jaccard')})
                fp_cells = test & (~s) & mask
                row[f'{pol}_fp_traffic_burden'] = float(
                    (np.broadcast_to(train_cost, cv.shape)[fp_cells]).sum())
                row[f'{pol}_fp_high_traffic'] = int((fp_cells & high[None, :]).sum())
                row[f'{pol}_fp_low_traffic'] = int((fp_cells & ~high[None, :]).sum())
            rows.append(row)
        return rows


def _run(jobs, fn, workers, label):
    out, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, chunk in enumerate(ex.map(fn, jobs, chunksize=2), 1):
            out.extend(chunk)
            if i % 100 == 0:
                print(f'  {label} {i}/{len(jobs)} jobs, {len(out)} fits, {time.time()-t0:.0f}s', flush=True)
    print(f'  {label} done: {len(jobs)} jobs, {len(out)} fits, {time.time()-t0:.0f}s', flush=True)
    return pd.DataFrame(out)


def _grid():
    """(arm, alpha) combinations. alpha = 0 is the unweighted arm and appears once."""
    combos = [('unweighted', 0.0)]
    for arm in ARMS:
        if arm == 'unweighted':
            continue
        for a in ALPHAS:
            if a == 0:
                continue
            combos.append((arm, float(a)))
    return combos


def select_ridge(dev):
    """Lowest mean development unweighted NLL, per arm, alpha and support dimension."""
    best_init = dev.loc[dev.groupby(['arm', 'alpha', 'k', 'lam', 'split_seed']).penalised_objective.idxmin()]
    agg = best_init.groupby(['arm', 'alpha', 'k', 'lam']).test_nll_per_entry.mean().reset_index()
    chosen = agg.loc[agg.groupby(['arm', 'alpha', 'k']).test_nll_per_entry.idxmin()]
    return {(r.arm, float(r.alpha), int(r.k)): float(r.lam) for r in chosen.itertuples()}, agg


def select_alpha(dev, chosen_lam):
    """Per arm and support dimension, the alpha with the lowest development
    traffic-weighted false-positive burden among those within 0.01 nats per cell of
    that arm's best development NLL. Never consults an ecological outcome."""
    rows = []
    for (arm, alpha, k), lam in chosen_lam.items():
        sub = dev[(dev.arm == arm) & (dev.alpha == alpha) & (dev.k == k) & (dev.lam == lam)]
        sel = sub.loc[sub.groupby('split_seed').penalised_objective.idxmin()]
        rows.append(dict(arm=arm, alpha=alpha, k=k, lam=lam,
                         dev_nll=float(sel.test_nll_per_entry.mean()),
                         dev_fp_burden=float(sel['threshold_0.5_fp_traffic_burden'].mean()),
                         dev_fp=float(sel['threshold_0.5_fp'].mean())))
    t = pd.DataFrame(rows)
    picks = []
    for (arm, k), g in t.groupby(['arm', 'k']):
        if arm == 'unweighted':
            picks.append(dict(arm=arm, k=k, alpha=0.0, rule='unweighted reference'))
            continue
        floor = g.dev_nll.min()
        ok = g[g.dev_nll <= floor + 0.01]
        pick = ok.loc[ok.dev_fp_burden.idxmin()]
        picks.append(dict(arm=arm, k=int(k), alpha=float(pick.alpha),
                          rule='min development FP traffic burden within 0.01 nats of the arm best'))
    return pd.DataFrame(picks), t


def main(workers=8, smoke=False):
    ad.RAW.mkdir(parents=True, exist_ok=True)
    ad.TABLES.mkdir(parents=True, exist_ok=True)
    combos = _grid() if not smoke else [('unweighted', 0.0), ('traffic', 1.0)]
    ks = KS if not smoke else [0, 8]
    ridge = RIDGE if not smoke else [1.0]
    dev_seeds = SP['development_split_seeds'] if not smoke else SP['development_split_seeds'][:1]
    test_seeds = SP['test_split_seeds'] if not smoke else SP['test_split_seeds'][:1]

    print('Stage 1a: development splits, ridge and alpha selection', flush=True)
    jobs = [('dev', sd, arm, a, k, lam) for sd in dev_seeds for (arm, a) in combos
            for k in ks for lam in ridge]
    dev = _run(jobs, _screen_job, workers, 'dev')
    dev.to_csv(ad.RAW / 'screen_development.csv', index=False)
    chosen_lam, lam_trace = select_ridge(dev)
    lam_trace.to_csv(ad.RAW / 'screen_ridge_selection.csv', index=False)
    alpha_pick, alpha_trace = select_alpha(dev, chosen_lam)
    alpha_trace.to_csv(ad.RAW / 'screen_alpha_trace.csv', index=False)
    alpha_pick.to_csv(ad.RAW / 'screen_alpha_selection.csv', index=False)
    ad.save_json(ad.RESULTS / 'selected_hyperparameters.json',
                 dict(ridge={f'{a}|{al}|{k}': v for (a, al, k), v in chosen_lam.items()},
                      alpha=[{k: (float(v) if k == 'alpha' else v) for k, v in r.items()}
                             for r in alpha_pick.to_dict('records')],
                      rule_ridge='lowest mean development unweighted Bernoulli NLL per cell',
                      rule_alpha='lowest development traffic-weighted FP burden within 0.01 nats of the arm best',
                      ecological_outcomes_used='none'))
    print('  selected alphas:', {(r['arm'], r['k']): r['alpha'] for r in alpha_pick.to_dict('records')}, flush=True)

    print('Stage 1b: test splits with frozen hyperparameters', flush=True)
    jobs = [('test', sd, arm, a, k, chosen_lam[(arm, a, k)])
            for sd in test_seeds for (arm, a) in combos for k in ks]
    test = _run(jobs, _screen_job, workers, 'test')
    test.to_csv(ad.RAW / 'screen_test.csv', index=False)

    print('Stage 1c: complete-data fits for Tier A', flush=True)
    jobs = [('full', 0, arm, a, k, chosen_lam[(arm, a, k)]) for (arm, a) in combos for k in ks]
    full = _run(jobs, _screen_job, workers, 'full')
    full.to_csv(ad.RAW / 'screen_fulldata.csv', index=False)
    return dev, test, full, chosen_lam, alpha_pick


if __name__ == '__main__':
    import sys
    main(smoke='--smoke' in sys.argv)
