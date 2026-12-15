"""Stage 2: confirmatory ecological factorial, Tier A and Tier B.

The simulator, the independent resource refit and the frozen sufficiency rule all come
from the upstream packages through `adapter.py`. Nothing here substitutes them.

Selection of alpha, ridge, thresholds and the strength ridge happened upstream of this
module on development or inner-training cells; no passage-three outcome enters any
fitting or selection step.
"""
import json, time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import adapter as ad
import traffic_features as tf
import support_weighted as sw
import calibration as cal
import strength_regularized as sr
from train_evaluate import fit_arm, cost_vector

CFG = ad.config()
SM, SP, POL, EG = CFG['support_model'], CFG['splits'], CFG['policies'], CFG['ecology_grid']
INNER_FRACTION = 0.2
INNER_SEED = 70001
DET_POLICIES = ('threshold_0.5', 'density_calibrated',
                'dev_threshold_unweighted', 'dev_threshold_traffic', 'dev_adaptive_traffic')


def _matrix():
    c, p = ad.consumption()
    return c.values, p.values


@lru_cache(maxsize=1)
def _selection():
    d = json.loads(((ad.RESULTS / 'selected_hyperparameters.json') if (ad.RESULTS / 'selected_hyperparameters.json').exists() else (ad.ROOT / 'config/frozen_selection.json')).read_text())
    ridge = {tuple(k.split('|')): v for k, v in d['ridge'].items()}
    ridge = {(a, float(al), int(k)): float(v) for (a, al, k), v in ridge.items()}
    alpha = {(r['arm'], int(r['k'])): float(r['alpha']) for r in d['alpha']}
    return ridge, alpha


def inner_split(train, seed):
    """Carve an inner validation set out of the TRAINING cells only."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(train.ravel())
    n_val = int(round(INNER_FRACTION * idx.size))
    val = np.zeros(train.size, bool)
    val[rng.choice(idx, size=n_val, replace=False)] = True
    val = val.reshape(train.shape)
    return train & ~val, val


def strength_cache_path(tier, split_seed, km, seed, variant):
    return ad.RAW / f'strength_{variant}_{tier}_s{split_seed}_k{km}_seed{seed}.npz'


def precompute_strengths(workers=8, smoke=False):
    """Regularised strengths are selected by inner folds, so they are cached once per
    (tier, split, kM, seed) and reused across every support arm."""
    import strength_conditional as scm
    cv, _ = _matrix()
    kms = EG['k_strength'] if not smoke else [0]
    jobs = []
    for km in kms:
        for seed in range(CFG['support_model']['ecology_seeds_tier_a'] if not smoke else 1):
            jobs.append(('A', 0, km, seed))
        for sd in (SP['test_split_seeds'] if not smoke else SP['test_split_seeds'][:1]):
            for seed in range(CFG['support_model']['ecology_seeds_tier_b_per_split'] if not smoke else 1):
                jobs.append(('B', sd, km, seed))
    todo = [j for j in jobs if not strength_cache_path(j[0], j[1], j[2], j[3], 'regularized').exists()]
    print(f'  regularised strength cache: {len(jobs) - len(todo)} present, {len(todo)} to build', flush=True)
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, _ in enumerate(ex.map(_strength_job, todo, chunksize=1), 1):
                if i % 25 == 0:
                    print(f'    {i}/{len(todo)}, {time.time()-t0:.0f}s', flush=True)
        print(f'    done in {time.time()-t0:.0f}s', flush=True)


def _strength_job(args):
    tier, split_seed, km, seed = args
    with threadpool_limits(limits=1):
        cv, _ = _matrix()
        train = ad.observed_mask(cv) if tier == 'A' else ad.cell_split(cv, split_seed, SP['holdout_fraction'])[0]
        m, theta, info = sr.fit_selected(cv, train, km, seed,
                                         ridge_grid=tuple(CFG['strength_model']['ridge_grid']),
                                         n_folds=CFG['strength_model']['inner_folds'])
        np.savez_compressed(strength_cache_path(tier, split_seed, km, seed, 'regularized'),
                            strengths=m, selected_regularization=info['selected_regularization'],
                            parameters=info['parameters'],
                            positive_edge_mse=info['positive_edge_mse'])
        return True


def _load_regularized(tier, split_seed, km, seed):
    d = np.load(strength_cache_path(tier, split_seed, km, seed, 'regularized'))
    return (d['strengths'], dict(parameters=int(d['parameters']),
                                 selected_regularization=float(d['selected_regularization']),
                                 positive_edge_mse=float(d['positive_edge_mse']),
                                 strength_variant='regularized'))


def _evaluate(cv, pv, c_hat, s_hat, base, train_cost, high, test):
    s = cv > 0
    allc = np.ones(cv.shape, bool)
    row = dict(base)
    row.update(ad.geometry(c_hat))
    row.update({'support_' + k: v for k, v in ad._mt.binary(s, s_hat, allc).items()})
    fp_all = (~s) & np.asarray(s_hat, bool)
    row['fp_traffic_burden_train_proxy'] = float(np.broadcast_to(train_cost, cv.shape)[fp_all].sum())
    row['fp_high_traffic'] = int((fp_all & high[None, :]).sum())
    row['fp_low_traffic'] = int((fp_all & ~high[None, :]).sum())
    if test.any():
        row.update({'test_support_' + k: v for k, v in ad._mt.binary(s, s_hat, test).items()})
        fp_test = test & fp_all
        row['test_fp_traffic_burden_train_proxy'] = float(
            np.broadcast_to(train_cost, cv.shape)[fp_test].sum())
        row['test_fp_high_traffic'] = int((fp_test & high[None, :]).sum())
        row['test_fp_low_traffic'] = int((fp_test & ~high[None, :]).sum())
    row['generated_edges'] = int(np.asarray(s_hat, bool).sum())
    row['empty_rows'] = int((np.asarray(s_hat, bool).sum(1) == 0).sum())
    row['empty_cols'] = int((np.asarray(s_hat, bool).sum(0) == 0).sum())
    row.update(ad.simulate(c_hat, pv))
    return row


def _task(args):
    tier, split_seed, arm, km, strength_variant, seed, n_draws = args
    with threadpool_limits(limits=1):
        import strength_conditional as scm
        import reconstruction_policies as rp
        cv, pv = _matrix()
        s = cv > 0
        ridge, alpha_map = _selection()
        out = []
        for k in (EG['k_support']):
            alpha = alpha_map[(arm, k)]
            lam = ridge[(arm, alpha, k)]
            train, test = (ad.observed_mask(cv), np.zeros(cv.shape, bool)) if tier == 'A' \
                else ad.cell_split(cv, split_seed, SP['holdout_fraction'])
            train_cost, _ = cost_vector(cv, train, 'traffic')
            high = tf.high_traffic_mask(train_cost, 0.8)
            # thresholds and calibration from an inner split of the TRAINING cells
            inner_tr, inner_val = inner_split(train, INNER_SEED + seed)
            p_inner, _, _, cost_inner = fit_arm(cv, inner_tr, arm, alpha, k, seed, lam)
            cal_map = cal.fit_temperature(p_inner, s.astype(float), inner_val)
            thr_u = cal.select_global_threshold(p_inner, s, inner_val, cost_inner, 0.0)
            thr_t = cal.select_global_threshold(p_inner, s, inner_val, cost_inner, 1.0)
            adp = cal.select_adaptive_threshold(p_inner, s, inner_val, cost_inner, 1.0)
            # final support fit on all training cells
            p, theta, s_info, cost = fit_arm(cv, train, arm, alpha, k, seed, lam)
            # strengths
            if strength_variant == 'original':
                m, _, m_info = sr.fit_original(cv, train, km, seed,
                                               regularization=CFG['strength_model']['original_regularization'])
            else:
                m, m_info = _load_regularized(tier, split_seed, km, seed)
            n_edges = rp.target_edge_count(train, s, cv.size)
            policy_params = dict(threshold_0_5=0, density_calibrated=0,
                                 dev_threshold_unweighted=thr_u['parameters'],
                                 dev_threshold_traffic=thr_t['parameters'],
                                 dev_adaptive_traffic=adp['parameters'])
            base = dict(tier=tier, split_seed=split_seed, arm=arm, alpha=alpha, lam=lam,
                        ks=k, km=km, strength_variant=strength_variant, seed=seed,
                        support_parameters=s_info['parameters'],
                        strength_parameters=m_info['parameters'],
                        calibration_parameters=cal_map['parameters'],
                        total_parameters=s_info['parameters'] + m_info['parameters'],
                        support_optimizer_converged=s_info['optimizer_converged'],
                        train_support_nll=s_info['train_nll'],
                        train_strength_mse=m_info['positive_edge_mse'],
                        selected_strength_regularization=m_info.get('selected_regularization'),
                        density_target_edges=n_edges,
                        density_target_source=('observed global edge count disclosed to the model'
                                               if tier == 'A' else 'training-cell density only'),
                        dev_threshold_unweighted=thr_u['threshold'],
                        dev_threshold_traffic=thr_t['threshold'],
                        dev_adaptive_g0=adp['g0'], dev_adaptive_g1=adp['g1'],
                        calibration_a=cal_map['a'], calibration_b=cal_map['b'])
            if test.any():
                base.update({'holdout_' + a: b for a, b in
                             ad._mt.probabilistic(s.astype(float), p, test).items()})
                q = cal.apply_temperature(p, cal_map)
                base.update({'holdout_calibrated_' + a: b for a, b in
                             ad._mt.probabilistic(s.astype(float), q, test).items()})
                base.update({'holdout_strength_' + a: b for a, b in
                             ad._mt.strength_error(cv, m, test).items()})
            masks = {
                'threshold_0.5': p >= 0.5,
                'density_calibrated': rp.density_calibrated(p, n_edges),
                'dev_threshold_unweighted': p >= thr_u['threshold'],
                'dev_threshold_traffic': p >= thr_t['threshold'],
                'dev_adaptive_traffic': cal.adaptive_mask(p, adp, cost),
            }
            for pol, mask in masks.items():
                row = dict(base, policy=pol, draw=-1,
                           policy_parameters=policy_params[pol.replace('.', '_')])
                out.append(_evaluate(cv, pv, rp.compose(mask, m), mask, row, train_cost, high, test))
            for d in range(n_draws):
                sd = POL['bernoulli_seed_base'] + 1000 * seed + d
                mask = rp.bernoulli_sample(p, sd)
                row = dict(base, policy='bernoulli_sample', draw=d, draw_seed=sd,
                           policy_parameters=0)
                out.append(_evaluate(cv, pv, rp.compose(mask, m), mask, row, train_cost, high, test))
        return out


def _run(jobs, workers, label):
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, chunk in enumerate(ex.map(_task, jobs, chunksize=1), 1):
            rows.extend(chunk)
            if i % 20 == 0:
                print(f'  {label} {i}/{len(jobs)} jobs, {len(rows)} runs, {time.time()-t0:.0f}s', flush=True)
    print(f'  {label} done: {len(jobs)} jobs, {len(rows)} runs, {time.time()-t0:.0f}s', flush=True)
    return pd.DataFrame(rows)


def main(workers=8, smoke=False):
    combos = [tuple(c) for c in EG['arm_strength_combinations']] if not smoke \
        else [('unweighted', 'original'), ('traffic', 'original')]
    kms = EG['k_strength'] if not smoke else [0]
    draws = POL['bernoulli_draws'] if not smoke else 2
    seeds_a = range(SM['ecology_seeds_tier_a'] if not smoke else 1)
    seeds_b = range(SM['ecology_seeds_tier_b_per_split'] if not smoke else 1)
    test_seeds = SP['test_split_seeds'] if not smoke else SP['test_split_seeds'][:1]

    print('Caching regularised strength models', flush=True)
    precompute_strengths(workers=workers, smoke=smoke)

    print('Tier A: complete-data description', flush=True)
    jobs = [('A', 0, arm, km, sv, sd, draws) for (arm, sv) in combos for km in kms for sd in seeds_a]
    a = _run(jobs, workers, 'tierA')
    a.to_csv(ad.RAW / 'ecology_tier_a.csv', index=False)

    print('Tier B: genuine missing-cell prediction', flush=True)
    jobs = [('B', sp, arm, km, sv, sd, draws) for sp in test_seeds
            for (arm, sv) in combos for km in kms for sd in seeds_b]
    b = _run(jobs, workers, 'tierB')
    b.to_csv(ad.RAW / 'ecology_tier_b.csv', index=False)
    return a, b


if __name__ == '__main__':
    import sys
    main(smoke='--smoke' in sys.argv)
