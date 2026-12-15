"""Functional evaluation of hierarchical reconstructions in the frozen hCom2* benchmark.

Two tiers, never merged:
  Tier A  complete-data description: the candidate sees the same complete C that
          ordinary NMF saw. The passage-three outcome is NOT an external holdout.
  Tier B  missing-link prediction: the candidate sees only the training cells of
          a frozen matrix-cell split and must predict the withheld links.

Selection of optimizer seeds and hyperparameters never uses a passage-three
outcome. Every run is logged, including failures.
"""
import json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ecological_adapter import ROOT, RAW, TABLES, config, inputs, simulate, geometry, references, save_json
import support_logistic as sl
import strength_conditional as sc
import validation_splits as vs
import reconstruction_policies as rp
import metrics as mt

CFG = config()
SM, TM, SP, AB = CFG['support_model'], CFG['strength_model'], CFG['splits'], CFG['ablations']
LAMBDA = {int(k): float(v) for k, v in
          json.loads(((ROOT / 'results/selected_hyperparameters.json') if (ROOT / 'results/selected_hyperparameters.json').exists() else (ROOT / 'config/frozen_selection.json')).read_text())['lambda_by_k'].items()}
N_DRAWS_A = CFG['bernoulli_draws']
N_DRAWS_B = 10
SEEDS_A = CFG['ablations']['shortlist_optimizer_seeds']
SEEDS_B = 5


def _data():
    c, p = inputs()[0], inputs()[1]
    return c.values, p.values


def _fit_pair(cv, train, ks, km, seed):
    s = (cv > 0).astype(float)
    p_hat, _, s_info = sl.fit(s, train, ks, seed, lam_x=LAMBDA[ks], lam_y=LAMBDA[ks],
                              lam_bias=SM['lambda_bias'], maxiter=SM['max_iterations'],
                              maxfun=SM['max_function_evaluations'], ftol=SM['ftol'], gtol=SM['gtol'])
    fit_mask = train & (cv > 0)
    m_hat, _, m_info = sc.fit(cv, fit_mask, km, seed, regularization=TM['regularization'],
                              epsilon=TM['clip_epsilon'], maxiter=TM['max_iterations'],
                              maxfun=TM['max_function_evaluations'], ftol=TM['ftol'], gtol=TM['gtol'])
    return p_hat, m_hat, s_info, m_info


def _evaluate(cv, pv, c_hat, s_hat, base):
    """Geometry + ecology + support agreement for one reconstructed matrix."""
    s = cv > 0
    allcells = np.ones(cv.shape, bool)
    row = dict(base)
    row.update(geometry(c_hat))
    row.update({'support_' + k: v for k, v in mt.binary(s, s_hat, allcells).items()})
    row.update({'struct_' + k: v for k, v in mt.support_structure(s, s_hat).items()})
    row.update({'recon_' + k: v for k, v in mt.matrix_error(cv, c_hat, allcells).items()})
    row['generated_edges'] = int(np.asarray(s_hat, bool).sum())
    row['empty_rows'] = int((np.asarray(s_hat, bool).sum(1) == 0).sum())
    row['empty_cols'] = int((np.asarray(s_hat, bool).sum(0) == 0).sum())
    row.update(simulate(c_hat, pv))
    return row


def _task(args):
    tier, split_seed, ks, km, seed, n_draws = args
    with threadpool_limits(limits=1):
        cv, pv = _data()
        s = cv > 0
        if tier == 'A':
            train = vs.observed_mask(cv)
            test = np.zeros_like(train)
        else:
            train, test = vs.cell_split(cv, split_seed, SP['holdout_fraction'])
        p_hat, m_hat, s_info, m_info = _fit_pair(cv, train, ks, km, seed)
        n_edges = rp.target_edge_count(train, s, cv.size)
        base = dict(tier=tier, split_seed=split_seed, ks=ks, km=km, seed=seed,
                    support_parameters=s_info['parameters'], strength_parameters=m_info['parameters'],
                    total_parameters=s_info['parameters'] + m_info['parameters'],
                    support_optimizer_converged=s_info['optimizer_converged'],
                    strength_optimizer_converged=m_info['optimizer_converged'],
                    train_support_nll=s_info['train_nll'], train_strength_mse=m_info['positive_edge_mse'],
                    density_target_edges=n_edges,
                    density_target_source=('observed global edge count disclosed to the model'
                                           if tier == 'A' else 'training-cell density only'))
        if test.any():
            base.update({'holdout_' + k: v for k, v in mt.probabilistic(s.astype(float), p_hat, test).items()})
            base.update({'holdout_strength_' + k: v for k, v in mt.strength_error(cv, m_hat, test).items()})
        out = []
        for policy in ('density_calibrated', 'threshold_0.5'):
            s_hat = rp.generate(p_hat, policy, n_edges=n_edges)
            out.append(_evaluate(cv, pv, rp.compose(s_hat, m_hat), s_hat,
                                 dict(base, policy=policy, draw=-1)))
        for d in range(n_draws):
            seed_d = CFG['bernoulli_seed_base'] + 1000 * seed + d
            s_hat = rp.generate(p_hat, 'bernoulli_sample', seed=seed_d)
            out.append(_evaluate(cv, pv, rp.compose(s_hat, m_hat), s_hat,
                                 dict(base, policy='bernoulli_sample', draw=d, draw_seed=seed_d)))
        # dense soft-support control, labelled separately
        soft = rp.soft_support(p_hat, m_hat)
        row = dict(base, policy='soft_support_control', draw=-1)
        row.update(geometry(soft))
        row.update({'recon_' + k: v for k, v in mt.matrix_error(cv, soft, np.ones(cv.shape, bool)).items()})
        row.update(simulate(soft, pv))
        row['generated_edges'] = int(soft.size)
        out.append(row)
        # learned support with oracle strengths on true-positive predicted edges
        s_hat = rp.generate(p_hat, 'density_calibrated', n_edges=n_edges)
        hybrid = np.where(s_hat & s, cv, np.where(s_hat, m_hat, 0.0))
        out.append(_evaluate(cv, pv, hybrid, s_hat,
                             dict(base, policy='learned_support_oracle_tp_strengths', draw=-1)))
        return out


def _run(jobs, workers, label):
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, chunk in enumerate(ex.map(_task, jobs, chunksize=1), 1):
            rows.extend(chunk)
            if i % 25 == 0:
                print(f'  {label} {i}/{len(jobs)} fits, {len(rows)} runs, {time.time()-t0:.0f}s', flush=True)
    print(f'  {label} done: {len(jobs)} fits, {len(rows)} runs, {time.time()-t0:.0f}s', flush=True)
    return pd.DataFrame(rows)


def main(workers=8, smoke=False):
    ks_list = AB['shortlist_support_k'] if not smoke else [0, 8]
    km_list = AB['shortlist_strength_k'] if not smoke else [0]
    seeds_a = range(SEEDS_A if not smoke else 1)
    seeds_b = range(SEEDS_B if not smoke else 1)
    test_seeds = SP['test_split_seeds'] if not smoke else SP['test_split_seeds'][:1]
    draws_a = N_DRAWS_A if not smoke else 2
    draws_b = N_DRAWS_B if not smoke else 2

    print('Tier A: complete-data description', flush=True)
    jobs = [('A', 0, ks, km, s, draws_a) for ks in ks_list for km in km_list for s in seeds_a]
    a = _run(jobs, workers, 'tierA')
    a.to_csv(RAW / 'ecology_tier_a.csv', index=False)

    print('Tier B: missing-link prediction', flush=True)
    jobs = [('B', sd, ks, km, s, draws_b)
            for sd in test_seeds for ks in ks_list for km in km_list for s in seeds_b]
    b = _run(jobs, workers, 'tierB')
    b.to_csv(RAW / 'ecology_tier_b.csv', index=False)
    print('wrote', RAW / 'ecology_tier_a.csv', RAW / 'ecology_tier_b.csv')
    return a, b


if __name__ == '__main__':
    import sys
    main(smoke='--smoke' in sys.argv)
