"""Stage 1+2 leakage-free matrix validation (specification section 5).

The primary endpoint here is probabilistic out-of-sample support performance.
No passage-three outcome is read anywhere in this module.
"""
import itertools, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ecological_adapter import ROOT, RAW, TABLES, config, inputs, save_json
import support_logistic as sl
import strength_conditional as sc
import validation_splits as vs
import reconstruction_policies as rp
import metrics as mt

CFG = config()
SM = CFG['support_model']
TM = CFG['strength_model']
SP = CFG['splits']


def _matrix():
    c, p = inputs()[0], inputs()[1]
    return c.values, p.values


def _support_job(args):
    kind, split_seed, k, lam, init, extra = args
    with threadpool_limits(limits=1):
        cv, _ = _matrix()
        s = (cv > 0).astype(float)
        if kind == 'cell':
            train, test = vs.cell_split(cv, split_seed, SP['holdout_fraction'])
        elif kind == 'full':
            train = vs.observed_mask(cv); test = np.zeros_like(train)
        elif kind == 'row':
            train, test, _ = vs.row_holdout(cv, split_seed, SP['few_shot_observed_fraction'])
        else:
            train, test, _ = vs.column_holdout(cv, split_seed, SP['few_shot_observed_fraction'])
        p_hat, theta, info = sl.fit(s, train, k, init, lam_x=lam, lam_y=lam,
                                    lam_bias=SM['lambda_bias'], maxiter=SM['max_iterations'],
                                    maxfun=SM['max_function_evaluations'],
                                    ftol=SM['ftol'], gtol=SM['gtol'])
        row = dict(kind=kind, split_seed=split_seed, init=init, **info)
        row['train_nll_penalised'] = info['penalised_objective']
        if test.any():
            row.update({'test_' + a: b for a, b in mt.probabilistic(s, p_hat, test).items()})
        return row


def _strength_job(args):
    kind, split_seed, k, init = args
    with threadpool_limits(limits=1):
        cv, _ = _matrix()
        if kind == 'cell':
            train, test = vs.cell_split(cv, split_seed, SP['holdout_fraction'])
        else:
            train = vs.observed_mask(cv); test = np.zeros_like(train)
        fit_mask = train & (cv > 0)
        m_hat, theta, info = sc.fit(cv, fit_mask, k, init, regularization=TM['regularization'],
                                    epsilon=TM['clip_epsilon'], maxiter=TM['max_iterations'],
                                    maxfun=TM['max_function_evaluations'],
                                    ftol=TM['ftol'], gtol=TM['gtol'])
        row = dict(kind=kind, split_seed=split_seed, init=init, **info)
        if test.any():
            row.update({'test_' + a: b for a, b in mt.strength_error(cv, m_hat, test).items()})
        return row


def _run(jobs, fn, workers=8, label=''):
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(fn, jobs, chunksize=4), 1):
            out.append(row)
            if i % 200 == 0:
                print(f'  {label} {i}/{len(jobs)}  {time.time()-t0:.0f}s', flush=True)
    print(f'  {label} done {len(out)} runs in {time.time()-t0:.0f}s', flush=True)
    return pd.DataFrame(out)


def select_lambda(dev):
    """Per kS, pick the init by TRAIN objective, then the lambda by dev-split NLL."""
    best_init = dev.loc[dev.groupby(['k', 'lam_x', 'split_seed']).train_nll_penalised.idxmin()]
    agg = best_init.groupby(['k', 'lam_x']).test_nll_per_entry.mean().reset_index()
    chosen = agg.loc[agg.groupby('k').test_nll_per_entry.idxmin()].set_index('k').lam_x.to_dict()
    return chosen, agg


def main(workers=8, smoke=False):
    RAW.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    ks = SM['k_grid'] if not smoke else [0, 2]
    lams = SM['lambda_grid'] if not smoke else [1e-3]
    inits = range(SM['screening_inits'] if not smoke else 2)
    dev_seeds = SP['development_split_seeds'] if not smoke else SP['development_split_seeds'][:1]
    test_seeds = SP['test_split_seeds'] if not smoke else SP['test_split_seeds'][:1]

    print('A. hyperparameter selection on development splits', flush=True)
    jobs = [('cell', sd, k, lam, i, None)
            for sd in dev_seeds for k in ks for lam in lams for i in inits]
    dev = _run(jobs, _support_job, workers, 'dev')
    dev.to_csv(RAW / 'support_development_runs.csv', index=False)
    chosen, agg = select_lambda(dev)
    agg.to_csv(RAW / 'support_lambda_selection.csv', index=False)
    save_json(ROOT / 'results/selected_hyperparameters.json',
              dict(rule='init by training penalised objective, lambda by mean development-split '
                        'held-out Bernoulli NLL; test splits never used for tuning',
                   lambda_by_k={str(k): float(v) for k, v in chosen.items()}))
    print('  selected lambda by k:', {k: float(v) for k, v in chosen.items()}, flush=True)

    print('B. test splits with frozen hyperparameters', flush=True)
    jobs = [('cell', sd, k, chosen[k], i, None)
            for sd in test_seeds for k in ks for i in inits]
    test = _run(jobs, _support_job, workers, 'test')
    test.to_csv(RAW / 'support_test_runs.csv', index=False)

    print('C. full-data support fits for the description tier', flush=True)
    jobs = [('full', 0, k, chosen[k], i, None)
            for k in ks for i in range(SM['shortlist_inits'] if not smoke else 2)]
    full = _run(jobs, _support_job, workers, 'full')
    full.to_csv(RAW / 'support_fulldata_runs.csv', index=False)

    print('D. conditional strength model', flush=True)
    kms = TM['k_grid'] if not smoke else [0, 3]
    jobs = [('cell', sd, k, i) for sd in test_seeds for k in kms for i in inits]
    strength = _run(jobs, _strength_job, workers, 'strength-cv')
    strength.to_csv(RAW / 'strength_test_runs.csv', index=False)
    jobs = [('full', 0, k, i) for k in kms for i in range(SM['shortlist_inits'] if not smoke else 2)]
    strength_full = _run(jobs, _strength_job, workers, 'strength-full')
    strength_full.to_csv(RAW / 'strength_fulldata_runs.csv', index=False)

    print('E. few-shot strain and resource holdouts', flush=True)
    jobs = ([('row', SP['strain_holdout_seed'], k, chosen[k], i, None) for k in ks for i in inits]
            + [('col', SP['resource_holdout_seed'], k, chosen[k], i, None) for k in ks for i in inits])
    stress = _run(jobs, _support_job, workers, 'stress')
    stress.to_csv(RAW / 'support_stress_runs.csv', index=False)

    summarise(test, strength, stress)
    return chosen


def summarise(test, strength, stress):
    sel = test.loc[test.groupby(['k', 'split_seed']).train_nll_penalised.idxmin()]
    cols = ['test_nll_per_entry', 'test_brier', 'test_auroc', 'test_average_precision', 'test_ece']
    t = sel.groupby('k').agg({**{c: ['mean', 'std'] for c in cols},
                              'parameters': 'first', 'lam_x': 'first',
                              'optimizer_converged': 'mean'})
    t.columns = ['_'.join(c).strip('_') for c in t.columns]
    t = t.rename(columns={'parameters_first': 'parameters', 'lam_x_first': 'lam_x',
                          'optimizer_converged_mean': 'fraction_optimizer_converged'}).reset_index()
    base = float(t.loc[t.k == 0, 'test_nll_per_entry_mean'].iloc[0])
    t['nll_improvement_over_bias_only'] = base - t['test_nll_per_entry_mean']
    t.to_csv(TABLES / 'table2a_support_holdout.csv', index=False)

    ssel = strength.loc[strength.groupby(['k', 'split_seed']).positive_edge_mse.idxmin()]
    scols = ['test_rmse', 'test_mae', 'test_log10_rmse', 'test_pearson', 'positive_edge_mse']
    s = ssel.groupby('k').agg({**{c: ['mean', 'std'] for c in scols if c in ssel},
                               'parameters': 'first', 'optimizer_converged': 'mean'})
    s.columns = ['_'.join(c).strip('_') for c in s.columns]
    s = s.rename(columns={'parameters_first': 'parameters',
                          'optimizer_converged_mean': 'fraction_optimizer_converged'})
    s.reset_index().to_csv(TABLES / 'table2b_strength_holdout.csv', index=False)

    xsel = stress.loc[stress.groupby(['kind', 'k']).train_nll_penalised.idxmin()]
    xsel[['kind', 'k', 'parameters', 'test_cells', 'test_prevalence', 'test_nll_per_entry',
          'test_auroc', 'test_average_precision']].to_csv(TABLES / 'table2c_stress_holdout.csv', index=False)
    print(t[['k', 'parameters', 'lam_x', 'test_nll_per_entry_mean', 'test_auroc_mean',
             'test_average_precision_mean', 'test_ece_mean']].to_string(index=False))


if __name__ == '__main__':
    import sys
    main(smoke='--smoke' in sys.argv)
