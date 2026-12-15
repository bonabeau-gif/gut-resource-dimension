"""Secondary experiment: regularise the conditional positive-strength model.

The original model used a fixed ridge of 1e-6 and overfitted badly: training
positive-edge MSE fell by two orders of magnitude across the latent grid while
held-out error on true positives rose. Here the ridge is selected on inner held-out
POSITIVE cells carved out of the training partition, never on outer test cells and
never on any ecological outcome.
"""
import numpy as np
import strength_conditional as sc

RIDGE_GRID = (1e-6, 1e-4, 1e-3, 1e-2)


def inner_positive_folds(c, train_mask, n_folds, seed):
    """Split the TRAINING positive cells into folds for ridge selection."""
    pos = np.flatnonzero((train_mask & (np.asarray(c, float) > 0)).ravel())
    rng = np.random.default_rng(seed)
    order = rng.permutation(pos)
    return [np.sort(f) for f in np.array_split(order, n_folds)]


def select_ridge(c, train_mask, k, seed, ridge_grid=RIDGE_GRID, n_folds=3,
                 inner_seed=4242, **fit_kwargs):
    """Pick the ridge by mean inner held-out positive RMSE; return it with the trace."""
    c = np.asarray(c, float)
    folds = inner_positive_folds(c, train_mask, n_folds, inner_seed + seed)
    trace = []
    for reg in ridge_grid:
        errs = []
        for f in folds:
            inner_train = np.asarray(train_mask, bool) & (c > 0)
            inner_train.ravel()[f] = False
            if not inner_train.any():
                continue
            m, _, _ = sc.fit(c, inner_train, k, seed, regularization=reg, **fit_kwargs)
            held = np.zeros(c.size, bool); held[f] = True
            held = held.reshape(c.shape)
            errs.append(float(np.sqrt(np.mean((c[held] - m[held]) ** 2))))
        trace.append(dict(regularization=float(reg), inner_rmse=float(np.mean(errs)),
                          folds=len(errs)))
    best = min(trace, key=lambda r: r['inner_rmse'])
    return float(best['regularization']), trace


def fit_selected(c, train_mask, k, seed, ridge_grid=RIDGE_GRID, n_folds=3, **fit_kwargs):
    """Fit at the inner-selected ridge on all training positive cells."""
    reg, trace = select_ridge(c, train_mask, k, seed, ridge_grid, n_folds, **fit_kwargs)
    fit_mask = np.asarray(train_mask, bool) & (np.asarray(c, float) > 0)
    m, theta, info = sc.fit(c, fit_mask, k, seed, regularization=reg, **fit_kwargs)
    info['selected_regularization'] = reg
    info['ridge_grid'] = list(map(float, ridge_grid))
    info['inner_selection_trace'] = trace
    info['strength_variant'] = 'regularized'
    return m, theta, info


def fit_original(c, train_mask, k, seed, regularization=1e-6, **fit_kwargs):
    """Exact baseline parity with the original package."""
    fit_mask = np.asarray(train_mask, bool) & (np.asarray(c, float) > 0)
    m, theta, info = sc.fit(c, fit_mask, k, seed, regularization=regularization, **fit_kwargs)
    info['selected_regularization'] = float(regularization)
    info['strength_variant'] = 'original'
    return m, theta, info
