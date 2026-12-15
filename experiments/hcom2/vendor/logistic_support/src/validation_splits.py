"""Frozen matrix-cell splits and row/column stress tests.

Every cell of the deposited 63 x 98 matrix is observed, so `observed` is all
True. The code still carries an explicit observed mask so that a future matrix
with genuinely missing measurements stays missing and is never recoded to zero.
"""
import numpy as np


def observed_mask(c):
    """True where a 0/1 label legitimately exists. Nonfinite stays missing."""
    return np.isfinite(np.asarray(c, float))


def cell_split(c, seed, holdout_fraction=0.2):
    """Stratified holdout of matrix cells. Returns (train_mask, test_mask)."""
    c = np.asarray(c, float)
    obs = observed_mask(c)
    s = (c > 0) & obs
    rng = np.random.default_rng(seed)
    test = np.zeros(c.shape, bool)
    for label in (False, True):
        idx = np.flatnonzero((s.ravel() == label) & obs.ravel())
        n_out = int(round(holdout_fraction * idx.size))
        chosen = rng.choice(idx, size=n_out, replace=False)
        test.ravel()[chosen] = True
    train = obs & ~test
    return train, test


def row_holdout(c, seed, observed_fraction=0.5, n_rows=6):
    """Few-shot strain holdout.

    A free row embedding cannot be inferred for a never-seen strain, so a
    prespecified fraction of each held-out strain's cells is revealed for
    training and the remainder is scored. This is few-shot adaptation, not
    inductive prediction for an unmeasured strain.
    """
    return _axis_holdout(c, seed, observed_fraction, n_rows, axis=0)


def column_holdout(c, seed, observed_fraction=0.5, n_cols=10):
    """Few-shot resource holdout; same caveat as row_holdout."""
    return _axis_holdout(c, seed, observed_fraction, n_cols, axis=1)


def _axis_holdout(c, seed, observed_fraction, n_units, axis):
    c = np.asarray(c, float)
    obs = observed_mask(c)
    rng = np.random.default_rng(seed)
    size = c.shape[axis]
    units = np.sort(rng.choice(size, size=n_units, replace=False))
    test = np.zeros(c.shape, bool)
    for u in units:
        sel = (slice(None), u) if axis == 1 else (u, slice(None))
        idx = np.flatnonzero(obs[sel])
        n_keep = int(round(observed_fraction * idx.size))
        hidden = rng.permutation(idx)[n_keep:]
        block = np.zeros(c.shape[1 - axis], bool)
        block[hidden] = True
        if axis == 0:
            test[u, :] = block
        else:
            test[:, u] = block
    train = obs & ~test
    return train, test, units


def describe(c, train, test):
    c = np.asarray(c, float)
    s = (c > 0)
    return dict(train_cells=int(train.sum()), test_cells=int(test.sum()),
                train_positives=int((s & train).sum()), test_positives=int((s & test).sum()),
                train_density=float(s[train].mean()), test_prevalence=float(s[test].mean()),
                overlap=int((train & test).sum()))
