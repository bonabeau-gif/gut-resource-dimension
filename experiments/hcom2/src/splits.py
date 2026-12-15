"""Blocked held-out protocols for Section 2.3, reported separately and never merged."""
import numpy as np

PROTOCOLS = ('entry_blocked', 'strain_blocked', 'resource_blocked')


def entry_blocked(n, n_folds=5, seed=0, strata=None):
    """Repeated stratified masks over cells. Within-matrix generalization only."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n, int) if strata is None else np.asarray(strata, int)
    fold = np.empty(n, int)
    for b in np.unique(s):
        idx = np.nonzero(s == b)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return [(np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]) for f in range(n_folds)]


def grouped(groups, n_folds=5, seed=0):
    """Leave whole groups out: entire strains, or entire resources."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    assign = {uniq[order[i]]: i % n_folds for i in range(len(uniq))}
    fold = np.array([assign[x] for x in g])
    return [(np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]) for f in range(n_folds)]


def make(protocol, cells, strain_of, resource_of, n_folds=5, seed=0, strata=None):
    n = len(cells)
    if protocol == 'entry_blocked':
        return entry_blocked(n, n_folds, seed, strata)
    if protocol == 'strain_blocked':
        return grouped(strain_of, n_folds, seed)
    if protocol == 'resource_blocked':
        return grouped(resource_of, n_folds, seed)
    raise ValueError(protocol)
