"""Support-generation policies and composition into a full consumption matrix.

C_hat[i,a] = S_hat[i,a] * M[i,a], with S_hat binary. The expectation P * M is a
dense soft-support control, kept strictly separate because it abolishes the
ecological meaning of an absent link.

Held-out cells never contribute to the density target: `density_calibrated`
takes its edge count from the training cells only, except in the disclosed
full-data Tier A setting where every cell is a training cell.
"""
import numpy as np

POLICIES = ('density_calibrated', 'threshold_0.5', 'bernoulli_sample')


def density_calibrated(p, n_edges):
    """Highest-probability cells, as many as the training density implies.

    Ties are broken by flattened row-major index so the result is deterministic.
    """
    p = np.asarray(p, float)
    n_edges = int(n_edges)
    flat = p.ravel()
    order = np.lexsort((np.arange(flat.size), -flat))
    s = np.zeros(flat.size, bool)
    s[order[:n_edges]] = True
    return s.reshape(p.shape)


def threshold_half(p):
    return np.asarray(p, float) >= 0.5


def bernoulli_sample(p, seed):
    rng = np.random.default_rng(seed)
    return rng.random(np.shape(p)) < np.asarray(p, float)


def target_edge_count(train_mask, support, total_cells):
    """Edge count implied by the training density, rounded to the nearest cell."""
    train_mask = np.asarray(train_mask, bool)
    density = float(np.asarray(support, bool)[train_mask].mean())
    return int(round(density * total_cells))


def generate(p, policy, n_edges=None, seed=None):
    if policy == 'density_calibrated':
        if n_edges is None:
            raise ValueError('density_calibrated needs an edge count')
        return density_calibrated(p, n_edges)
    if policy == 'threshold_0.5':
        return threshold_half(p)
    if policy == 'bernoulli_sample':
        if seed is None:
            raise ValueError('bernoulli_sample needs a seed')
        return bernoulli_sample(p, seed)
    raise ValueError('Unknown policy ' + str(policy))


def compose(s_hat, strengths):
    """Full consumption matrix. Absent links are exactly zero, never epsilon."""
    s_hat = np.asarray(s_hat, bool)
    m = np.asarray(strengths, float)
    c_hat = np.where(s_hat, m, 0.0)
    if not np.isfinite(c_hat).all():
        raise ValueError('Nonfinite reconstructed consumption')
    if (c_hat < 0).any():
        raise ValueError('Negative reconstructed consumption')
    return c_hat


def soft_support(p, strengths):
    """Dense control: expected consumption. Not a support reconstruction."""
    return np.asarray(p, float) * np.asarray(strengths, float)
