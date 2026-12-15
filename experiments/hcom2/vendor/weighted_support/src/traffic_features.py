"""Per-resource exposure proxies computed from TRAINING cells only.

These are coverage-adjusted sums over the measured consumption matrix. They are a
proxy for how exposed a resource is to competition, NOT a measurement of physical
metabolic flux, and they are never derived from passage-three abundances, fitted
resource concentrations or any simulator output.
"""
import numpy as np

EPS = 1e-12
CLIP_MAX = 4.0


def observed_statistics(c, support, observed, eps=EPS):
    """Training-only per-resource statistics.

    c         : (n, m) consumption, read ONLY at cells where `observed` is True
    support   : (n, m) binary support, read ONLY where `observed` is True
    observed  : (n, m) boolean training mask
    """
    c = np.asarray(c, float)
    s = np.asarray(support, bool)
    o = np.asarray(observed, bool)
    n_strains = c.shape[0]
    observed_degree = (o & s).sum(0).astype(float)
    observed_traffic = np.where(o, c, 0.0).sum(0)
    coverage = o.sum(0) / float(n_strains)
    denom = np.maximum(coverage, eps)
    return dict(observed_degree=observed_degree, observed_traffic=observed_traffic,
                coverage=coverage,
                traffic_hat=observed_traffic / denom,
                degree_hat=observed_degree / denom)


def normalised_cost(raw, clip_max=CLIP_MAX):
    """t[a] = clip(log1p(raw) / mean_a(log1p(raw)), 0, clip_max).

    The clip constant and the mean are properties of the training partition only.
    If the mean is zero (every resource unobserved or all-zero) the proxy falls back
    to a flat vector of ones, which makes the weighted objective identical to the
    unweighted one rather than undefined.
    """
    raw = np.asarray(raw, float)
    lg = np.log1p(np.maximum(raw, 0.0))
    mean = float(lg.mean())
    if not np.isfinite(mean) or mean <= 0:
        return np.ones_like(lg), dict(fallback=True, mean_log1p=mean, clip_max=clip_max)
    t = np.clip(lg / mean, 0.0, clip_max)
    return t, dict(fallback=False, mean_log1p=mean, clip_max=clip_max,
                   clipped_resources=int((lg / mean > clip_max).sum()))


def proxies(c, support, observed, permutation=None, clip_max=CLIP_MAX):
    """All prespecified per-resource cost vectors, plus their diagnostics."""
    stats = observed_statistics(c, support, observed)
    t_traffic, d_traffic = normalised_cost(stats['traffic_hat'], clip_max)
    t_degree, d_degree = normalised_cost(stats['degree_hat'], clip_max)
    out = dict(traffic=t_traffic, degree=t_degree,
               constant=np.ones_like(t_traffic),
               diagnostics=dict(traffic=d_traffic, degree=d_degree), statistics=stats)
    if permutation is not None:
        out['traffic_permuted'] = t_traffic[np.asarray(permutation)]
    return out


def frozen_permutations(m, n_perm, seed):
    """Permutations of the resource index, frozen by seed and never data-dependent."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(m) for _ in range(n_perm)]


def cell_weights(support, observed, cost, alpha):
    """Label-dependent cost, normalised so the mean TRAINING weight is exactly one.

        w[i,a] = 1                  where S == 1
               = 1 + alpha * t[a]   where S == 0

    Only training cells enter the normalisation, so held-out cells can never move it.
    """
    s = np.asarray(support, bool)
    o = np.asarray(observed, bool)
    t = np.asarray(cost, float)
    w = np.where(s, 1.0, 1.0 + float(alpha) * t[None, :])
    mean_train = float(w[o].mean())
    if not np.isfinite(mean_train) or mean_train <= 0:
        raise ValueError('Degenerate training weight normalisation')
    w = w / mean_train
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Nonfinite or nonpositive cell weight')
    return w, dict(mean_training_weight_before_normalisation=mean_train,
                   min_weight=float(w.min()), max_weight=float(w.max()),
                   mean_training_weight_after=float(w[o].mean()))


def high_traffic_mask(cost, quantile=0.8):
    """Resources in the top traffic quantile, defined from the training proxy."""
    t = np.asarray(cost, float)
    cut = np.quantile(t, quantile)
    return t >= cut
