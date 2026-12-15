"""Section 3: proposal policies that never receive a truth-correction oracle.

A policy turns predicted support probabilities, and optionally predicted leverage,
into a complete proposed support. It may use probabilities, predicted leverage and
training-only priors. It may **not** inspect whether any proposed cell is correct,
read the reference support, or score a candidate against the simulator.

Every policy therefore accepts `true_support`, `true_error_flags` and
`ecological_scorer` and ignores them. They are present in the signature so the
anti-leak test can pass tripwires for them and prove by execution that the
policy never reads them. Ground truth enters only in post hoc scoring, after the
proposal is frozen.

Contrast with the archived `constrained_repair`: there the candidate set came from
`error_cells(s_hat, S)` and the correction value came from `S`, so no archived
ranker was deployable. Here no policy is shown an error list at all; each builds a
whole support from predictions.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import upstream

_U = upstream()
if str(_U['logistic'] / 'src') not in sys.path:
    sys.path.insert(0, str(_U['logistic'] / 'src'))
import reconstruction_policies as _rp

LEVERAGE_POLICIES = ('leverage_weighted_proposal', 'leverage_tail_protected')
DEPLOYABLE_POLICIES = (('threshold_0.5', 'density_calibrated', 'random_proposal',
                        'structural_proxy_proposal') + LEVERAGE_POLICIES
                       + tuple(f'permuted:{x}' for x in LEVERAGE_POLICIES))
# a policy whose ranking signal is itself outcome-derived is separated, not hidden
ORACLE_POLICIES = ('measured_leverage_proposal',)


def _topk_mask(score, k, shape):
    flat = np.asarray(score, float).ravel()
    k = int(max(0, min(k, flat.size)))
    out = np.zeros(flat.size, bool)
    if k:
        # deterministic tie-breaking by flattened index
        order = np.lexsort((np.arange(flat.size), -flat))
        out[order[:k]] = True
    return out.reshape(shape)


def propose(policy, p_support, predicted_leverage=None, n_edges=None, seed=0,
            strata=None, training_prior=None,
            true_support=None, true_error_flags=None, ecological_scorer=None,
            leverage_weight=0.5, tail_fraction=0.05):
    """A complete proposed support. `true_*` and `ecological_scorer` are ignored."""
    del true_support, true_error_flags, ecological_scorer   # never read
    p = np.asarray(p_support, float)
    shape = p.shape
    if n_edges is None:
        n_edges = int(round(p.sum()))
    rng = np.random.default_rng(seed)

    if policy == 'threshold_0.5':
        return p >= 0.5
    if policy == 'density_calibrated':
        return np.asarray(_rp.density_calibrated(p, int(n_edges)), bool).reshape(shape)
    if policy == 'random_proposal':
        return _topk_mask(rng.random(p.size), n_edges, shape)
    if policy == 'structural_proxy_proposal':
        prior = (np.asarray(training_prior, float) if training_prior is not None
                 else np.zeros(shape))
        return _topk_mask(prior, n_edges, shape)

    if predicted_leverage is None:
        raise ValueError(f'policy {policy!r} needs predicted_leverage')
    lev = np.asarray(predicted_leverage, float)

    def _z(x):
        x = np.asarray(x, float)
        sd = x.std()
        return (x - x.mean()) / (sd if sd > 0 else 1.0)

    if policy == 'leverage_weighted_proposal':
        # rank cells by probability tilted toward high predicted leverage
        return _topk_mask(_z(p) + leverage_weight * _z(lev), n_edges, shape)
    if policy == 'leverage_tail_protected':
        # keep the density policy, but reserve the top predicted-leverage tail
        base = np.asarray(_rp.density_calibrated(p, int(n_edges)), bool).reshape(shape)
        k_tail = int(round(tail_fraction * n_edges))
        tail = _topk_mask(lev, k_tail, shape)
        out = base | tail
        excess = int(out.sum()) - int(n_edges)
        if excess > 0:
            droppable = out & ~tail
            sc = np.where(droppable, p, np.inf)
            drop = _topk_mask(-sc, excess, shape) & droppable
            out = out & ~drop
        return out
    if policy.startswith('permuted:'):
        # destroy the link identity of the leverage signal while holding its
        # distribution fixed inside strata defined on training data only, then run
        # the *same* downstream policy, so the control is matched arm for arm
        inner = policy.split(':', 1)[1]
        s = (np.zeros(p.size, int) if strata is None
             else np.asarray(strata, int).ravel())
        perm = lev.ravel().copy()
        for b in np.unique(s):
            idx = np.nonzero(s == b)[0]
            perm[idx] = perm[rng.permutation(idx)]
        return propose(inner, p, predicted_leverage=perm.reshape(shape),
                       n_edges=n_edges, seed=seed, strata=strata,
                       training_prior=training_prior,
                       leverage_weight=leverage_weight, tail_fraction=tail_fraction)
    if policy == 'measured_leverage_proposal':
        # RETROSPECTIVE upper bound: the ranking signal is the measured census
        return _topk_mask(_z(p) + leverage_weight * _z(lev), n_edges, shape)
    raise ValueError(f'unknown policy {policy!r}')
