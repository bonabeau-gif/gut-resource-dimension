"""Score calibration and decision thresholds, fitted on inner/development cells only.

Weighting the training loss by a resource cost changes the fitted decision scores, so
raw sigmoid outputs are no longer guaranteed to be calibrated Bernoulli
probabilities. Everything here is fitted on cells the outer test split never sees and
is then applied unchanged.
"""
import numpy as np
from scipy.optimize import minimize_scalar, minimize

# Prespecified cost of a false positive relative to a false negative in the DECISION
# loss. 0 is plain misclassification; 1 charges a spurious link in proportion to the
# training traffic proxy of its resource. Frozen in PROTOCOL.md.
POLICY_ALPHA = {'dev_threshold_unweighted': 0.0,
                'dev_threshold_traffic': 1.0,
                'dev_adaptive_traffic': 1.0}
GRID = np.linspace(0.02, 0.98, 97)


def logit(p, clip=1e-12):
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    return np.log(p / (1 - p))


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_temperature(p, s, mask):
    """Platt scaling: q = sigmoid(a * logit(p) + b), fitted by maximum likelihood.

    Two parameters, counted in the reported budget. Fitted only on `mask`.
    """
    z = logit(p)[mask]
    y = np.asarray(s, float)[mask]

    def nll(ab):
        a, b = ab
        e = a * z + b
        return float(np.mean(np.logaddexp(0.0, e) - y * e))

    res = minimize(nll, np.array([1.0, 0.0]), method='Nelder-Mead',
                   options=dict(xatol=1e-8, fatol=1e-12, maxiter=4000))
    return dict(a=float(res.x[0]), b=float(res.x[1]), parameters=2,
                converged=bool(res.success), dev_nll=float(res.fun))


def apply_temperature(p, cal):
    return sigmoid(cal['a'] * logit(p) + cal['b'])


def decision_loss(s, predicted, mask, cost, alpha):
    """Resource-weighted 0/1 loss per evaluated cell.

    A false positive on resource a costs 1 + alpha * t[a]; a false negative costs 1.
    """
    y = np.asarray(s, bool)
    z = np.asarray(predicted, bool)
    t = np.asarray(cost, float)
    fp_cost = (1.0 + alpha * t)[None, :] * (~y & z)
    fn_cost = (y & ~z).astype(float)
    tot = (fp_cost + fn_cost)[mask]
    return float(tot.mean())


def select_global_threshold(p, s, mask, cost, alpha, grid=GRID):
    """Single threshold minimising the decision loss on the given (inner) cells."""
    losses = [decision_loss(s, p >= g, mask, cost, alpha) for g in grid]
    i = int(np.argmin(losses))
    return dict(threshold=float(grid[i]), dev_loss=float(losses[i]), parameters=1,
                alpha=float(alpha), grid_size=len(grid))


def select_adaptive_threshold(p, s, mask, cost, alpha):
    """Resource-adaptive rule with TWO parameters, not 98 free thresholds.

        logit(threshold[a]) = g0 + g1 * t[a]

    A positive g1 raises the bar on high-traffic resources. Fitted by a coarse grid
    then local refinement on the inner cells only.
    """
    t = np.asarray(cost, float)

    def loss(g):
        thr = sigmoid(g[0] + g[1] * t)
        return decision_loss(s, p >= thr[None, :], mask, cost, alpha)

    best = None
    for g0 in np.linspace(-2.0, 2.0, 17):
        for g1 in np.linspace(-1.5, 1.5, 13):
            v = loss(np.array([g0, g1]))
            if best is None or v < best[1]:
                best = (np.array([g0, g1]), v)
    res = minimize(loss, best[0], method='Nelder-Mead',
                   options=dict(xatol=1e-4, fatol=1e-10, maxiter=2000))
    g = res.x if res.fun <= best[1] else best[0]
    thr = sigmoid(g[0] + g[1] * t)
    return dict(g0=float(g[0]), g1=float(g[1]), parameters=2, alpha=float(alpha),
                dev_loss=float(min(res.fun, best[1])),
                threshold_min=float(thr.min()), threshold_max=float(thr.max()))


def adaptive_mask(p, rule, cost):
    t = np.asarray(cost, float)
    thr = sigmoid(rule['g0'] + rule['g1'] * t)
    return np.asarray(p, float) >= thr[None, :]
