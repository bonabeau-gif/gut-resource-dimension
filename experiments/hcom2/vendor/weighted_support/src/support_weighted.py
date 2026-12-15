"""Traffic-aware Bernoulli-logistic support model.

Identical latent form and raw parameter budget to the unweighted model in
logistic_support/src/support_logistic.py. The only change is a
label- and resource-dependent weight on the training cross entropy:

    L = sum_(i,a in TRAIN) w_norm[i,a] * BCE(S[i,a], sigmoid(eta[i,a]))
        + lambda_x ||X||^2 + lambda_y ||Y||^2 + lambda_bias (||row||^2 + ||col||^2)

With alpha = 0 every weight is exactly one and this reduces, bit for bit, to the
unweighted fitter. That parity is asserted in tests/test_parity.py.
"""
import numpy as np
from scipy.optimize import minimize

CLIP = 1e-12


def n_parameters(n, m, k):
    return 1 + n + m + (n + m) * k


def unpack(theta, n, m, k):
    mu = theta[0]
    row = theta[1:1 + n]
    col = theta[1 + n:1 + n + m]
    off = 1 + n + m
    if k == 0:
        return mu, row, col, np.zeros((n, 0)), np.zeros((m, 0))
    x = theta[off:off + n * k].reshape(n, k)
    y = theta[off + n * k:off + n * k + m * k].reshape(m, k)
    return mu, row, col, x, y


def eta_of(theta, n, m, k):
    mu, row, col, x, y = unpack(theta, n, m, k)
    e = mu + row[:, None] + col[None, :]
    if k:
        e = e + x @ y.T
    return e


def _sigmoid(e):
    out = np.empty_like(e)
    pos = e >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-e[pos]))
    ez = np.exp(e[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def probabilities(theta, n, m, k):
    return _sigmoid(eta_of(theta, n, m, k))


def _objective(theta, s, w, k, lam_x, lam_y, lam_bias):
    """w already combines the training mask and the normalised cell cost."""
    n, m = s.shape
    mu, row, col, x, y = unpack(theta, n, m, k)
    e = mu + row[:, None] + col[None, :]
    if k:
        e = e + x @ y.T
    loss = float(np.sum(w * (np.logaddexp(0.0, e) - s * e)))
    p = _sigmoid(e)
    g = w * (p - s)
    grad = np.empty_like(theta)
    grad[0] = g.sum()
    grad[1:1 + n] = g.sum(1) + 2.0 * lam_bias * row
    grad[1 + n:1 + n + m] = g.sum(0) + 2.0 * lam_bias * col
    loss += lam_bias * (float(row @ row) + float(col @ col))
    if k:
        off = 1 + n + m
        grad[off:off + n * k] = (g @ y + 2.0 * lam_x * x).ravel()
        grad[off + n * k:] = (g.T @ x + 2.0 * lam_y * y).ravel()
        loss += lam_x * float(np.sum(x * x)) + lam_y * float(np.sum(y * y))
    return loss, grad


def fit(s, train_mask, k, seed, cell_weight=None, lam_x=1e-3, lam_y=None, lam_bias=1e-4,
        maxiter=5000, maxfun=20000, ftol=1e-12, gtol=1e-8):
    """Fit on TRAIN cells only.

    cell_weight : (n, m) normalised cost per cell, or None for the unweighted model.
                  Values outside train_mask are never read.
    """
    s = np.asarray(s, float)
    mask = np.asarray(train_mask, bool)
    n, m = s.shape
    lam_y = lam_x if lam_y is None else lam_y
    n_train = float(mask.sum())
    if n_train <= 0:
        raise ValueError('Empty training mask')
    if cell_weight is None:
        w = mask.astype(float)
        weight_kind = 'unweighted'
    else:
        cw = np.asarray(cell_weight, float)
        if cw.shape != s.shape:
            raise ValueError('cell_weight shape mismatch')
        w = np.where(mask, cw, 0.0)
        weight_kind = 'weighted'
    # held-out labels must never reach the objective
    s = s * mask
    rate = float((s * mask).sum() / n_train)
    rate = min(max(rate, CLIP), 1.0 - CLIP)
    theta = np.zeros(n_parameters(n, m, k))
    theta[0] = np.log(rate / (1.0 - rate))
    if k:
        rng = np.random.default_rng(seed)
        off = 1 + n + m
        theta[off:off + n * k] = rng.normal(0.0, 0.1, n * k)
        theta[off + n * k:] = rng.normal(0.0, 0.1, m * k)
    res = minimize(_objective, theta, args=(s, w, k, lam_x, lam_y, lam_bias),
                   jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, maxfun=maxfun, ftol=ftol, gtol=gtol, maxls=50))
    p = probabilities(res.x, n, m, k)
    e = eta_of(res.x, n, m, k)
    unweighted_train_nll = float(np.sum(mask * (np.logaddexp(0.0, e) - s * e)) / n_train)
    info = dict(k=int(k), seed=int(seed), lam_x=float(lam_x), lam_y=float(lam_y),
                lam_bias=float(lam_bias), n_train=int(n_train), weight_kind=weight_kind,
                parameters=int(n_parameters(n, m, k)),
                train_nll=unweighted_train_nll,
                weighted_train_objective=float(res.fun),
                penalised_objective=float(res.fun),
                optimizer_converged=bool(res.success), optimizer_status=int(res.status),
                optimizer_message=str(res.message), optimizer_iterations=int(res.nit),
                optimizer_evaluations=int(res.nfev),
                max_abs_gradient=float(np.max(np.abs(res.jac))),
                probability_min=float(p.min()), probability_max=float(p.max()),
                probability_mean=float(p.mean()))
    return p, res.x, info
