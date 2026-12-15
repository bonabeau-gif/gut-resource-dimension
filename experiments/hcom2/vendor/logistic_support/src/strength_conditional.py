"""Latent-strength model for positive consumption magnitudes.

M[i,a] = sigmoid(alpha[i] + beta[a] + u[i,:] @ v[a,:])

The deposited hCom2* consumption matrix lies in (0,1) (minimum positive entry
1.5575e-05, maximum 0.999895), so a sigmoid link is on the measured scale and no
inverse transform is needed before the ecological simulator.

Fitting uses ONLY cells in `fit_mask`, which must be a subset of the cells whose
positive magnitude is legitimately observable in the current split. With
fit_mask = (C > 0) this reproduces, bit for bit, the oracle fixed-support model
in simulation_bridge/scripts/support_model.py. That parity is
asserted in tests/test_baseline_parity.py.
"""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr


def n_parameters(n, m, k):
    return (n + m) * (1 + k)


def unpack(theta, n, m, k):
    alpha = theta[:n]
    beta = theta[n:n + m]
    off = n + m
    if k == 0:
        return alpha, beta, np.zeros((n, 0)), np.zeros((m, 0))
    u = theta[off:off + n * k].reshape(n, k)
    v = theta[off + n * k:off + n * k + m * k].reshape(m, k)
    return alpha, beta, u, v


def dense(theta, n, m, k):
    """Predicted strength for every cell, independent of any support mask."""
    alpha, beta, u, v = unpack(theta, n, m, k)
    e = alpha[:, None] + beta[None, :]
    if k:
        e = e + u @ v.T
    return expit(e)


def _objective(theta, c, mask, k, regularization):
    n, m = c.shape
    alpha, beta, u, v = unpack(theta, n, m, k)
    e = alpha[:, None] + beta[None, :]
    if k:
        e = e + u @ v.T
    fitted = expit(e)
    residual = (fitted - c) * mask
    denom = mask.sum()
    loss = float(np.sum(residual * residual) / denom + regularization * np.dot(theta, theta))
    g = 2 * residual * fitted * (1 - fitted) / denom
    parts = [g.sum(1), g.sum(0)]
    if k:
        parts += [(g @ v).ravel(), (g.T @ u).ravel()]
    grad = np.concatenate(parts) + 2 * regularization * theta
    return loss, grad


def fit(c, fit_mask, k, seed, regularization=1e-6, epsilon=1e-6,
        maxiter=5000, maxfun=20000, ftol=1e-12, gtol=1e-8):
    c = np.asarray(c, float)
    mask = np.asarray(fit_mask, bool)
    n, m = c.shape
    if not mask.any():
        raise ValueError('Empty strength fit mask')
    target = c.copy()
    target[mask] = np.clip(target[mask], epsilon, 1 - epsilon)
    counts = mask.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        row_mean = np.where(counts > 0, (c * mask).sum(1) / np.maximum(counts, 1), np.nan)
    global_mean = float((c * mask).sum() / mask.sum())
    row_mean = np.where(np.isfinite(row_mean), row_mean, global_mean)
    alpha = logit(np.clip(row_mean, epsilon, 1 - epsilon))
    beta = np.zeros(m)
    rng = np.random.default_rng(seed)
    pieces = [alpha, beta]
    if k:
        pieces.append(rng.normal(0, .1, (n, k)).ravel())
        pieces.append(rng.normal(0, .1, (m, k)).ravel())
    theta = np.concatenate(pieces)
    res = minimize(_objective, theta, args=(target, mask, k, regularization), jac=True,
                   method='L-BFGS-B',
                   options=dict(maxiter=maxiter, maxfun=maxfun, ftol=ftol, gtol=gtol, maxls=50))
    pred = dense(res.x, n, m, k)
    obs = c[mask]
    fit_hat = pred[mask]
    info = dict(k=int(k), seed=int(seed), fit_cells=int(mask.sum()),
                parameters=int(n_parameters(n, m, k)),
                positive_edge_mse=float(np.mean((obs - fit_hat) ** 2)),
                positive_edge_pearson=float(pearsonr(obs, fit_hat).statistic) if mask.sum() > 2 else float('nan'),
                positive_edge_spearman=float(spearmanr(obs, fit_hat).statistic) if mask.sum() > 2 else float('nan'),
                optimizer_converged=bool(res.success), optimizer_status=int(res.status),
                optimizer_message=str(res.message), optimizer_iterations=int(res.nit),
                optimizer_evaluations=int(res.nfev),
                penalised_loss=float(res.fun), max_abs_gradient=float(np.max(np.abs(res.jac))),
                min_strength=float(pred.min()), max_strength=float(pred.max()))
    return pred, res.x, info
