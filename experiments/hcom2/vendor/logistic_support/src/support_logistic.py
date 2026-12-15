"""Bernoulli-logistic latent-factor model of the binary consumption support.

SiGMoiD-inspired: a sample-feature logistic factorization of binary data, in the
spirit of Zhao, Plata & Dixit (2021), PLOS Comput Biol 17:e1009275. It is NOT a
replication of that paper's super-statistical maximum-entropy estimator. The
differences are explicit: a global offset plus free row and column biases, ridge
penalties on factors and biases, and direct L-BFGS-B maximum-penalised-
likelihood estimation rather than the original iterative scheme.
"""
import numpy as np
from scipy.optimize import minimize

CLIP = 1e-12


def n_parameters(n, m, k):
    """Raw fitted coefficient count, before identifiability constraints."""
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


def probabilities(theta, n, m, k):
    """Elementwise sigmoid of eta, computed without overflow."""
    e = eta_of(theta, n, m, k)
    out = np.empty_like(e)
    pos = e >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-e[pos]))
    ez = np.exp(e[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _objective(theta, s, w, k, lam_x, lam_y, lam_bias, n_train):
    n, m = s.shape
    mu, row, col, x, y = unpack(theta, n, m, k)
    e = mu + row[:, None] + col[None, :]
    if k:
        e = e + x @ y.T
    # mean binary cross entropy over TRAIN cells, stable form
    bce = np.logaddexp(0.0, e) - s * e
    loss = float(np.sum(w * bce))
    p = np.empty_like(e)
    pos = e >= 0
    p[pos] = 1.0 / (1.0 + np.exp(-e[pos]))
    ez = np.exp(e[~pos])
    p[~pos] = ez / (1.0 + ez)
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


def fit(s, train_mask, k, seed, lam_x=1e-3, lam_y=None, lam_bias=1e-4,
        maxiter=5000, maxfun=20000, ftol=1e-12, gtol=1e-8):
    """Fit on TRAIN cells only.

    s          : (n, m) binary support, values outside train_mask are never read
    train_mask : (n, m) boolean, True where the 0/1 label is available for fitting
    k          : latent dimension; k = 0 gives the bias-only model
    """
    s = np.asarray(s, float)
    w = np.asarray(train_mask, bool).astype(float)
    n, m = s.shape
    lam_y = lam_x if lam_y is None else lam_y
    n_train = float(w.sum())
    if n_train <= 0:
        raise ValueError('Empty training mask')
    # the masked support must not leak: zero the held-out labels before fitting
    s = s * w
    rate = float((s * w).sum() / n_train)
    rate = min(max(rate, CLIP), 1.0 - CLIP)
    theta = np.zeros(n_parameters(n, m, k))
    theta[0] = np.log(rate / (1.0 - rate))
    if k:
        rng = np.random.default_rng(seed)
        off = 1 + n + m
        theta[off:off + n * k] = rng.normal(0.0, 0.1, n * k)
        theta[off + n * k:] = rng.normal(0.0, 0.1, m * k)
    res = minimize(_objective, theta, args=(s, w, k, lam_x, lam_y, lam_bias, n_train),
                   jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, maxfun=maxfun, ftol=ftol, gtol=gtol, maxls=50))
    p = probabilities(res.x, n, m, k)
    info = dict(k=int(k), seed=int(seed), lam_x=float(lam_x), lam_y=float(lam_y),
                lam_bias=float(lam_bias), n_train=int(n_train),
                parameters=int(n_parameters(n, m, k)),
                train_nll=float(np.sum(w * (np.logaddexp(0.0, eta_of(res.x, n, m, k)) - s * eta_of(res.x, n, m, k))) / n_train),
                penalised_objective=float(res.fun),
                optimizer_converged=bool(res.success), optimizer_status=int(res.status),
                optimizer_message=str(res.message), optimizer_iterations=int(res.nit),
                optimizer_evaluations=int(res.nfev),
                max_abs_gradient=float(np.max(np.abs(res.jac))),
                probability_min=float(p.min()), probability_max=float(p.max()))
    return p, res.x, info


def bernoulli_nll(s, p, mask, clip=CLIP):
    """Mean negative log likelihood per evaluated cell, with reported clipping."""
    s = np.asarray(s, float)[mask]
    q = np.clip(np.asarray(p, float)[mask], clip, 1.0 - clip)
    return float(-np.mean(s * np.log(q) + (1.0 - s) * np.log(1.0 - q)))
