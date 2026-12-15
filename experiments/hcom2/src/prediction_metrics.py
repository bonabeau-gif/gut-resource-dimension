"""Section 2.4: metrics for high-leverage identification.

Spearman is computed only after numerically negligible effects are collapsed to a
single tie class, because the bulk of measured per-link effects sit at or below
the solver resolution and their sign is not stable. Precision and recall are
reported against the exact prevalence of the tail being predicted, never against
a 0.5 baseline.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

ZERO_FLOOR = 1e-4          # prespecified in AUDIT_CORRECTIONS.md, gate 0.4
TOP_FRACTIONS = (0.01, 0.05, 0.10)


def floor_effects(effects, floor=ZERO_FLOOR):
    e = np.asarray(effects, float).copy()
    e[np.abs(e) <= floor] = 0.0
    return e


def positive_damage(effects, floor=ZERO_FLOOR):
    return np.maximum(floor_effects(effects, floor), 0.0)


def tail_labels(damage, fraction):
    """Top-`fraction` membership by damage, with ties at the cut excluded from the
    positive class so prevalence is exact and never inflated by zeros."""
    d = np.asarray(damage, float)
    k = int(max(1, round(fraction * len(d))))
    thr = np.sort(d)[::-1][k - 1]
    if thr <= 0:
        return (d > 0)
    return d >= thr


def precision_at_k(y_true, score, k):
    y = np.asarray(y_true, bool)
    s = np.asarray(score, float)
    k = int(max(1, min(k, len(s))))
    order = np.lexsort((np.arange(len(s)), -s))[:k]
    return float(y[order].mean())


def recall_at_k(y_true, score, k):
    y = np.asarray(y_true, bool)
    if y.sum() == 0:
        return None
    s = np.asarray(score, float)
    k = int(max(1, min(k, len(s))))
    order = np.lexsort((np.arange(len(s)), -s))[:k]
    return float(y[order].sum() / y.sum())


def tied_spearman(y_effect, score, floor=ZERO_FLOOR):
    """Spearman after collapsing negligible effects into one tie class."""
    e = floor_effects(y_effect, floor)
    s = np.asarray(score, float)
    # Spearman is undefined if either side is constant, which happens whenever a
    # fold's effects are all sub-floor or the model is a constant null.
    if len(e) < 3 or np.all(e == e[0]) or np.all(s == s[0]):
        return None
    r = spearmanr(e, s)
    return None if not np.isfinite(r.statistic) else float(r.statistic)


def evaluate(y_effect, score, floor=ZERO_FLOOR, fractions=TOP_FRACTIONS,
             matched_baseline=None):
    """All Section 2.4 metrics for one held-out set."""
    y_effect = np.asarray(y_effect, float)
    score = np.asarray(score, float)
    dmg = positive_damage(y_effect, floor)
    n = len(dmg)
    out = dict(n=n, n_positive_damage=int((dmg > 0).sum()),
               floor=floor,
               spearman_after_tying=tied_spearman(y_effect, score, floor))
    for f in fractions:
        y = tail_labels(dmg, f)
        k = int(max(1, round(f * n)))
        prev = float(y.mean())
        out[f'prevalence_top{int(f*100)}pct'] = prev
        out[f'precision_at_top{int(f*100)}pct'] = precision_at_k(y, score, k)
        out[f'recall_at_top{int(f*100)}pct'] = recall_at_k(y, score, k)
        out[f'lift_over_prevalence_top{int(f*100)}pct'] = (
            precision_at_k(y, score, k) / prev if prev > 0 else None)
        if y.sum() > 0 and y.sum() < n:
            out[f'pr_auc_top{int(f*100)}pct'] = float(average_precision_score(y, score))
            out[f'pr_auc_baseline_top{int(f*100)}pct'] = prev
            out[f'roc_auc_top{int(f*100)}pct'] = float(roc_auc_score(y, score))
        else:
            out[f'pr_auc_top{int(f*100)}pct'] = None
            out[f'pr_auc_baseline_top{int(f*100)}pct'] = prev
            out[f'roc_auc_top{int(f*100)}pct'] = None
        if matched_baseline is not None:
            mb = np.asarray(matched_baseline, float)
            out[f'lift_over_matched_baseline_top{int(f*100)}pct'] = (
                precision_at_k(y, score, k) /
                max(precision_at_k(y, mb, k), 1e-12))
    return out


def calibration(y_true, prob, n_bins=10):
    y = np.asarray(y_true, bool)
    p = np.clip(np.asarray(prob, float), 0, 1)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        rows.append(dict(bin_low=float(lo), bin_high=float(hi), n=int(m.sum()),
                         mean_predicted=float(p[m].mean()),
                         observed_rate=float(y[m].mean())))
    out = dict(bins=rows)
    try:
        out['brier'] = float(brier_score_loss(y, p))
    except Exception:
        out['brier'] = None
    return out
