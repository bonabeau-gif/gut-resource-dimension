"""Scoring for support probabilities, generated supports, strengths and C."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

CLIP = 1e-12


def probabilistic(s, p, mask, clip=CLIP):
    """Proper scores on evaluated cells. `clip` is applied for scoring only."""
    y = np.asarray(s, float)[mask].astype(int)
    q = np.clip(np.asarray(p, float)[mask], clip, 1.0 - clip)
    out = dict(cells=int(mask.sum()), prevalence=float(y.mean()), clip=clip,
               nll_per_entry=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
               brier=float(brier_score_loss(y, q)) if y.size else float('nan'))
    if 0 < y.mean() < 1:
        out['auroc'] = float(roc_auc_score(y, q))
        out['average_precision'] = float(average_precision_score(y, q))
    else:
        out['auroc'] = float('nan')
        out['average_precision'] = float('nan')
    out['ece'] = expected_calibration_error(y, q)
    return out


def expected_calibration_error(y, q, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(q, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(y[sel].mean() - q[sel].mean())
    return float(total)


def calibration_curve(y, q, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(q, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        sel = idx == b
        rows.append(dict(bin=b, bin_low=float(edges[b]), bin_high=float(edges[b + 1]),
                         count=int(sel.sum()),
                         mean_predicted=float(q[sel].mean()) if sel.any() else float('nan'),
                         observed_rate=float(y[sel].mean()) if sel.any() else float('nan')))
    return rows


def binary(s, s_hat, mask):
    """Threshold-dependent agreement on evaluated cells."""
    y = np.asarray(s, bool)[mask]
    z = np.asarray(s_hat, bool)[mask]
    tp = int((y & z).sum()); fp = int((~y & z).sum())
    fn = int((y & ~z).sum()); tn = int((~y & ~z).sum())
    prec = tp / (tp + fp) if tp + fp else float('nan')
    rec = tp / (tp + fn) if tp + fn else float('nan')
    f1 = 2 * prec * rec / (prec + rec) if tp and np.isfinite(prec) and np.isfinite(rec) and (prec + rec) else (0.0 if tp + fp + fn else float('nan'))
    jac = tp / (tp + fp + fn) if tp + fp + fn else float('nan')
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
                jaccard=jac, accuracy=(tp + tn) / max(y.size, 1),
                predicted_density=float(z.mean()), observed_density=float(y.mean()))


def strength_error(c, c_hat_strengths, mask):
    """Positive-strength error on truly positive evaluated cells only."""
    sel = mask & (np.asarray(c, float) > 0)
    if not sel.any():
        return dict(positive_cells=0, mae=float('nan'), rmse=float('nan'),
                    log10_mae=float('nan'), log10_rmse=float('nan'), pearson=float('nan'))
    a = np.asarray(c, float)[sel]
    b = np.asarray(c_hat_strengths, float)[sel]
    la = np.log10(np.maximum(a, 1e-12)); lb = np.log10(np.maximum(b, 1e-12))
    out = dict(positive_cells=int(sel.sum()),
               mae=float(np.mean(np.abs(a - b))), rmse=float(np.sqrt(np.mean((a - b) ** 2))),
               log10_mae=float(np.mean(np.abs(la - lb))), log10_rmse=float(np.sqrt(np.mean((la - lb) ** 2))))
    out['pearson'] = float(np.corrcoef(a, b)[0, 1]) if sel.sum() > 2 else float('nan')
    return out


def matrix_error(c, c_hat, mask):
    """Zero-sensitive reconstruction error, with the all-zero predictor shown."""
    a = np.asarray(c, float)[mask]
    b = np.asarray(c_hat, float)[mask]
    return dict(mae=float(np.mean(np.abs(a - b))), rmse=float(np.sqrt(np.mean((a - b) ** 2))),
                allzero_mae=float(np.mean(np.abs(a))), allzero_rmse=float(np.sqrt(np.mean(a ** 2))))


def support_structure(s, s_hat):
    """Degree and resource-sharing statistics of a generated support."""
    y = np.asarray(s, bool); z = np.asarray(s_hat, bool)
    rd_y, rd_z = y.sum(1), z.sum(1)
    cd_y, cd_z = y.sum(0), z.sum(0)
    sh_y = (y.astype(float) @ y.astype(float).T)
    sh_z = (z.astype(float) @ z.astype(float).T)
    iu = np.triu_indices(y.shape[0], 1)
    def corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return float('nan')
        return float(np.corrcoef(a, b)[0, 1])
    return dict(row_degree_pearson=corr(rd_y, rd_z), col_degree_pearson=corr(cd_y, cd_z),
                row_degree_mae=float(np.mean(np.abs(rd_y - rd_z))),
                col_degree_mae=float(np.mean(np.abs(cd_y - cd_z))),
                resource_sharing_pearson=corr(sh_y[iu], sh_z[iu]),
                global_density_observed=float(y.mean()), global_density_generated=float(z.mean()))


def classwise(s, p, mask, degrees, n_bins=3, axis_name='resource'):
    """Probabilistic score split by low/medium/high degree of the column (or row)."""
    deg = np.asarray(degrees)
    order = np.argsort(deg, kind='stable')
    groups = np.array_split(order, n_bins)
    labels = ['low', 'medium', 'high'][:n_bins]
    rows = []
    for name, g in zip(labels, groups):
        sub = np.zeros_like(mask)
        if axis_name == 'resource':
            sub[:, g] = True
        else:
            sub[g, :] = True
        sub &= mask
        if sub.any():
            rows.append(dict(axis=axis_name, degree_group=name, members=int(g.size),
                             **probabilistic(s, p, sub)))
    return rows
