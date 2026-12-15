"""Stage 4: how well do traffic and degree explain measured ecological leverage?

The per-resource leverage comes from the frozen single-resource-removal runs in
simulation_bridge. It is an ORACLE analytical diagnostic computed
from the complete matrix and the simulator, and is never a Tier B fitting feature.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

import adapter as ad
import traffic_features as tf


def resource_leverage():
    d = pd.read_csv(ad.BRIDGE_PKG / 'results/resource_leverage.csv')
    d = d.sort_values('resource_index').reset_index(drop=True)
    # leverage: how much retained improvement is lost when that resource is removed
    d['leverage'] = 1.0 - d['retained_improvement']
    return d


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after linearly removing z, on ranks."""
    rx, ry, rz = (pd.Series(v).rank().values for v in (x, y, z))
    def resid(a, b):
        b1 = np.column_stack([np.ones_like(b), b])
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta
    return float(pearsonr(resid(rx, rz), resid(ry, rz)).statistic)


def main():
    cv, _ = ad.consumption()
    cv = cv.values
    s = cv > 0
    train = ad.observed_mask(cv)
    pr = tf.proxies(cv, s, train)
    lev = resource_leverage()
    traffic, degree = pr['traffic'], pr['degree']
    rows = []
    for name, v in (('traffic_proxy', traffic), ('degree_proxy', degree),
                    ('raw_column_l1', cv.sum(0)), ('consuming_strains', s.sum(0).astype(float))):
        rows.append(dict(descriptor=name, n=len(v),
                         pearson_with_leverage=float(pearsonr(v, lev.leverage).statistic),
                         spearman_with_leverage=float(spearmanr(v, lev.leverage).statistic)))
    t = pd.DataFrame(rows)
    # collinearity and partial associations
    extra = dict(spearman_traffic_vs_degree=float(spearmanr(traffic, degree).statistic),
                 partial_spearman_traffic_leverage_given_degree=partial_spearman(traffic, lev.leverage.values, degree),
                 partial_spearman_degree_leverage_given_traffic=partial_spearman(degree, lev.leverage.values, traffic),
                 leverage_range=[float(lev.leverage.min()), float(lev.leverage.max())],
                 leverage_converged=int(lev.model_converged.sum()), leverage_rows=len(lev),
                 interpretation=('per-resource leverage is the loss of retained improvement when that '
                                 'single resource is removed from the matrix; it is an oracle diagnostic'))
    t.to_csv(ad.TABLES / 'table_leverage_vs_proxies.csv', index=False)
    ad.save_json(ad.RESULTS / 'leverage_comparison.json', dict(descriptors=rows, **extra))
    print(t.round(4).to_string(index=False))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in extra.items() if k != 'interpretation'})
    return t, extra


if __name__ == '__main__':
    main()
