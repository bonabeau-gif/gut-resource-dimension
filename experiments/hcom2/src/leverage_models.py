"""Section 2.2: model families for predicting single-link leverage.

Every family sees a feature matrix and training labels. None sees a held-out
label, the reference support beyond what the features already encode, or any
ecological score. Hyperparameter grids are deliberately small: 63 strains and
98 resources do not support a large search, and an expensive flexible model has
to beat the simple ones on genuinely held-out predictions to earn its place.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

DEPLOYABLE_FAMILIES = ('constant_null', 'stratified_null', 'ridge', 'elastic_net',
                       'random_forest', 'latent_factor')
CLASSIFIER_FAMILIES = ('logistic_top_tail',)
ALL_FAMILIES = DEPLOYABLE_FAMILIES + CLASSIFIER_FAMILIES

GRIDS = {
    'ridge': dict(alpha=[0.1, 1.0, 10.0, 100.0]),
    'elastic_net': dict(alpha=[0.001, 0.01, 0.1], l1_ratio=[0.2, 0.5, 0.9]),
    'random_forest': dict(max_depth=[3, 6, None], min_samples_leaf=[5, 20]),
    'latent_factor': dict(rank=[2, 4, 8]),
    'logistic_top_tail': dict(C=[0.01, 0.1, 1.0, 10.0]),
    'constant_null': {},
    'stratified_null': {},
}

# feature columns used by the stratified null and the latent-factor model
_STRAT = ('strain_degree', 'resource_degree')


def _strat_bins(X, names, n_bins=3):
    idx = [names.index(k) for k in _STRAT if k in names]
    if not idx:
        return np.zeros(len(X), int)
    code = np.zeros(len(X), int)
    for j in idx:
        v = X[:, j]
        q = np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1])
        code = code * n_bins + np.digitize(v, q, right=True)
    return code


def fit(family, X, y, seed=0, params=None, feature_names=None, strata=None):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    params = dict(params or {})
    if family == 'constant_null':
        return dict(family=family, value=float(y.mean()))
    if family == 'stratified_null':
        s = np.asarray(strata, int) if strata is not None else (
            _strat_bins(X, feature_names or []) if feature_names else np.zeros(len(X), int))
        means = {}
        for b in np.unique(s):
            means[int(b)] = float(y[s == b].mean())
        return dict(family=family, means=means, fallback=float(y.mean()),
                    strata_source=('provided' if strata is not None else 'degree terciles'))
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    if family == 'ridge':
        m = Ridge(alpha=params.get('alpha', 1.0), random_state=None).fit(Z, y)
    elif family == 'elastic_net':
        m = ElasticNet(alpha=params.get('alpha', 0.01),
                       l1_ratio=params.get('l1_ratio', 0.5),
                       max_iter=20000, random_state=seed).fit(Z, y)
    elif family == 'random_forest':
        m = RandomForestRegressor(n_estimators=300,
                                  max_depth=params.get('max_depth', 6),
                                  min_samples_leaf=params.get('min_samples_leaf', 5),
                                  n_jobs=1, random_state=seed).fit(Z, y)
    elif family == 'latent_factor':
        # ridge on a truncated principal subspace of the permitted features
        r = int(params.get('rank', 4))
        U, sv, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        W = Vt[:r].T
        m = Ridge(alpha=1.0).fit((Z - Z.mean(0)) @ W, y)
        return dict(family=family, scaler=sc, model=m, W=W, center=Z.mean(0), rank=r)
    elif family == 'logistic_top_tail':
        base = LogisticRegression(C=params.get('C', 1.0), max_iter=5000,
                                  class_weight='balanced')
        yb = np.asarray(y).astype(int)
        if len(np.unique(yb)) < 2:
            return dict(family=family, degenerate=True, value=float(yb.mean()))
        n_min = int(min(np.bincount(yb)))
        cv = max(2, min(3, n_min))
        m = CalibratedClassifierCV(base, method='sigmoid', cv=cv).fit(Z, yb)
        return dict(family=family, scaler=sc, model=m, degenerate=False)
    else:
        raise ValueError(f'unknown family {family!r}')
    return dict(family=family, scaler=sc, model=m)


def predict(fitted, X, strata=None, feature_names=None):
    X = np.asarray(X, float)
    f = fitted['family']
    if f == 'constant_null':
        return np.full(len(X), fitted['value'])
    if f == 'stratified_null':
        s = np.asarray(strata, int) if strata is not None else (
            _strat_bins(X, feature_names or []) if feature_names else np.zeros(len(X), int))
        return np.array([fitted['means'].get(int(b), fitted['fallback']) for b in s])
    if f == 'logistic_top_tail':
        if fitted.get('degenerate'):
            return np.full(len(X), fitted['value'])
        return fitted['model'].predict_proba(fitted['scaler'].transform(X))[:, 1]
    Z = fitted['scaler'].transform(X)
    if f == 'latent_factor':
        return fitted['model'].predict((Z - fitted['center']) @ fitted['W'])
    return fitted['model'].predict(Z)


def grid(family):
    g = GRIDS.get(family, {})
    if not g:
        return [{}]
    keys = sorted(g)
    out = [{}]
    for k in keys:
        out = [dict(o, **{k: v}) for o in out for v in g[k]]
    return out
