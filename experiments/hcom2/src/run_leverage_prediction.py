"""Section 2: can measured single-link leverage be predicted from permitted
information, and does the prediction transfer to held-out ecological endpoints?

Design, frozen before any result was inspected:

  label families   deletion damage for known positive links; addition damage for
                   known absent links, under each magnitude convention.
  endpoints        p3 (DEVELOPMENT) for training and tuning; p4, p5, p6
                   (HELD-OUT TRANSFER) for evaluation only, never for tuning.
  floor            effects with |effect| <= 1e-4 are collapsed to zero before any
                   label is formed (gate 0.4).
  target           positive damage, max(effect, 0). High-leverage membership is
                   the top 1%, 5% and 10% of damaging links.
  budgets          0 (structural proxies only), then 1%, 5%, 10% and 20% of the
                   *training* links carry a leverage label.
  protocols        entry-blocked, strain-blocked and resource-blocked, reported
                   separately; plus endpoint transfer.
  tuning           nested: hyperparameters are chosen by an inner split of the
                   training fold only, on the development endpoint only.
  setting          TRANSDUCTIVE. The complete measured matrix is given; only the
                   ecological impacts are withheld. Features never read a label.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leverage_features as LF
import leverage_models as LM
import prediction_metrics as PM
import splits as SP
import tasks
from paths import RAW, RESULTS
from stagelock import StageLock

FLOOR = PM.ZERO_FLOOR
DEV_ENDPOINT = 'p3_log10_rmse'
TRANSFER_ENDPOINTS = ['p4_log10_rmse', 'p5_log10_rmse', 'p6_log10_rmse']
BUDGETS = [0.0, 0.01, 0.05, 0.10, 0.20]
N_FOLDS = 5
STRUCTURAL_PROXIES = ['link_strength_if_positive', 'resource_traffic',
                      'resource_degree', 'strain_degree', 'strain_uptake_total',
                      'resource_uptake_total', 'linear_response_proxy',
                      'normalised_uptake_within_strain']
MATCHED_BASELINE = {'deletion': 'link_strength_if_positive',
                    'addition': 'resource_degree'}


def load_census(shard):
    recs = [json.loads(l) for l in Path(shard).read_text().splitlines() if l.strip()]
    return recs


def reference_values():
    D = tasks.observations()
    full = tasks.evaluate_matrix(D['C'], D['P'], D)
    return D, full


def label_families(recs, full):
    """effect = endpoint(perturbed) - endpoint(reference), per intervention family."""
    fams = {}
    groups = {}
    for r in recs:
        if not r.get('evaluated'):
            continue
        key = ('deletion', None) if r['kind'] == 'deletion' else \
              ('addition', r['magnitude_scheme'])
        groups.setdefault(key, []).append(r)
    for (kind, scheme), rs in groups.items():
        rs.sort(key=lambda r: (r['strain'], r['resource']))
        name = kind if scheme is None else f'{kind}[{scheme}]'
        eff = {}
        for ep in [DEV_ENDPOINT] + TRANSFER_ENDPOINTS:
            eff[ep] = np.array([r[ep] - full[ep] for r in rs], float)
        fams[name] = dict(
            kind=kind, scheme=scheme,
            strain=np.array([r['strain'] for r in rs], int),
            resource=np.array([r['resource'] for r in rs], int),
            effects=eff, n=len(rs),
            n_nonconvergent=sum(1 for r in rs if not r['model_converged']))
    return fams


def _clean(o):
    """NaN and inf are not JSON; they become null and the metric is simply absent.

    Non-finite values arise legitimately here: a fold whose effects are all
    sub-floor has no defined Spearman, and a tail with zero prevalence has no
    defined lift. Recording them as null keeps the row in the denominator.
    """
    import math
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.floating):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _cell_rows(F, strain, resource):
    m = F['shape'][1]
    lookup = {(int(i), int(a)): k for k, (i, a) in enumerate(F['cell_index'])}
    return np.array([lookup[(int(i), int(a))] for i, a in zip(strain, resource)], int)


def _tune(family, Xtr, ytr, seed):
    """Inner split of the training fold only; development endpoint only."""
    g = LM.grid(family)
    if len(g) == 1:
        return g[0], None
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    cut = max(2, int(0.75 * len(idx)))
    a, b = idx[:cut], idx[cut:]
    if len(b) < 3:
        return g[0], None
    best, best_s = g[0], -np.inf
    for params in g:
        try:
            f = LM.fit(family, Xtr[a], ytr[a], seed=seed, params=params)
            p = LM.predict(f, Xtr[b])
            s = PM.tied_spearman(ytr[b], p, FLOOR)
            s = -np.inf if s is None or not np.isfinite(s) else s
        except Exception:
            s = -np.inf
        if s > best_s:
            best, best_s = params, s
    return best, (None if best_s == -np.inf else float(best_s))


def run(shard=RAW / 'census_multi_endpoint.jsonl',
        out=RAW / 'leverage_prediction.jsonl', seed=20261023, n_folds=N_FOLDS):
    D, full = reference_values()
    recs = load_census(shard)
    fams = label_families(recs, full)
    F = LF.build_features(D['C'], strain_names=D['strains'])
    names = F['feature_names']
    rows = []
    t0 = time.time()

    def emit(rec):
        rows.append(rec)
        fh.write(json.dumps(_clean(rec), allow_nan=False, default=float) + '\n')

    with StageLock(RESULTS / 'locks/prediction.lock', 'prediction'), open(out, 'w') as fh:
        for fam_name, fam in sorted(fams.items()):
            cells = _cell_rows(F, fam['strain'], fam['resource'])
            X = F['X'][cells]
            dev_eff = fam['effects'][DEV_ENDPOINT]
            y_dev = PM.positive_damage(dev_eff, FLOOR)
            mb = X[:, names.index(MATCHED_BASELINE[fam['kind']])]
            strat = np.digitize(X[:, names.index('resource_degree')],
                                np.quantile(X[:, names.index('resource_degree')],
                                            [1/3, 2/3]), right=True)

            for protocol in SP.PROTOCOLS:
                folds = SP.make(protocol, cells, fam['strain'], fam['resource'],
                                n_folds, seed, strat)
                for fold_id, (tr, te) in enumerate(folds):
                    # --- budget 0: structural proxies, no labels at all -------
                    for proxy in STRUCTURAL_PROXIES:
                        sc = X[te, names.index(proxy)]
                        for ep in [DEV_ENDPOINT] + TRANSFER_ENDPOINTS:
                            met = PM.evaluate(fam['effects'][ep][te], sc, FLOOR,
                                              matched_baseline=mb[te])
                            emit(dict(
                                label_family=fam_name, protocol=protocol,
                                fold=fold_id, endpoint=ep,
                                endpoint_class=tasks.ENDPOINTS[ep][2],
                                model=f'proxy:{proxy}', model_class='structural_proxy',
                                label_budget=0.0, n_labels_used=0,
                                n_train_cells=len(tr), n_test_cells=len(te),
                                hyperparameters=None, inner_score=None, **met))
                    # --- supervised budgets -----------------------------------
                    rng = np.random.default_rng(seed + 977 * fold_id)
                    for budget in BUDGETS[1:]:
                        k = int(round(budget * len(tr)))
                        if k < 10:
                            continue
                        lab = tr[rng.permutation(len(tr))[:k]]
                        for family in LM.DEPLOYABLE_FAMILIES:
                            params, inner = _tune(family, X[lab], y_dev[lab],
                                                  seed + fold_id)
                            try:
                                fit = LM.fit(family, X[lab], y_dev[lab],
                                             seed=seed + fold_id, params=params,
                                             feature_names=names)
                                sc = LM.predict(fit, X[te], feature_names=names)
                            except Exception as exc:
                                emit(dict(
                                    label_family=fam_name, protocol=protocol,
                                    fold=fold_id, endpoint=DEV_ENDPOINT,
                                    model=family, model_class='supervised',
                                    label_budget=budget, n_labels_used=k,
                                    failure=f'{type(exc).__name__}: {exc}'))
                                continue
                            for ep in [DEV_ENDPOINT] + TRANSFER_ENDPOINTS:
                                met = PM.evaluate(fam['effects'][ep][te], sc, FLOOR,
                                                  matched_baseline=mb[te])
                                emit(dict(
                                    label_family=fam_name, protocol=protocol,
                                    fold=fold_id, endpoint=ep,
                                    endpoint_class=tasks.ENDPOINTS[ep][2],
                                    model=family, model_class='supervised',
                                    label_budget=budget, n_labels_used=k,
                                    n_train_cells=len(tr), n_test_cells=len(te),
                                    hyperparameters=json.dumps(params),
                                    inner_score=inner, **met))
                fh.flush()
                print(f'  {fam_name:34s} {protocol:18s} '
                      f'{len(rows):6d} rows  {(time.time()-t0)/60:.1f} min', flush=True)
    print(f'leverage prediction: {len(rows)} rows in {(time.time()-t0)/60:.1f} min')
    return rows


if __name__ == '__main__':
    run()
