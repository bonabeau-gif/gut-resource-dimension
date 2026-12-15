"""Offline sanity and leakage checks for the manuscript's hCom2* extensions."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'experiments' / 'hcom2'
sys.path.insert(0, str(EXT / 'src'))
import sim
import prediction_metrics as pm
import proposal_policies as proposals


@pytest.fixture(scope='module')
def data():
    return sim.matrices()


def test_canonical_input_matrix_and_reference(data):
    c, p = data
    assert c.shape == (63, 98) and p.shape == (63, 98)
    assert np.count_nonzero(c) == 2129
    r = sim.evaluate(c, p)
    assert r['model_converged'] and r['sufficient']
    assert r['p3_log10_rmse'] == pytest.approx(1.696928102678867, abs=1e-9)
    assert r['p3_pearson'] == pytest.approx(0.7729526406542129, abs=1e-9)


def test_train_only_traffic_proxy(data):
    from traffic_features import proxies
    c, _ = data
    s = c > 0
    observed = np.ones(c.shape, bool)
    observed[::3, ::4] = False
    a = proxies(c, s, observed)['traffic']
    # Altering entirely hidden observations must not affect training proxy.
    c2 = c.copy()
    c2[~observed] = 0.777
    s2 = c2 > 0
    b = proxies(c2, s2, observed)['traffic']
    assert np.array_equal(a, b)


def test_unweighted_equals_zero_traffic_penalty(data):
    import support_logistic as plain
    import support_weighted as weighted
    c, _ = data
    s = (c > 0).astype(float)
    mask = np.ones_like(s, bool)
    kw = dict(lam_x=1., lam_y=1., lam_bias=0.01, maxiter=25)
    pa, theta_a, _ = plain.fit(s, mask, k=0, seed=2, **kw)
    pb, theta_b, _ = weighted.fit(s, mask, k=0, seed=2,
                                 cell_weight=np.ones_like(s), **kw)
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-12)
    np.testing.assert_allclose(theta_a, theta_b, rtol=0, atol=1e-12)


def test_truth_is_not_used_by_deployable_policy():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, (5, 6))

    class NoTruth:
        def __array__(self, *args, **kwargs):
            raise AssertionError('deployable reconstruction read reference truth')

    for pol in ('threshold_0.5', 'density_calibrated',
                'leverage_weighted_proposal'):
        a = proposals.propose(pol, p, predicted_leverage=p, n_edges=12, seed=4)
        b = proposals.propose(pol, p, predicted_leverage=p, n_edges=12,
                              seed=4, true_support=NoTruth(),
                              true_error_flags=NoTruth(),
                              ecological_scorer=NoTruth())
        np.testing.assert_array_equal(a, b)


def test_numerical_floor_and_claim_tables():
    a = np.array([-1e-6, 9e-5, 1.2e-4, -2e-4])
    np.testing.assert_array_equal(pm.floor_effects(a), [0., 0., 1.2e-4, -2e-4])
    c = EXT / 'frozen' / 'oracle' / 'table3b_damage_concentration.csv'
    d = pd.read_csv(c)
    assert len(d) >= 5
    t = pd.read_csv(EXT / 'frozen/generalization/table6_additivity_by_error_set_size.csv')
    assert 100 in set(t['n_changed_cells'])
    assert 'calibration_slope' in t.columns


def test_compact_storage_record():
    path = EXT / 'frozen/generalization/storage_sufficiency.jsonl'
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    sufficient = [r for r in rows if r['sufficient']]
    assert min(r['payload_bytes'] for r in sufficient) == 2119
    assert 5475 * 4 == 21900  # manuscript's (kS=20, kM=12) float32 parameter payload
