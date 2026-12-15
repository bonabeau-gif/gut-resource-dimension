"""Stage 3 matched-placement controls and the permutation arm's ecology.

Everything that reads the measured support is a DIAGNOSTIC ORACLE used to calibrate
the ecological cost of error placement. None of it is a generative model and none of
it is evidence that a learned model predicted the support.
"""
import json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import adapter as ad
import traffic_features as tf
import strength_regularized as sr
import calibration as cal
from train_evaluate import fit_arm, cost_vector
from run_ecology import inner_split, _evaluate, INNER_SEED, _selection, _load_regularized

CFG = ad.config()
SM, SP, POL, EG = CFG['support_model'], CFG['splits'], CFG['policies'], CFG['ecology_grid']
PLACEMENT_REPLICATES = 20
PLACEMENT_SEED = 606000


def _matrix():
    c, p = ad.consumption()
    return c.values, p.values


def matched_random_support(s, n_fp, n_fn, seed):
    """Random support with exactly n_fp spurious and n_fn missing links."""
    s = np.asarray(s, bool)
    rng = np.random.default_rng(seed)
    ones = np.flatnonzero(s.ravel())
    zeros = np.flatnonzero(~s.ravel())
    out = s.ravel().copy()
    if n_fn:
        out[rng.choice(ones, size=min(n_fn, ones.size), replace=False)] = False
    if n_fp:
        out[rng.choice(zeros, size=min(n_fp, zeros.size), replace=False)] = True
    return out.reshape(s.shape)


def traffic_biased_random_support(s, n_fp, n_fn, cost, seed, power=1.0):
    """Spurious links drawn with probability proportional to resource cost^power.

    This asks whether merely putting spurious links on busy resources reproduces the
    learned model's damage, independently of which strain they attach to.
    """
    s = np.asarray(s, bool)
    rng = np.random.default_rng(seed)
    t = np.asarray(cost, float)
    zeros = np.flatnonzero(~s.ravel())
    w = np.broadcast_to(t, s.shape).ravel()[zeros] ** power
    w = w / w.sum()
    ones = np.flatnonzero(s.ravel())
    out = s.ravel().copy()
    if n_fn:
        out[rng.choice(ones, size=min(n_fn, ones.size), replace=False)] = False
    if n_fp:
        out[rng.choice(zeros, size=min(n_fp, zeros.size), replace=False, p=w)] = True
    return out.reshape(s.shape)


def _placement_job(args):
    kind, label, arm, ks, km, strength_variant, n_fp, n_fn, rep = args
    with threadpool_limits(limits=1):
        cv, pv = _matrix()
        s = cv > 0
        train = ad.observed_mask(cv)
        train_cost, _ = cost_vector(cv, train, 'traffic')
        high = tf.high_traffic_mask(train_cost, 0.8)
        if strength_variant == 'original':
            m, _, m_info = sr.fit_original(cv, train, km, 0,
                                           regularization=CFG['strength_model']['original_regularization'])
        else:
            m, m_info = _load_regularized('A', 0, km, 0)
        if kind == 'matched_random':
            s_hat = matched_random_support(s, n_fp, n_fn, PLACEMENT_SEED + 997 * rep)
        elif kind == 'traffic_biased_random':
            s_hat = traffic_biased_random_support(s, n_fp, n_fn, train_cost,
                                                  PLACEMENT_SEED + 50000 + 997 * rep)
        else:
            raise ValueError(kind)
        base = dict(stage='placement', kind=kind, matched_label=label, arm=arm, ks=ks, km=km,
                    strength_variant=strength_variant, replicate=rep,
                    target_false_positives=n_fp, target_false_negatives=n_fn,
                    strength_parameters=m_info['parameters'],
                    note='diagnostic oracle: the measured support is perturbed, not predicted')
        return [_evaluate(cv, pv, np.where(s_hat, m, 0.0), s_hat, base, train_cost, high,
                          np.zeros(cv.shape, bool))]


def _permutation_job(args):
    ks, km, strength_variant, perm_index, seed = args
    with threadpool_limits(limits=1):
        import reconstruction_policies as rp
        cv, pv = _matrix()
        s = cv > 0
        ridge, alpha_map = _selection()
        arm = 'traffic_permuted'
        alpha = alpha_map[(arm, ks)]
        lam = ridge[(arm, alpha, ks)]
        train = ad.observed_mask(cv)
        train_cost, _ = cost_vector(cv, train, 'traffic')
        high = tf.high_traffic_mask(train_cost, 0.8)
        p, _, s_info, cost = fit_arm(cv, train, arm, alpha, ks, seed, lam, perm_index=perm_index)
        if strength_variant == 'original':
            m, _, m_info = sr.fit_original(cv, train, km, seed,
                                           regularization=CFG['strength_model']['original_regularization'])
        else:
            m, m_info = _load_regularized('A', 0, km, seed)
        n_edges = rp.target_edge_count(train, s, cv.size)
        out = []
        for pol, mask in (('threshold_0.5', p >= 0.5),
                          ('density_calibrated', rp.density_calibrated(p, n_edges))):
            base = dict(stage='permutation', arm=arm, alpha=alpha, lam=lam, ks=ks, km=km,
                        strength_variant=strength_variant, permutation_index=perm_index,
                        seed=seed, policy=pol, draw=-1,
                        support_parameters=s_info['parameters'],
                        strength_parameters=m_info['parameters'],
                        total_parameters=s_info['parameters'] + m_info['parameters'])
            out.append(_evaluate(cv, pv, rp.compose(mask, m), mask, base, train_cost, high,
                                 np.zeros(cv.shape, bool)))
        return out


def _run(jobs, fn, workers, label):
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, chunk in enumerate(ex.map(fn, jobs, chunksize=1), 1):
            rows.extend(chunk)
            if i % 50 == 0:
                print(f'  {label} {i}/{len(jobs)}, {time.time()-t0:.0f}s', flush=True)
    print(f'  {label} done: {len(rows)} runs, {time.time()-t0:.0f}s', flush=True)
    return pd.DataFrame(rows)


def shortlist_from_ecology():
    """Error counts of each Tier A configuration, taken from the completed runs."""
    a = pd.read_csv(ad.RAW / 'ecology_tier_a.csv', low_memory=False)
    det = a[a.policy.isin(['threshold_0.5', 'density_calibrated',
                           'dev_threshold_traffic', 'dev_adaptive_traffic'])]
    g = det.groupby(['arm', 'strength_variant', 'ks', 'km', 'policy']).agg(
        fp=('support_fp', 'mean'), fn=('support_fn', 'mean'),
        pass_fraction=('sufficient', 'mean'), mean_G=('retained_improvement', 'mean'),
        runs=('sufficient', 'size')).reset_index()
    return g


def main(workers=8, smoke=False):
    g = shortlist_from_ecology()
    g.to_csv(ad.RAW / 'placement_targets.csv', index=False)
    # the leading configurations worth a placement control: the best policy of each
    # arm/strength combination at the two largest support dimensions
    sel = g[(g.km == 12) & (g.ks.isin([12, 20] if not smoke else [20]))]
    sel = sel.loc[sel.groupby(['arm', 'strength_variant', 'ks']).pass_fraction.idxmax()]
    reps = range(PLACEMENT_REPLICATES if not smoke else 2)
    jobs = []
    for r in sel.itertuples():
        label = f'{r.arm}|{r.strength_variant}|kS={r.ks}|kM={r.km}|{r.policy}'
        for kind in ('matched_random', 'traffic_biased_random'):
            for rep in reps:
                jobs.append((kind, label, r.arm, int(r.ks), int(r.km), r.strength_variant,
                             int(round(r.fp)), int(round(r.fn)), rep))
    print(f'Stage 3: matched placement controls ({len(jobs)} runs)', flush=True)
    place = _run(jobs, _placement_job, workers, 'placement')
    place.to_csv(ad.RAW / 'placement_controls.csv', index=False)

    print('Stage 3b: permutation-arm ecology', flush=True)
    n_perm = SM['permutations_shortlist'] if not smoke else 2
    jobs = [(ks, 12, 'original', pi, 0) for ks in ([12, 20] if not smoke else [20])
            for pi in range(n_perm)]
    perm = _run(jobs, _permutation_job, workers, 'permutation')
    perm.to_csv(ad.RAW / 'permutation_ecology.csv', index=False)
    return place, perm


if __name__ == '__main__':
    import sys
    main(smoke='--smoke' in sys.argv)
