"""Section 3: do predicted-leverage-aware proposals improve ecology?

No step here receives a truth-correction oracle. Each arm builds a *whole*
proposed support from predictions and training-only priors, composes strengths
with the frozen conditional-strength model, and is then scored by the
authoritative independent resource refit and the frozen sufficiency rule. True
support errors and byte costs are reported only after the proposal is frozen.

Two settings, reported separately, because they answer different questions:

SETTING A, transductive
    The complete binary support is observed. The scientific goal is a lossy
    encoding of a *known* matrix, so its evaluation is compression, not inference
    of unseen interactions. Stated explicitly, as Section 3 requires.

SETTING B, inductive missing-link
    A frozen fraction of cells is hidden. Proposals must fill them from the
    visible part alone. The reference support is never used to repair a hidden
    entry. This is the only setting in which "deployable" means anything.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leverage_features as LF
import leverage_models as LM
import prediction_metrics as PM
import proposal_policies as PP
import tasks
from paths import RAW, RESULTS, upstream
from stagelock import StageLock

_U = upstream()
for _p in (_U['logistic'] / 'src',):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import support_logistic as _support
import strength_conditional as _strength
import reconstruction_policies as _rp
import validation_splits as _vs

SUPPORT_K, SUPPORT_SEED = 12, 11
STRENGTH_K, STRENGTH_SEED = 12, 7
HOLDOUT_FRACTION = 0.2
SPLIT_SEEDS = [1, 2, 3, 4, 5]   # five independent hidden-cell masks / label draws
LABEL_BUDGET = 0.20          # share of visible links carrying a leverage label
FLOOR = PM.ZERO_FLOOR
LEVERAGE_MODEL = 'random_forest'


def bitpacked_bytes(n_cells, n_edges, strength_bits=5):
    """Honest byte cost of transmitting a proposed matrix, mask plus strengths."""
    mask = math.ceil(n_cells / 8)
    idx = math.ceil(n_edges * math.ceil(math.log2(n_cells)) / 8)
    return min(mask, idx) + math.ceil(n_edges * strength_bits / 8) + 16


def latent_bytes(n, m, kS, kM, dtype_bytes=4):
    return (_support.n_parameters(n, m, kS) + _strength.n_parameters(n, m, kM)) * dtype_bytes


def support_errors(S_true, S_hat):
    S_true = np.asarray(S_true, bool); S_hat = np.asarray(S_hat, bool)
    fp = int((S_hat & ~S_true).sum()); fn = int((~S_hat & S_true).sum())
    tp = int((S_hat & S_true).sum())
    inter = tp; union = int((S_hat | S_true).sum())
    return dict(false_positives=fp, false_negatives=fn, total_support_errors=fp + fn,
                true_positives=tp, jaccard=(inter / union if union else None),
                edges_selected=int(S_hat.sum()),
                strain_degree_deviation=float(np.abs(S_hat.sum(1) - S_true.sum(1)).mean()),
                resource_degree_deviation=float(np.abs(S_hat.sum(0) - S_true.sum(0)).mean()))


def run(census_shard=RAW / 'census_multi_endpoint.jsonl',
        out=RAW / 'ecological_consequences.jsonl'):
    D = tasks.observations()
    C, P = D['C'], D['P']
    n, m = C.shape
    S_true = C > 0
    n_edges = int(S_true.sum())
    full = tasks.evaluate_matrix(C, P, D)

    # measured leverage, for the separated retrospective upper bound only
    recs = [json.loads(l) for l in Path(census_shard).read_text().splitlines() if l.strip()]
    measured = np.zeros((n, m))
    for r in recs:
        if r['kind'] == 'deletion' and r.get('evaluated'):
            measured[r['strain'], r['resource']] = max(
                PM.floor_effects(np.array([r['p3_log10_rmse'] - full['p3_log10_rmse']]),
                                 FLOOR)[0], 0.0)

    rows = []
    t0 = time.time()
    with StageLock(RESULTS / 'locks/consequences.lock', 'consequences'), open(out, 'w') as fh:
        combos = [('A_transductive_known_support', sd) for sd in SPLIT_SEEDS] + \
                 [('B_inductive_missing_link', sd) for sd in SPLIT_SEEDS]
        for setting, SPLIT_SEED in combos:
            visible = (np.ones((n, m), bool) if setting.startswith('A_')
                       else np.asarray(_vs.cell_split(C, SPLIT_SEED,
                                                      HOLDOUT_FRACTION)[0], bool))
            n_hidden = int((~visible).sum())

            # support probabilities: fitted on visible labels only
            p_sup, theta_s, info_s = _support.fit(S_true.astype(float), visible,
                                                  SUPPORT_K, SUPPORT_SEED,
                                                  lam_x=1.0, lam_bias=0.01)
            # strengths: fitted on visible positive cells only
            fit_mask = visible & S_true
            strengths, theta_c, info_c = _strength.fit(np.where(fit_mask, C, 0.0), fit_mask,
                                                       STRENGTH_K, STRENGTH_SEED)
            # predicted leverage: features from the visible matrix, labels from the
            # development endpoint on visible links only, at a stated budget
            Cvis = np.where(visible, C, 0.0)
            F = LF.build_features(Cvis, visible=visible, strain_names=D['strains'])
            lev_true_flat = measured.ravel()
            pos_rows = np.nonzero((visible & S_true).ravel())[0]
            rng = np.random.default_rng(SPLIT_SEED)
            k_lab = int(round(LABEL_BUDGET * len(pos_rows)))
            lab = pos_rows[rng.permutation(len(pos_rows))[:k_lab]]
            fitted = LM.fit(LEVERAGE_MODEL, F['X'][lab], lev_true_flat[lab],
                            seed=SPLIT_SEED, params=dict(max_depth=6, min_samples_leaf=5),
                            feature_names=F['feature_names'])
            pred_lev = LM.predict(fitted, F['X'],
                                  feature_names=F['feature_names']).reshape(n, m)
            strata = np.digitize(
                F['X'][:, F['feature_names'].index('resource_degree')],
                np.quantile(F['X'][:, F['feature_names'].index('resource_degree')],
                            [1/3, 2/3]), right=True)
            prior = np.asarray(
                F['X'][:, F['feature_names'].index('resource_traffic')]).reshape(n, m)

            arms = [
                ('threshold_0.5', 'DEPLOYABLE SUPPORT-ONLY', p_sup, None),
                ('density_calibrated', 'DEPLOYABLE SUPPORT-ONLY', p_sup, None),
                ('leverage_weighted_proposal', 'DEPLOYABLE LEVERAGE-AWARE', p_sup, pred_lev),
                ('leverage_tail_protected', 'DEPLOYABLE LEVERAGE-AWARE', p_sup, pred_lev),
                ('permuted:leverage_weighted_proposal',
                 'MATCHED PERMUTED CONTROL', p_sup, pred_lev),
                ('permuted:leverage_tail_protected',
                 'MATCHED PERMUTED CONTROL', p_sup, pred_lev),
                ('random_proposal', 'DEPLOYABLE CONTROL', p_sup, None),
                ('structural_proxy_proposal', 'DEPLOYABLE CONTROL', p_sup, None),
                ('measured_leverage_proposal',
                 'RETROSPECTIVE OUTCOME-INFORMED UPPER BOUND', p_sup, measured),
                ('permuted:leverage_tail_protected',
                 'RETROSPECTIVE CONTROL (measured leverage permuted)', p_sup, measured),
            ]
            for arm_id, (policy, label, p_in, lev_in) in enumerate(arms):
                S_hat = PP.propose(policy, p_in, predicted_leverage=lev_in,
                                   n_edges=n_edges, seed=SPLIT_SEED, strata=strata,
                                   training_prior=prior)
                C_hat = np.asarray(_rp.compose(S_hat, strengths), float)
                r = tasks.evaluate_matrix(C_hat, P, D)
                rec = dict(setting=setting, split_seed=SPLIT_SEED, arm_id=arm_id,
                           policy=policy, information_label=label,
                           n_visible_cells=int(visible.sum()), n_hidden_cells=n_hidden,
                           label_budget=LABEL_BUDGET, n_leverage_labels=int(k_lab),
                           leverage_model=LEVERAGE_MODEL,
                           support_model=dict(k=SUPPORT_K, seed=SUPPORT_SEED,
                                              parameters=info_s['parameters'],
                                              converged=info_s['optimizer_converged']),
                           strength_model=dict(k=STRENGTH_K, seed=STRENGTH_SEED,
                                               parameters=_strength.n_parameters(n, m, STRENGTH_K)),
                           encoded_bytes_mask_plus_5bit=bitpacked_bytes(n * m, int(S_hat.sum())),
                           encoded_bytes_latent_float32=latent_bytes(n, m, SUPPORT_K, STRENGTH_K),
                           matrix_sha256=__import__('hashlib').sha256(
                               np.ascontiguousarray(C_hat).tobytes()).hexdigest(),
                           **support_errors(S_true, S_hat))
                for k in ['p1_log10_rmse', 'p2_log10_rmse', 'p3_log10_rmse',
                          'p4_log10_rmse', 'p5_log10_rmse', 'p6_log10_rmse',
                          'p3_pearson', 'p5_pearson', 'growth_log10_rmse',
                          'model_converged', 'nonzero_resources',
                          'zero_consumption_rows', 'failure', 'evaluated',
                          'numerical_warning_count']:
                    rec[k] = r.get(k)
                # the frozen rule, on the development endpoint, from the owner
                if r.get('evaluated'):
                    null = 3.415646089260942
                    rec['retained_improvement'] = (null - r['p3_log10_rmse']) / (null - 1.696928102678867)
                    rec['pearson_drop'] = 0.7729526406542129 - r['p3_pearson']
                    rec['sufficient'] = bool(rec['retained_improvement'] >= 0.95
                                             and rec['pearson_drop'] <= 0.03
                                             and r['model_converged'])
                else:
                    rec['retained_improvement'] = rec['pearson_drop'] = None
                    rec['sufficient'] = False
                rows.append(rec)
                fh.write(json.dumps(rec, allow_nan=False, default=float) + '\n')
                g = rec['retained_improvement']
                gtxt = f'{g:+.4f}' if g is not None else '   n/a '
                print(f"  {setting[:14]:14s} s{SPLIT_SEED} {policy:38s} G={gtxt} "
                      f"errs={rec['total_support_errors']:5d} "
                      f"suff={rec['sufficient']}", flush=True)
    print(f'ecological consequences: {len(rows)} rows in {(time.time()-t0)/60:.1f} min')
    return rows


if __name__ == '__main__':
    run()
