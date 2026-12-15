"""Section 4: robustness and falsification.

4.1 label stability across both addition magnitude conventions
4.2 top-leverage results under robust numerical floors
4.3 context dependence: leverage rankings compared across ecological endpoints,
    reported as overlap of top-damage tails and not only as Spearman on tied data
4.4 additivity at realistic reconstruction-error-set sizes, pre-registered as
    20, 50 and 100 errors with 40 realizations each, matched types and magnitudes,
    tracking false-positive by false-negative interaction
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perturb, prediction_metrics as PM, tasks
from paths import RAW, RESULTS, AUDIT
from stagelock import StageLock

FLOOR = PM.ZERO_FLOOR
FLOOR_GRID = [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]
ENDPOINTS = ['p3_log10_rmse', 'p4_log10_rmse', 'p5_log10_rmse', 'p6_log10_rmse',
             'growth_log10_rmse']
TAIL_FRACTIONS = [0.01, 0.05, 0.10, 0.20]
ERROR_SET_SIZES = [20, 50, 100]
N_REALIZATIONS = 40
MULTI_SEED = 20261024

_D = None
_GRIDS = None


def _init():
    global _D, _GRIDS
    _D = tasks.observations()
    _GRIDS = perturb.magnitude_grids(_D['C'])


def _multi(job):
    jid, dels, adds, scheme = job
    C = _D['C'].copy()
    for i, a in dels:
        C[i, a] = 0.0
    g = _GRIDS[scheme]
    for i, a in adds:
        C[i, a] = float(g[i, a])
    r = tasks.evaluate_matrix(C, _D['P'], _D)
    rec = dict(job_id=jid, n_deletions=len(dels), n_additions=len(adds),
               n_changed_cells=len(dels) + len(adds), magnitude_scheme=scheme,
               deletions=[[int(i), int(a)] for i, a in dels],
               additions=[[int(i), int(a)] for i, a in adds])
    for k in ENDPOINTS + ['p3_pearson', 'model_converged', 'failure', 'evaluated',
                          'zero_consumption_rows', 'nonzero_resources']:
        rec[k] = r.get(k)
    return rec


def census_tables(recs, full):
    """Per-cell effects for every endpoint, split by intervention family."""
    out = {}
    for r in recs:
        if not r.get('evaluated'):
            continue
        fam = 'deletion' if r['kind'] == 'deletion' else f"addition[{r['magnitude_scheme']}]"
        d = out.setdefault(fam, {})
        d[(r['strain'], r['resource'])] = {ep: r[ep] - full[ep] for ep in ENDPOINTS}
    return out


def tail_overlap(a, b, fraction):
    """Jaccard and recall overlap of the top-`fraction` damaging sets."""
    da = PM.positive_damage(a, FLOOR)
    db = PM.positive_damage(b, FLOOR)
    k = int(max(1, round(fraction * len(da))))
    ta = set(np.lexsort((np.arange(len(da)), -da))[:k])
    tb = set(np.lexsort((np.arange(len(db)), -db))[:k])
    inter = len(ta & tb)
    return dict(fraction=fraction, k=k, n_overlap=inter,
                jaccard=inter / len(ta | tb) if (ta | tb) else None,
                overlap_fraction=inter / k,
                expected_overlap_fraction_by_chance=k / len(da),
                lift_over_chance=(inter / k) / (k / len(da)) if k else None)


def main(workers=9):
    D = tasks.observations()
    full = tasks.evaluate_matrix(D['C'], D['P'], D)
    recs = [json.loads(l) for l in
            (RAW / 'census_multi_endpoint.jsonl').read_text().splitlines() if l.strip()]
    fams = census_tables(recs, full)
    report = dict(reference_values={ep: full[ep] for ep in ENDPOINTS},
                  floor=FLOOR, n_census_records=len(recs))

    # ---- 4.1 magnitude convention stability --------------------------------
    a1 = fams['addition[reference_row_median]']
    a2 = fams['addition[reconstruction_matched]']
    cells = sorted(set(a1) & set(a2))
    rows = []
    for ep in ENDPOINTS:
        x = np.array([a1[c][ep] for c in cells])
        y = np.array([a2[c][ep] for c in cells])
        rows.append(dict(endpoint=ep, n_cells=len(cells),
                         spearman_after_tying=PM.tied_spearman(x, y, FLOOR),
                         raw_spearman=float(spearmanr(x, y).statistic),
                         sign_agreement_above_floor=float(np.mean(
                             np.sign(PM.floor_effects(x, FLOOR)) ==
                             np.sign(PM.floor_effects(y, FLOOR)))),
                         tails=[tail_overlap(x, y, f) for f in TAIL_FRACTIONS]))
    report['magnitude_convention_stability'] = rows

    # ---- 4.2 top-leverage under robust floors ------------------------------
    rows = []
    for fam, tab in sorted(fams.items()):
        cl = sorted(tab)
        for ep in ENDPOINTS:
            e = np.array([tab[c][ep] for c in cl])
            for t in FLOOR_GRID:
                d = PM.positive_damage(e, t)
                tot = float(d.sum())
                srt = np.sort(d)[::-1]
                rows.append(dict(family=fam, endpoint=ep, floor=t, n=len(e),
                                 n_harm=int((PM.floor_effects(e, t) > 0).sum()),
                                 n_improve=int((PM.floor_effects(e, t) < 0).sum()),
                                 total_positive_damage=tot,
                                 share_top_1pct=float(srt[:max(1, int(np.ceil(.01*len(e))))].sum()/tot)
                                 if tot > 0 else None,
                                 share_top_5pct=float(srt[:max(1, int(np.ceil(.05*len(e))))].sum()/tot)
                                 if tot > 0 else None))
    report['top_leverage_by_floor'] = rows

    # ---- 4.3 context dependence across endpoints ---------------------------
    rows = []
    for fam, tab in sorted(fams.items()):
        cl = sorted(tab)
        for i, ep1 in enumerate(ENDPOINTS):
            for ep2 in ENDPOINTS[i + 1:]:
                x = np.array([tab[c][ep1] for c in cl])
                y = np.array([tab[c][ep2] for c in cl])
                rows.append(dict(family=fam, endpoint_a=ep1, endpoint_b=ep2,
                                 endpoint_a_class=tasks.ENDPOINTS[ep1][2],
                                 endpoint_b_class=tasks.ENDPOINTS[ep2][2],
                                 n_cells=len(cl),
                                 spearman_after_tying=PM.tied_spearman(x, y, FLOOR),
                                 sign_agreement_above_floor=float(np.mean(
                                     np.sign(PM.floor_effects(x, FLOOR)) ==
                                     np.sign(PM.floor_effects(y, FLOOR)))),
                                 tails=[tail_overlap(x, y, f) for f in TAIL_FRACTIONS]))
    report['endpoint_context_dependence'] = rows

    # ---- 4.4 additivity at realistic error-set sizes -----------------------
    S = D['C'] > 0
    pos = [tuple(map(int, t)) for t in np.argwhere(S)]
    zer = [tuple(map(int, t)) for t in np.argwhere(~S)]
    rng = np.random.default_rng(MULTI_SEED)
    jobs = []
    for size in ERROR_SET_SIZES:
        for rep in range(N_REALIZATIONS):
            nd = size // 2
            na = size - nd
            dels = [pos[j] for j in rng.choice(len(pos), nd, replace=False)]
            adds = [zer[j] for j in rng.choice(len(zer), na, replace=False)]
            jobs.append((f'multi|{size}|{rep}', dels, adds, 'reference_row_median'))
    print(f'additivity probe: {len(jobs)} joint perturbations on {workers} workers',
          flush=True)
    t0 = time.time()
    out_path = RAW / 'multi_error_sets.jsonl'
    with StageLock(RESULTS / 'locks/robustness.lock', 'robustness'):
        with open(out_path, 'w') as fh, Pool(workers, initializer=_init) as pool:
            multi = []
            for rec in pool.imap_unordered(_multi, jobs, chunksize=2):
                fh.write(json.dumps(rec, allow_nan=False, default=float) + '\n')
                multi.append(rec)
    print(f'  done in {(time.time()-t0)/60:.1f} min', flush=True)

    dtab = fams['deletion']
    atab = fams['addition[reference_row_median]']
    rows = []
    for rec in multi:
        if not rec.get('evaluated'):
            rows.append(dict(job_id=rec['job_id'], n_changed_cells=rec['n_changed_cells'],
                             evaluated=False, failure=rec['failure']))
            continue
        for ep in ENDPOINTS:
            pred = sum(dtab[tuple(c)][ep] for c in rec['deletions'] if tuple(c) in dtab) + \
                   sum(atab[tuple(c)][ep] for c in rec['additions'] if tuple(c) in atab)
            obs = rec[ep] - full[ep]
            rows.append(dict(job_id=rec['job_id'], endpoint=ep, evaluated=True,
                             n_changed_cells=rec['n_changed_cells'],
                             n_deletions=rec['n_deletions'], n_additions=rec['n_additions'],
                             predicted_additive_effect=float(pred),
                             observed_effect=float(obs),
                             interaction=float(obs - pred),
                             abs_interaction=float(abs(obs - pred)),
                             relative_interaction=float(abs(obs - pred) / max(abs(obs), 1e-12))))
    report['additivity_rows'] = rows
    summ = []
    for size in ERROR_SET_SIZES:
        for ep in ENDPOINTS:
            sub = [r for r in rows if r.get('evaluated') and r.get('endpoint') == ep
                   and r['n_changed_cells'] == size]
            if not sub:
                continue
            p = np.array([r['predicted_additive_effect'] for r in sub])
            o = np.array([r['observed_effect'] for r in sub])
            summ.append(dict(n_changed_cells=size, endpoint=ep, n=len(sub),
                             pearson=float(np.corrcoef(p, o)[0, 1]) if len(sub) > 2 else None,
                             calibration_slope=float(np.polyfit(p, o, 1)[0]) if len(sub) > 2 else None,
                             sign_accuracy=float(np.mean(np.sign(p) == np.sign(o))),
                             mean_abs_interaction=float(np.mean(np.abs(o - p))),
                             mean_abs_observed=float(np.mean(np.abs(o))),
                             interaction_share_of_effect=float(
                                 np.mean(np.abs(o - p)) / max(np.mean(np.abs(o)), 1e-12)),
                             n_nonconvergent=sum(
                                 1 for r in rows if not r.get('evaluated')
                                 and r.get('n_changed_cells') == size)))
    report['additivity_summary'] = summ

    (AUDIT.parent / 'robustness.json').write_text(
        json.dumps(report, indent=2, default=float) + '\n')
    print('\n-- 4.3 cross-endpoint top-5% tail overlap (deletions) --')
    for r in report['endpoint_context_dependence']:
        if r['family'] != 'deletion':
            continue
        t5 = [t for t in r['tails'] if t['fraction'] == 0.05][0]
        print(f"  {r['endpoint_a']:20s} vs {r['endpoint_b']:20s} "
              f"rho={r['spearman_after_tying']:+.3f} "
              f"top5%overlap={t5['overlap_fraction']:.3f} "
              f"lift={t5['lift_over_chance']:.1f}x")
    print('\n-- 4.4 additivity --')
    for r in report['additivity_summary']:
        if r['endpoint'] in ('p3_log10_rmse', 'p5_log10_rmse'):
            print(f"  size={r['n_changed_cells']:3d} {r['endpoint']:18s} n={r['n']:3d} "
                  f"pearson={r['pearson']:.3f} slope={r['calibration_slope']:.3f} "
                  f"|interaction|/|effect|={r['interaction_share_of_effect']:.3f}")
    return report


if __name__ == '__main__':
    main(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 9)
