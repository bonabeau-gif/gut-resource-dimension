"""Multi-endpoint single-link leverage census.

Re-runs every single-cell intervention of the 63x98 matrix and records its effect
on **every** endpoint in `tasks.ENDPOINTS`, not only passage three. One simulator
call yields all passages, so the extra endpoints cost no extra compute.

The passage-three column must reproduce the archived census bit-exactly; that is
checked by `src/check_census_parity.py` and is the guarantee that nothing about
the frozen pipeline moved.
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks, perturb
from paths import RAW, RESULTS
from stagelock import StageLock

METRIC_KEYS = [f'p{k}_{m}' for k in range(1, tasks.MAX_PASSAGE + 1)
               for m in ('log10_rmse', 'pearson', 'spearman')] + \
              ['growth_log10_rmse', 'growth_pearson', 'growth_spearman']
DIAG_KEYS = ['model_converged', 'fit_relative_change', 'forward_relative_residual',
             'nonzero_resources', 'fit_iterations', 'resources_supplied',
             'resources_active', 'zero_consumption_rows', 'numerical_warning_count',
             'failure', 'evaluated']

_D = None
_GRIDS = None


def _init():
    global _D, _GRIDS
    _D = tasks.observations()
    _GRIDS = perturb.magnitude_grids(_D['C'])


def _one(job):
    kind, i, a, scheme = job
    C = _D['C']
    if kind == 'deletion':
        A = perturb.delete(C, i, a)
        mag = float(C[i, a])
    else:
        A = perturb.add(C, i, a, _GRIDS[scheme])
        mag = float(_GRIDS[scheme][i, a])
    t0 = time.time()
    r = tasks.evaluate_matrix(A, _D['P'], _D)
    rec = dict(job_id=f'{kind[:3]}|{i}|{a}|{scheme or "-"}', kind=kind,
               strain=int(i), resource=int(a), magnitude_scheme=scheme,
               intervention_magnitude=mag,
               original_strength=(float(C[i, a]) if kind == 'deletion' else 0.0),
               n_changed_cells=1, elapsed_seconds=round(time.time() - t0, 4))
    for k in METRIC_KEYS:
        rec[k] = r.get(k)
    for k in DIAG_KEYS:
        rec[k] = r.get(k)
    return rec


def jobs(C):
    s = perturb.support(C)
    out = [('deletion', int(i), int(a), None) for i, a in np.argwhere(s)]
    for scheme in perturb.SCHEMES:
        out += [('addition', int(i), int(a), scheme) for i, a in np.argwhere(~s)]
    return out


def main(workers=9, shard=RAW / 'census_multi_endpoint.jsonl'):
    D = tasks.observations()
    allj = jobs(D['C'])
    done = set()
    if Path(shard).exists():
        for line in Path(shard).read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)['job_id'])
    todo = [j for j in allj
            if f'{j[0][:3]}|{j[1]}|{j[2]}|{j[3] or "-"}' not in done]
    print(f'census: {len(allj)} interventions, {len(done)} already recorded, '
          f'{len(todo)} to run on {workers} workers', flush=True)
    if not todo:
        print('nothing to do', flush=True)
        return
    t0 = time.time()
    n = 0
    with StageLock(RESULTS / 'locks/census.lock', 'census'):
        with open(shard, 'a') as fh, Pool(workers, initializer=_init) as pool:
            for rec in pool.imap_unordered(_one, todo, chunksize=16):
                fh.write(json.dumps(rec, allow_nan=False) + '\n')
                n += 1
                if n % 500 == 0:
                    el = time.time() - t0
                    print(f'  {n}/{len(todo)} in {el/60:.1f} min '
                          f'({n/el:.1f}/s, eta {(len(todo)-n)/(n/el)/60:.1f} min)',
                          flush=True)
                    fh.flush()
    print(f'census done: {n} records in {(time.time()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 9)
