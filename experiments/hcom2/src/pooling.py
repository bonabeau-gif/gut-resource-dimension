"""Resource-variable pooling with independent refitting of the ecological model.

The groups are defined by measured consumer sets or by a seeded random partition.
Resource uptake within a pool is the maximum of member uptake strengths.
Positive resource supplies weight production coefficients; an unsupplied group
uses an unweighted mean. The ecological simulator fits pool supplies independently.

A pool replaces its constituent resources as a state variable. This is distinct
from factoring the original 63 x 98 consumption matrix.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist

import sim
PKG = Path(__file__).resolve().parents[1]


def reference_supply(c: np.ndarray, p: np.ndarray) -> np.ndarray:
    _, _, _, prev, nxt, _ = sim.get_data()
    r, _, _, _ = sim.model.fit_resources(
        c, p, prev.copy(), nxt.copy(), biomass_mode='weighted',
        objective='growth', include_dilution=False)
    return r


def cluster_partition(c: np.ndarray, k: int, source_ids: np.ndarray) -> list[np.ndarray]:
    """Exactly k groups from average-linkage Jaccard distance between columns."""
    source_ids = np.asarray(source_ids, dtype=int)
    if k < 1 or k > len(source_ids):
        raise ValueError('k must be in 1..number of selected resources')
    if k == len(source_ids):
        return [np.asarray([j]) for j in source_ids]
    if k == 1:
        return [source_ids]
    observed = (c[:, source_ids] > 0).T.astype(bool)
    distances = pdist(observed, metric='jaccard')
    groups = cut_tree(linkage(distances, method='average'), n_clusters=[k]).ravel()
    return [source_ids[groups == g] for g in sorted(set(groups))]


def random_partition(source_ids: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """Seeded partitions with nonempty groups, used as an uninformed comparator."""
    source_ids = np.asarray(source_ids, int)
    if not 1 <= k <= len(source_ids):
        raise ValueError('invalid pool count')
    rng = np.random.default_rng(seed)
    ids = rng.permutation(source_ids)
    groups = np.array_split(ids, k)
    return [np.sort(a) for a in groups]


def pool_matrices(c: np.ndarray, p: np.ndarray, r: np.ndarray,
                  groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Build complete consumption/production tables for resource pools."""
    n_resources = c.shape[1]
    all_ids = np.concatenate(groups)
    if len(all_ids) != n_resources or len(set(all_ids)) != n_resources or set(all_ids) != set(range(n_resources)):
        raise ValueError('each original resource must occur in exactly one group')
    new_c = np.column_stack([np.max(c[:, ids], axis=1) for ids in groups])
    new_p = np.column_stack([
        np.average(p[:, ids], axis=1, weights=r[ids]) if np.sum(r[ids]) > 0
        else np.mean(p[:, ids], axis=1) for ids in groups])
    return new_c, new_p


def grouping(c: np.ndarray, r: np.ndarray, k: int, method: str = 'consumers',
             seed: int = 0, supply_aware: bool = True) -> list[np.ndarray]:
    if supply_aware:
        supplied = np.flatnonzero(r > 0)
        inactive = np.flatnonzero(r == 0)
        if method == 'consumers':
            groups = cluster_partition(c, k, supplied)
        elif method == 'random':
            groups = random_partition(supplied, k, seed)
        else:
            raise ValueError(method)
        return groups + ([inactive] if inactive.size else [])
    ids = np.arange(c.shape[1])
    if method == 'consumers':
        return cluster_partition(c, k, ids)
    if method == 'random':
        return random_partition(ids, k, seed)
    raise ValueError(method)


def evaluate(k: int, method: str = 'consumers', seed: int = 0,
             supply_aware: bool = True, passages: int = 3) -> dict:
    c, p = sim.matrices()
    r = reference_supply(c, p)
    parts = grouping(c, r, k, method, seed, supply_aware)
    pooled_c, pooled_p = pool_matrices(c, p, r, parts)
    info = sim.evaluate(pooled_c, pooled_p)
    if passages == 6:
        import tasks
        import pandas as pd
        measured = tasks.evaluate_matrix(pooled_c, pooled_p, passages=6)
        baselines = pd.read_csv(PKG / 'frozen/generalization/table1_endpoint_reference_values.csv')
        for passage in (4, 5, 6):
            endpoint = f'p{passage}_log10_rmse'
            anchor = baselines[baselines.endpoint == endpoint].iloc[0]
            metric = float(measured[endpoint])
            info[endpoint] = metric
            info[f'p{passage}_G'] = float((anchor.monoculture_null_value-metric) /
                                     (anchor.monoculture_null_value-anchor.full_matrix_value))
    return dict(method=method, supplied_pool_count=k if supply_aware else None,
                pool_count=len(parts), supply_aware=supply_aware, seed=seed,
                groups=[v.tolist() for v in parts],
                **info)


def main():
    import argparse
    ap=argparse.ArgumentParser(description='Evaluate resource-variable pooling in the measured hCom2* community')
    ap.add_argument('--k',nargs='+',type=int,default=[25,26,30,38])
    ap.add_argument('--method',choices=['consumers','random'],default='consumers')
    ap.add_argument('--passages',type=int,choices=[3,6],default=3)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--all-resources',action='store_true',help='cluster 98 resources rather than only fitted supplied resources')
    ap.add_argument('--out',default=None,help='JSON record written after all runs')
    a=ap.parse_args()
    rows=[]
    for k in a.k:
        row=evaluate(k,a.method,a.seed,not a.all_resources,passages=a.passages)
        rows.append(row)
        print(json.dumps({x:row[x] for x in ('method','pool_count','p3_log10_rmse','retained_improvement','p3_pearson','sufficient','model_converged')},allow_nan=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
