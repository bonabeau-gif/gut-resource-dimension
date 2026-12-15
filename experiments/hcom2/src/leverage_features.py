"""Section 2.1: permitted features for predicting single-link ecological leverage.

Nothing here reads a leverage label, an ecological score, or any entry of the
matrix outside `visible`. Two settings are supported and must be reported
separately:

TRANSDUCTIVE   `visible` is the whole matrix. The complete measured C is given
               and only the ecological impacts are withheld. This is the primary
               setting: the scientific question is whether the measured matrix
               alone tells you which links matter ecologically.
INDUCTIVE      `visible` hides some entries of C. Degrees, totals, similarities
               and factorizations are then recomputed from the visible part
               only, so no withheld entry informs any feature.

Annotation provenance, per acceptance test 7:
  strain genus   parsed from the deposited strain label in
                 `consumption_63x98.csv` (e.g. `Acidaminococcus-fermentans-DSM-20731`
                 -> `Acidaminococcus`). Authentic identifier, present in the
                 deposited data, 63/63 coverage, no external lookup, no licence
                 question. Taxonomy only; no genome or pathway is claimed.
  resource       the deposited column labels are the integers 1..98, anonymous
                 metabolite-cluster indices with no chemical identity. No
                 KEGG/MetaCyc/ChEBI mapping exists in this workspace, and none is
                 guessed. Resource-side chemical features are therefore OMITTED
                 and the blocker is recorded, not worked around.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import upstream

_U = upstream()
if str(_U['traffic'] / 'src') not in sys.path:
    sys.path.insert(0, str(_U['traffic'] / 'src'))
import traffic_features as _traffic

EPS = 1e-12
EMBED_RANK = 6


def genus_labels(strain_names):
    return [str(s).split('-')[0] for s in strain_names]


def _safe_div(a, b):
    return np.asarray(a, float) / np.maximum(np.asarray(b, float), EPS)


def build_features(C, visible=None, strain_names=None, embed_rank=EMBED_RANK):
    """Per-cell feature matrix for all 63*98 cells, row-major.

    `C` is the matrix as known to the model. `visible` is a boolean mask of the
    entries the model may use; cells outside it contribute to no feature. The
    returned `X` has one row per cell in `numpy.ndindex` order.
    """
    C = np.asarray(C, float)
    n, m = C.shape
    vis = np.ones_like(C, bool) if visible is None else np.asarray(visible, bool)
    Cv = np.where(vis, C, 0.0)
    S = (Cv > 0) & vis

    strain_deg = S.sum(1).astype(float)
    res_deg = S.sum(0).astype(float)
    strain_sum = Cv.sum(1)
    res_sum = Cv.sum(0)
    n_vis_row = vis.sum(1).astype(float)
    n_vis_col = vis.sum(0).astype(float)

    # traffic and degree proxies, from the owning upstream module, computed on the
    # visible cells only exactly as that module requires
    _prox = _traffic.proxies(Cv, S, vis)
    traffic = np.asarray(_prox['traffic'], float).ravel()
    degree_proxy = np.asarray(_prox['degree'], float).ravel()
    assert traffic.size == m and degree_proxy.size == m

    # co-utilisation similarity on the visible support
    Sf = S.astype(float)
    rn = np.sqrt((Sf ** 2).sum(1, keepdims=True))
    cn = np.sqrt((Sf ** 2).sum(0, keepdims=True))
    strain_sim = (Sf @ Sf.T) / np.maximum(rn * rn.T, EPS)      # 63x63
    res_sim = (Sf.T @ Sf) / np.maximum(cn.T * cn, EPS)          # 98x98
    np.fill_diagonal(strain_sim, 0.0)
    np.fill_diagonal(res_sim, 0.0)
    mean_strain_sim = strain_sim.mean(1)
    mean_res_sim = res_sim.mean(1)

    # constrained low-rank embedding of the visible matrix
    k = min(embed_rank, min(n, m) - 1)
    U, sv, Vt = np.linalg.svd(Cv, full_matrices=False)
    U, sv, Vt = U[:, :k], sv[:k], Vt[:k]
    recon = (U * sv) @ Vt
    resid = Cv - recon
    leading_energy = float((sv[0] ** 2) / max((sv ** 2).sum(), EPS))

    # linear-response proxy from the model's own structure, with no outcome:
    # a cell's share of its strain's uptake times its resource's contested share
    row_share = _safe_div(Cv, strain_sum[:, None])
    col_share = _safe_div(Cv, res_sum[None, :])
    contested = _safe_div(res_deg, n_vis_col)

    gen = genus_labels(strain_names) if strain_names is not None else ['?'] * n
    uniq = sorted(set(gen))
    gidx = np.array([uniq.index(g) for g in gen])
    gsize = np.array([gen.count(g) for g in gen], float)
    gmean_deg = np.array([strain_deg[gidx == gidx[i]].mean() for i in range(n)])

    names, cols = [], []

    def put(name, arr):
        names.append(name)
        cols.append(np.asarray(arr, float).ravel())

    I, A = np.meshgrid(np.arange(n), np.arange(m), indexing='ij')
    put('is_observed_positive', S.astype(float))
    put('link_strength_if_positive', np.where(S, Cv, 0.0))
    put('log_link_strength_if_positive', np.where(S, np.log10(np.maximum(Cv, EPS)), 0.0))
    put('strain_degree', strain_deg[I])
    put('resource_degree', res_deg[A])
    put('strain_degree_fraction', (strain_deg / np.maximum(n_vis_row, EPS))[I])
    put('resource_degree_fraction', (res_deg / np.maximum(n_vis_col, EPS))[A])
    put('strain_uptake_total', strain_sum[I])
    put('resource_uptake_total', res_sum[A])
    put('resource_traffic', traffic[A])
    put('resource_degree_proxy', degree_proxy[A])
    put('resource_popularity', (res_deg / max(n, 1))[A])
    put('normalised_uptake_within_strain', row_share)
    put('normalised_uptake_within_resource', col_share)
    put('resource_contested_share', contested[A])
    put('mean_strain_cosine_similarity', mean_strain_sim[I])
    put('mean_resource_cosine_similarity', mean_res_sim[A])
    put('strain_resource_similarity_product', (mean_strain_sim[:, None] * mean_res_sim[None, :]))
    put('lowrank_reconstruction', recon)
    put('lowrank_residual', resid)
    put('lowrank_abs_residual', np.abs(resid))
    put('strain_leading_factor', U[:, 0][I])
    put('resource_leading_factor', Vt[0][A])
    put('linear_response_proxy', row_share * contested[None, :])
    put('strain_genus_size', gsize[I])
    put('strain_genus_mean_degree', gmean_deg[I])

    X = np.column_stack(cols)
    assert X.shape == (n * m, len(names))
    assert np.all(np.isfinite(X)), 'non-finite feature produced'
    return dict(X=X, feature_names=names, shape=(n, m),
                cell_index=np.column_stack([I.ravel(), A.ravel()]),
                strain_of_cell=I.ravel(), resource_of_cell=A.ravel(),
                genus_of_cell=gidx[I].ravel(),
                is_positive=S.ravel(),
                diagnostics=dict(embed_rank=int(k), leading_energy=leading_energy,
                                 n_visible=int(vis.sum()),
                                 setting=('transductive' if visible is None or vis.all()
                                          else 'inductive')),
                annotation_provenance=dict(
                    strain_genus=dict(source='parsed from the deposited strain label',
                                      coverage=f'{n}/{n}', n_distinct=len(uniq),
                                      external_lookup=False),
                    resource_chemistry=dict(
                        source=None, coverage='0/98',
                        blocker='deposited resource labels are anonymous cluster '
                                'integers 1..98; no verifiable chemical identifier '
                                'exists in this workspace',
                        omitted=True)))
