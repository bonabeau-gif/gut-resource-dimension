"""Single-cell perturbations, built to the archived conventions.

Both addition magnitude schemes are the prespecified ones from the archived
`CONFIG.yaml`. `reference_row_median` is recomputed from the reference matrix;
`reconstruction_matched` calls the same frozen conditional-strength model with
the same k, seed and regularization.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import upstream

_U = upstream()
for _p in (_U['logistic'] / 'src', _U['traffic'] / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import strength_conditional as _strength

RECONSTRUCTION_MATCHED = dict(k_strength=12, seed=20260101, regularization=1.0e-6)
SCHEMES = ('reference_row_median', 'reconstruction_matched')


def support(C):
    return np.asarray(C, float) > 0


def reference_row_median(C):
    C = np.asarray(C, float)
    s = support(C)
    pos = C[s]
    lo, hi = float(pos.min()), float(pos.max())
    gmed = float(np.median(pos))
    out = np.empty(C.shape[0])
    fallback = []
    for i in range(C.shape[0]):
        row = C[i][s[i]]
        if row.size == 0:
            out[i] = gmed
            fallback.append(i)
        else:
            out[i] = float(np.median(row))
    out = np.clip(out, lo, hi)
    assert not fallback, 'the row-median fallback fired; the archive asserts it never does'
    return np.repeat(out[:, None], C.shape[1], axis=1)


def reconstruction_matched(C):
    cfg = RECONSTRUCTION_MATCHED
    pred, theta, info = _strength.fit(np.asarray(C, float), support(C),
                                      k=cfg['k_strength'], seed=cfg['seed'],
                                      regularization=cfg['regularization'])
    return np.asarray(pred, float)


def magnitude_grids(C):
    return {'reference_row_median': reference_row_median(C),
            'reconstruction_matched': reconstruction_matched(C)}


def delete(C, i, a):
    C = np.asarray(C, float)
    if not C[i, a] > 0:
        raise ValueError(f'deletion target is not a positive cell: {i},{a}')
    out = C.copy()
    out[i, a] = 0.0
    return out


def add(C, i, a, grid):
    C = np.asarray(C, float)
    if C[i, a] > 0:
        raise ValueError(f'addition target is already positive: {i},{a}')
    v = float(np.asarray(grid, float)[i, a])
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f'nonfinite or nonpositive addition magnitude at {i},{a}')
    out = C.copy()
    out[i, a] = v
    return out
