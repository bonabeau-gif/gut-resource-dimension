"""Unified interface to the included ecological simulator and frozen scoring rule.

Every candidate input undergoes independent resource-parameter refitting before
prediction. The computational equations are implemented locally.
"""
import hashlib, os, sys
import numpy as np

from paths import upstream, PKG

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

_U = upstream()
os.environ.setdefault('MPLCONFIGDIR', str(_U['simulator'] / '.mplconfig'))

_OWN = str(PKG / 'src')
for _extra in reversed((_U['traffic'] / 'src', _U['logistic'] / 'src',
                        _U['bridge'] / 'scripts', _U['simulator'] / 'scripts',
                        _U['simulator'] / '.deps')):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))


def _own_first():
    if _OWN in sys.path:
        sys.path.remove(_OWN)
    sys.path.insert(0, _OWN)


_own_first()
import bridge as _bridge                 # authoritative refit + frozen sufficiency rule
import model as _model                   # authoritative serial-dilution equations
_own_first()

simulate = _bridge.simulate
score = _bridge.score
references = _bridge.references
get_data = _bridge.get_data
verify_upstream = _bridge.verify_upstream
model = _model

# frozen rule constants, read from the owner rather than restated
FROZEN_RULE = dict(min_retained_improvement=0.95, max_pearson_drop=0.03,
                   require_model_converged=True,
                   source=str((_U['bridge'] / 'scripts/bridge.py').name))


def matrices():
    c, p, a, prev, nxt, obs = get_data()
    return np.asarray(c.values, float), np.asarray(p.values, float)


def labels():
    c, p, a, prev, nxt, obs = get_data()
    return list(c.index.astype(str)), list(c.columns.astype(str))


def array_hash(a):
    a = np.ascontiguousarray(np.asarray(a, float))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def evaluate(c, p):
    """One scoring call: independent resource refit, passages, frozen rule."""
    row = simulate(np.asarray(c, float), np.asarray(p, float))
    row = dict(row)
    row.update(score(row))
    row['matrix_sha256'] = array_hash(c)
    return row
