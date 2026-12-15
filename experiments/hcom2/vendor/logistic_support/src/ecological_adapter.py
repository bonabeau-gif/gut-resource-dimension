"""Read-only reuse of the authoritative hCom2* serial-dilution model.

Nothing here reimplements the simulator or the resource refit. The upstream
package `ecological_simulator` owns the equations; the package
`simulation_bridge` owns the refit/score bridge, including
the frozen functional-sufficiency rule. Both are imported, never copied.
"""
from pathlib import Path
import sys, os, json, hashlib

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
UPSTREAM = REPO / 'ecological_simulator'
BRIDGE_PKG = REPO / 'simulation_bridge'
RESULTS = ROOT / 'results'
RAW = RESULTS / 'raw_runs'
TABLES = RESULTS / 'tables'
FIGURES = RESULTS / 'figures'
PROVENANCE = ROOT / 'provenance'

os.environ.setdefault('MPLCONFIGDIR', str(UPSTREAM / '.mplconfig'))
for extra in (BRIDGE_PKG / 'scripts', UPSTREAM / 'scripts', UPSTREAM / '.deps'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import pandas as pd
import bridge as _bridge          # authoritative refit + functional score
import rank_experiment as _rank   # authoritative geometry + NMF + refit_predict

CONFIG_PATH = ROOT / 'CONFIG.yaml'


def config():
    import yaml
    return yaml.safe_load(CONFIG_PATH.read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=False, default=_default) + '\n')


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(repr(o))


def inputs():
    """Exact baseline inputs: consumption, production, abundances, fit targets."""
    return _bridge.get_data()


def consumption():
    c, p, a, prev, nxt, obs = inputs()
    return c, p


def references():
    """(full-model P3 Pearson, full-model P3 log10 RMSE, monoculture-null P3 log10 RMSE)."""
    return _bridge.references()


def simulate(c_hat, p, save_path=None):
    """Independent resource refit + passage-3 prediction + frozen sufficiency score.

    Delegates to the upstream bridge, so every candidate matrix passes through
    exactly the protocol used for the published baseline, NMF and oracle-support
    comparisons. Failures are returned, never silently dropped.
    """
    return _bridge.simulate(c_hat, p, save_path=save_path)


def geometry(m):
    return _bridge.geometry(m)


def score(row):
    return _bridge.score(row)


def functional_rule(g, pearson_drop, converged, cfg=None):
    """Restate the frozen rule locally for unit testing; must agree with the bridge."""
    cfg = cfg or config()['functional_rule']
    return bool(g >= cfg['min_retained_improvement']
                and pearson_drop <= cfg['max_pearson_drop']
                and converged)
