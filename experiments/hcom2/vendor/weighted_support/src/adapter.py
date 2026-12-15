"""Paths, config and read-only reuse of the authoritative hCom2* machinery.

Nothing here reimplements the simulator, the resource refit or the functional rule.
The upstream packages own them:
  ecological_simulator          model equations, resource fit, prediction
  simulation_bridge  refit/score bridge, frozen sufficiency rule
  logistic_support      splits, policies, metrics, unweighted support
"""
from pathlib import Path
import sys, os, json, hashlib

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PREV = REPO / 'logistic_support'
SIM = REPO / 'ecological_simulator'
BRIDGE_PKG = REPO / 'simulation_bridge'
RESULTS = ROOT / 'results'
RAW = RESULTS / 'raw_runs'
TABLES = RESULTS / 'tables'
FIGURES = RESULTS / 'figures'
PROVENANCE = ROOT / 'provenance'

os.environ.setdefault('MPLCONFIGDIR', str(SIM / '.mplconfig'))
# This package and the previous one both define run_ecology, make_tables, make_figures
# and controls, so THIS package's src must come first on sys.path. Inserting at 0 in
# order would reverse that, hence the explicit reversed() and the final re-insert.
for extra in reversed((PREV / 'src', BRIDGE_PKG / 'scripts', SIM / 'scripts', SIM / '.deps')):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
_own = str(ROOT / 'src')


def _own_src_first():
    """Re-assert this package's src at the front.

    `ecological_adapter` performs its own sys.path inserts when imported, which would
    otherwise push the upstream `controls.py` and friends ahead of ours.
    """
    if _own in sys.path:
        sys.path.remove(_own)
    sys.path.insert(0, _own)


_own_src_first()

import numpy as np
import pandas as pd
import ecological_adapter as _prev          # owns simulate / references / geometry
import validation_splits as _splits         # owns the frozen cell splits
import reconstruction_policies as _rp
import metrics as _mt
import support_logistic as _unweighted      # the exact original support fitter

_own_src_first()   # the imports above re-ordered sys.path; put this package back in front

simulate = _prev.simulate
references = _prev.references
geometry = _prev.geometry
score = _prev.score
inputs = _prev.inputs
consumption = _prev.consumption
cell_split = _splits.cell_split
observed_mask = _splits.observed_mask

DEPENDENCIES = {
    'simulator': SIM / 'scripts/model.py',
    'resource_refit_and_rule': BRIDGE_PKG / 'scripts/bridge.py',
    'oracle_strength_model': BRIDGE_PKG / 'scripts/support_model.py',
    'frozen_splits': PREV / 'src/validation_splits.py',
    'unweighted_support_model': PREV / 'src/support_logistic.py',
    'conditional_strength_model': PREV / 'src/strength_conditional.py',
    'generation_policies': PREV / 'src/reconstruction_policies.py',
    'matrix_metrics': PREV / 'src/metrics.py',
    'consumption_matrix': SIM / 'results/consumption_63x98.csv',
    'production_matrix': SIM / 'results/production_inputs_63x98.csv',
    'abundances': SIM / 'results/hcom2_abundances_model_ready.csv',
}


def config():
    import yaml
    return yaml.safe_load((ROOT / 'CONFIG_TRAFFIC.yaml').read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(repr(o))


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, default=_default) + '\n')


def dependency_report():
    rows = []
    for role, path in DEPENDENCIES.items():
        rows.append(dict(role=role, path=str(path.relative_to(REPO)), present=path.exists(),
                         sha256=sha256(path) if path.exists() else None,
                         bytes=path.stat().st_size if path.exists() else None))
    return rows
