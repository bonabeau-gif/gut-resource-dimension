"""Deterministic locations of the included hCom2* scientific components.

Every component needed by the hCom2* model is inside this distribution.
The computational code does not look for adjacent workspaces or user files.
"""
from pathlib import Path
PKG=Path(__file__).resolve().parents[1]
VENDOR=PKG/'vendor'
COMPONENTS={
    'simulator':'ecological_simulator',
    'bridge':'simulation_bridge',
    'logistic':'logistic_support',
    'traffic':'weighted_support',
}

def workspace(prefer_vendor=True):
    if not VENDOR.is_dir() or any(not (VENDOR/v).is_dir() for v in COMPONENTS.values()):
        raise FileNotFoundError('The package is missing one of its embedded hCom2* components')
    return VENDOR

def upstream(prefer_vendor=True):
    base=workspace()
    return {key:base/name for key,name in COMPONENTS.items()}

def using_vendored():
    return True

RESULTS=PKG/'results'
AUDIT=RESULTS/'audit'
RAW=RESULTS/'raw_runs'
TABLES=RESULTS/'tables'
FIGURES=RESULTS/'figures'
