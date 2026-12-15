#!/usr/bin/env python3
"""Offline reproducibility gate: executable baseline, figure data, and tests."""
import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for args in [
    [sys.executable,'scripts/run_hcom2.py','verify'],
    [sys.executable,'scripts/validate_frozen.py'],
    [sys.executable,'scripts/verify_tables.py'],
    [sys.executable,'scripts/build_manuscript_figures.py'],
    [sys.executable,'-m','pytest','-q']
]:
    print('$',' '.join(args),flush=True)
    subprocess.run(args,cwd=ROOT,check=True)
