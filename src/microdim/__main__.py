"""Command-line interface for the microbial dimensionality reproducibility package."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]

def execute(script:str,*arguments:str):
    env=os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS','1')
    env.setdefault('OMP_NUM_THREADS','1')
    env.setdefault('MKL_NUM_THREADS','1')
    subprocess.run([sys.executable,str(ROOT/script),*arguments],check=True,cwd=ROOT,env=env)

def main():
    parser=argparse.ArgumentParser(prog='python -m microdim',description='Run reproducibility checks, scientific analyses and manuscript graphics')
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('verify',help='Offline hCom2 baseline, numerical tables, and tests')
    sub.add_parser('figures',help='Generate the scientific figure panels from included numeric tables')
    sub.add_parser('smoke',help='Execute local masked logistic support and weighting checks')
    sub.add_parser('theory',help='Verify consumer-resource reduction by simulation')
    sub.add_parser('calibration',help='Run a small synthetic rank-selection calibration')
    h=sub.add_parser('hcom2',help='Run an hCom2 experiment, see --task')
    h.add_argument('task',choices=['verify','smoke','support','traffic','census','leverage','ecology','robustness',
         'storage','support-matrix-grid','support-ecology-grid','traffic-screen-grid','traffic-ecology-grid','traffic-controls'])
    h.add_argument('--workers',type=int,default=4)
    pool=sub.add_parser('pool',help='Pool resource state variables and refit the ecological simulator')
    pool.add_argument('--k',type=int,nargs='+',default=[25,30,38]); pool.add_argument('--method',choices=['consumers','random'],default='consumers')
    pool.add_argument('--seed',type=int,default=0);pool.add_argument('--all-resources',action='store_true')
    pool.add_argument('--passages',type=int,choices=[3,6],default=3)
    pool.add_argument('--out',type=str)
    sub.add_parser('cohorts',help='Run cohort regressions on processed paired data')
    sub.add_parser('niche',help='Fit the abundance-based niche estimator on paired data')
    sub.add_parser('ho',help='Run the experimental sharing-network benchmark on source data')
    a=parser.parse_args()
    if a.action=='verify':
        execute('scripts/verify_manifest.py')
        execute('scripts/run_hcom2.py','verify')
        execute('scripts/validate_frozen.py')
        execute('scripts/verify_tables.py')
        subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
    elif a.action=='figures':execute('scripts/build_manuscript_figures.py')
    elif a.action=='smoke':execute('scripts/run_hcom2.py','smoke')
    elif a.action=='theory':execute('scripts/run_consumer_resource_verification.py')
    elif a.action=='calibration':execute('scripts/run_rank_calibration.py','--smoke')
    elif a.action=='hcom2':execute('scripts/run_hcom2.py',a.task,'--workers',str(a.workers))
    elif a.action=='pool':
        args=['--k',*map(str,a.k),'--method',a.method,'--seed',str(a.seed),'--passages',str(a.passages)]
        if a.all_resources:args.append('--all-resources')
        if a.out:args.extend(['--out',a.out])
        execute('experiments/hcom2/src/pooling.py',*args)
    elif a.action=='cohorts':execute('scripts/run_cohort_benchmark.py')
    elif a.action=='niche':execute('scripts/run_niche_dimension.py')
    elif a.action=='ho':execute('scripts/run_ho_validation.py')

if __name__=='__main__':main()
