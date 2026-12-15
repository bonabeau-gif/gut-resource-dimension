"""Read-only bridge to the hash-verified upstream computational system."""
import sys, os, json, hashlib, warnings
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
UP=ROOT.parent/'ecological_simulator'
OUT=ROOT/'results'
sys.path.insert(0,str(UP/'scripts'))
import numpy as np
import pandas as pd
import rank_experiment as upstream_rank
import model as upstream_model
from baseline import inputs
POLICY=json.loads((ROOT/'config/experiment_policy.json').read_text())

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
@lru_cache(maxsize=1)
def get_data():
    c,p,a,prev,nxt,obs=inputs()
    return c,p,a,prev,nxt,obs

@lru_cache(maxsize=1)
def references():
    m=pd.read_csv(UP/'results/baseline_metrics.csv')
    f=m[(m.protocol=='archived_code')&(m.passage==3)].iloc[0]
    n=m[(m.protocol=='archived_code_monoculture_null')&(m.passage==3)].iloc[0]
    return float(f.pearson),float(f.log10_rmse),float(n.log10_rmse)

def score(row):
    r,full,null=references()
    if 'p3_log10_rmse' not in row:return dict(retained_improvement=None,pearson_drop=None,sufficient=False)
    g=(null-row['p3_log10_rmse'])/(null-full);drop=r-row['p3_pearson']
    return dict(retained_improvement=float(g),pearson_drop=float(drop),
                sufficient=bool(g>=.95 and drop<=.03 and row['model_converged']))

def simulate(c,p,save_path=None):
    """Independently refit every perturbation; retain singular-design failures.

    All-zero consumption columns are unobservable resources. Remove those
    columns from C and P together before calling the unchanged upstream model.
    No abundance, edge or biomass floor is added to rescue a perturbation.
    """
    _,_,a,prev,nxt,obs=get_data()
    c=np.asarray(c,float);p=np.asarray(p,float)
    active=np.any(c>0,axis=0)
    info=dict(resources_supplied=c.shape[1],resources_active=int(active.sum()),
              orphan_resource_indices=json.dumps(np.flatnonzero(~active).tolist()),
              zero_consumption_rows=int((c.sum(1)==0).sum()),failure='',model_converged=False)
    try:
        if not active.any():raise ValueError('No consumed resource remains')
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter('always',RuntimeWarning)
            pred,r,b,used,diag=upstream_rank.refit_predict(c[:,active],p[:,active],prev,nxt,a.inoculum.values)
        info.update(diag);info.update(upstream_rank.evaluate(pred,obs));info['numerical_warning_count']=len(warns)
        if save_path is not None:
            np.savez_compressed(save_path,r=r,b=b,used_b=used,pred=pred,active_resources=np.flatnonzero(active))
    except (ValueError,RuntimeError,FloatingPointError,OverflowError) as exc:
        info['failure']=type(exc).__name__+': '+str(exc)
    info.update(score(info));return info

def geometry(c):
    if not np.any(c):return dict(participation=None,entropy=None,d90=0,d95=0,numerical_rank=0,leading_energy=None,rank_tolerance=None)
    return upstream_rank.geometry(c)

def verify_upstream():
    freeze=json.loads((OUT/'upstream_freeze_manifest.json').read_text())
    assert freeze['verified']
    for f in freeze['files']:assert sha(f['canonical_path'])==f['sha256'],f['relative_path']
    return len(freeze['files'])
