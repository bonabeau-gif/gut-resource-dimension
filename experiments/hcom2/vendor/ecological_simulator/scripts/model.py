"""Serial dilution equations and explicit paper/archive reproduction variants.

No validation observations enter fit_resources or predict.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.stats import pearsonr, spearmanr

def weighted_abundance(previous, current, f=.9):
    return previous**(1-f) * current**f

def sharing(c, previous, current, f=.9):
    w=weighted_abundance(previous,current,f)
    den=w@c
    if (den<=0).any(): raise ValueError('Unconsumed resource column')
    return c*w[:,None]/den

def biomass(c, r, mode='support'):
    return ((c>0).astype(float) if mode=='support' else c)@r

def production_multiplier(p, current, b):
    if (b<=0).any(): raise ValueError('Nonpositive monoculture biomass')
    return 1+(current/b)@p

def fit_resources(c,p,previous,current,f=.9,dilution=15000,iterations=100,
                  biomass_mode='support',objective='abundance',include_dilution=True):
    """Paper: 100 alternating NNLS/biomass steps starting with B=1/n.

    Archived objective divides Eq3a by geometric mean abundance and omits
    dilution in fitting; the paper does not state that residual weighting.
    """
    b=np.full(c.shape[0],1/c.shape[0]);trace=[];old_r=None
    bases=[];targets=[]
    for k in range(previous.shape[1]):
        prev=previous[:,k];nxt=current[:,k]
        w=weighted_abundance(prev,nxt,f)
        a=sharing(c,prev,nxt,f)
        target=nxt-prev/dilution if include_dilution else nxt.copy()
        if objective=='growth':
            a=a/w[:,None];target=target/w
        keep=~((prev==1e-8)&(nxt==1e-8)) if objective=='growth' else np.ones(len(prev),bool)
        bases.append((a,keep));targets.append(target[keep])
    target=np.concatenate(targets)
    for it in range(iterations):
        blocks=[]
        for k,(a,keep) in enumerate(bases):
            blocks.append((a*production_multiplier(p,current[:,k],b))[keep])
        design=np.vstack(blocks)
        r,residual=nnls(design,target,maxiter=10000)
        bnext=biomass(c,r,biomass_mode)
        if not np.isfinite(bnext).all() or (bnext<=0).any():
            raise ValueError('Invalid fitted monoculture biomass')
        trace.append(dict(iteration=it+1,nnls_residual=float(residual),
                          biomass_relative_change=float(np.max(abs(bnext-b)/b)),
                          resource_relative_change=float(np.linalg.norm(r-old_r)/max(np.linalg.norm(r),1e-300)) if old_r is not None else None,
                          nonzero_resources=int((r>0).sum())))
        used_b=b.copy();b=bnext;old_r=r.copy()
    return r,b,used_b,trace

def forward_step(c,p,r,b,previous,f=.9,dilution=15000,iterations=100):
    current=previous.copy();steps=[]
    for it in range(iterations):
        new=previous/dilution + sharing(c,previous,current,f)@(r*production_multiplier(p,current,b))
        if not np.isfinite(new).all() or (new<=0).any():raise ValueError('Invalid forward iterate')
        steps.append(float(np.max(abs(new-current)/np.maximum(current,1e-300))))
        current=new
    residual=float(np.max(abs(previous/dilution+sharing(c,previous,current,f)@(r*production_multiplier(p,current,b))-current)/np.maximum(current,1e-300)))
    return current/current.sum(),dict(last_relative_change=steps[-1],fixed_point_relative_residual=residual,unnormalized_biomass=float(current.sum()))

def predict(c,p,r,b,inoculum,f=.9,dilution=15000,iterations=100,passages=3,floor=1e-8):
    prev=inoculum.copy();out=[];diagnostics=[]
    for passage in range(1,passages+1):
        if passage>1:prev=np.maximum(prev,floor);prev=prev/prev.sum()
        pred,diag=forward_step(c,p,r,b,prev,f,dilution,iterations)
        out.append(pred);diagnostics.append(dict(passage=passage,**diag));prev=pred
    return np.column_stack(out),diagnostics

def metrics(observed,predicted,floor=1e-8):
    x=np.log10(np.maximum(observed,floor));y=np.log10(np.maximum(predicted,floor))
    return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
                log10_rmse=float(np.sqrt(np.mean((x-y)**2))))

def growth_metrics(observed,predicted,floor=1e-8):
    x=np.log10(np.maximum(observed[:,2],floor)/np.maximum(observed[:,1],floor))
    y=np.log10(np.maximum(predicted[:,2],floor)/np.maximum(predicted[:,1],floor))
    return dict(growth_pearson=float(pearsonr(x,y).statistic),growth_spearman=float(spearmanr(x,y).statistic),
                growth_log10_rmse=float(np.sqrt(np.mean((x-y)**2))))
