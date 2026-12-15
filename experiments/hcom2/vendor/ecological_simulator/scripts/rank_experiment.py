from common import *
import time, warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from model import fit_resources, predict, metrics, growth_metrics
from baseline import inputs, PROTOCOLS

def geometry(c):
    s=np.linalg.svd(c,compute_uv=False);e=s*s;q=e/e.sum();nz=q>0
    tol=max(c.shape)*np.finfo(float).eps*s[0]
    return dict(participation=float(1/np.sum(q*q)),entropy=float(np.exp(-np.sum(q[nz]*np.log(q[nz])))),
                d90=int(np.searchsorted(np.cumsum(q),.9)+1),d95=int(np.searchsorted(np.cumsum(q),.95)+1),
                leading_energy=float(q[0]),numerical_rank=int((s>tol).sum()),rank_tolerance=float(tol))

def nmf_fit(c,k,seed,loss='frobenius'):
    with warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter('always',ConvergenceWarning)
        mdl=NMF(n_components=k,init='random',random_state=seed,solver='cd' if loss=='frobenius' else 'mu',
                beta_loss=loss,tol=1e-4,max_iter=5000)
        w=mdl.fit_transform(c);h=mdl.components_;ck=w@h
    return ck,w,h,dict(nmf_error=float(np.linalg.norm(c-ck)),nmf_relative_error=float(np.linalg.norm(c-ck)/np.linalg.norm(c)),
                       nmf_native_loss=float(mdl.reconstruction_err_),nmf_iterations=int(mdl.n_iter_),
                       nmf_converged=not any(issubclass(z.category,ConvergenceWarning) for z in warns),
                       reconstruction_max=float(ck.max()),entries_above_one=int((ck>1).sum()))

def refit_predict(c,p,prev,nxt,inoc):
    r,b,used,tr=fit_resources(c,p,prev.copy(),nxt.copy(),**PROTOCOLS['archived_code'])
    pred,fd=predict(c,p,r,used,inoc.copy())
    fit_change=tr[-1]['biomass_relative_change'];forward_res=max(z['fixed_point_relative_residual'] for z in fd)
    return pred,r,b,used,dict(model_converged=bool(fit_change<1e-7 and forward_res<1e-4),
                              fit_relative_change=fit_change,forward_relative_residual=forward_res,
                              nonzero_resources=int((r>0).sum()),fit_iterations=len(tr))

def baseline_gate():
    m=pd.read_csv(RESULTS/'baseline_metrics.csv');s=m[(m.protocol=='archived_code')&(m.passage==3)].iloc[0]
    cfg=json.loads((ROOT/'config.json').read_text());d=json.loads((RESULTS/'baseline_diagnostics.json').read_text())['archived_code']
    inp=json.loads((RESULTS/'input_audit.json').read_text());original=author_data()['Ri_dynamic_obj']['Ri_noMicrocosm_dynamicAll_fit_joint'][0]
    fitted=np.load(RESULTS/'archived_code_state.npz')['r']
    checks=dict(strains=inp['strains']==63,clusters=inp['clusters']==98,
                pearson_min=s.pearson>=cfg['baseline_min_pearson'],pearson_difference=abs(s.pearson-cfg['baseline_published_pearson'])<=cfg['baseline_pearson_tolerance'],
                rmse=s.log10_rmse<=cfg['baseline_max_log10_rmse'],
                numerical_convergence=d['fit_final']['biomass_relative_change']<1e-7 and max(z['fixed_point_relative_residual'] for z in d['forward'])<1e-4,
                deposited_resource_match=bool(np.allclose(original,fitted,rtol=1e-8,atol=1e-12)))
    checks={k:bool(v) for k,v in checks.items()}
    gate=dict(pass_gate=all(checks.values()),checks=checks,primary_protocol='archived_code',
              source_resolution='BASELINE_PROTOCOL_RESOLUTION.md',numerical_tolerances=dict(fit_relative_change=1e-7,forward_fixed_point_relative_residual=1e-4))
    save_json(RESULTS/'baseline_gate.json',gate)
    if not gate['pass_gate']:raise RuntimeError('A1 failed; rank reduction forbidden')

def evaluate(pred,obs):
    out={}
    for i in range(3):out.update({f'p{i+1}_'+k:v for k,v in metrics(obs[:,i],pred[:,i]).items()})
    out.update(growth_metrics(obs,pred));return out

def select_primary(df):
    return df.loc[df.groupby('k').nmf_error.idxmin()].sort_values('k').copy()

def main(smoke_only=False):
    baseline_gate();c,p,a,prev,nxt,obs=inputs();cfg=json.loads((ROOT/'config.json').read_text())
    if smoke_only:
        cc=c.values[:8,:12];pp=p.values[:8,:12];mask=cc.sum(0)>0;cc=cc[:,mask];pp=pp[:,mask]
        before=prev[:8].copy();before/=before.sum(0);after=nxt[:8].copy();after/=after.sum(0);inoc=a.inoculum.values[:8].copy();inoc/=inoc.sum()
        ck,w,h,nd=nmf_fit(cc,2,0);pred,r,b,used,diagnostic=refit_predict(ck,pp,before,after,inoc)
        assert np.isfinite(pred).all() and (pred>0).all() and np.allclose(pred.sum(0),1)
        save_json(RESULTS/'smoke_test.json',dict(passed=True,shape=list(ck.shape),**nd,**diagnostic));return
    assert json.loads((RESULTS/'smoke_test.json').read_text())['passed']
    cv=c.values;pv=p.values;inoc=a.inoculum.values
    gs=[]
    variants={'original':cv,'binary_support':(cv>0).astype(float),
              'row_l2_normalized':cv/np.linalg.norm(cv,axis=1)[:,None]}
    for name,x in variants.items():gs.append(dict(variant=name,**geometry(x)))
    pd.DataFrame(gs).to_csv(RESULTS/'geometry_metrics.csv',index=False)
    s=np.linalg.svd(cv,compute_uv=False);pd.DataFrame(dict(component=np.arange(1,len(s)+1),singular_value=s,energy=s*s/(s*s).sum(),cumulative_energy=np.cumsum(s*s)/(s*s).sum())).to_csv(RESULTS/'singular_values.csv',index=False)
    out=[];states=RESULTS/'nmf_states';states.mkdir(exist_ok=True)
    for k in cfg['ranks']:
        start=time.time()
        for seed in cfg['nmf_seeds']:
            ck,w,h,nd=nmf_fit(cv,k,seed)
            base=dict(k=k,seed=seed,loss='frobenius',**nd,**geometry(ck))
            try:
                pred,r,b,used,diag=refit_predict(ck,pv,prev,nxt,inoc)
                row=dict(**base,**diag,**evaluate(pred,obs),failure='')
                np.savez_compressed(states/f'k{k:02d}_seed{seed:02d}.npz',w=w,h=h,r=r,b=b,used_b=used,pred=pred)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                row=dict(**base,model_converged=False,failure=str(exc));np.savez_compressed(states/f'k{k:02d}_seed{seed:02d}.npz',w=w,h=h)
            out.append(row)
        pd.DataFrame(out).to_csv(RESULTS/'nmf_replicates.csv',index=False)
        print('Completed k=%d, %.1fs, %d/%d converged'%(k,time.time()-start,sum(q.get('model_converged',False) for q in out if q['k']==k),len(cfg['nmf_seeds'])),flush=True)
    finalize()

def finalize():
    df=pd.read_csv(RESULTS/'nmf_replicates.csv');baseline=pd.read_csv(RESULTS/'baseline_metrics.csv')
    full=baseline[(baseline.protocol=='archived_code')&(baseline.passage==3)].iloc[0]
    null=baseline[(baseline.protocol=='archived_code_monoculture_null')&(baseline.passage==3)].iloc[0]
    denominator=null.log10_rmse-full.log10_rmse
    if denominator<=0:raise RuntimeError('Full model has no improvement over null; G is undefined')
    df['retained_improvement']=(null.log10_rmse-df.p3_log10_rmse)/denominator
    df['pearson_drop']=full.pearson-df.p3_pearson
    df['sufficient_95']=(df.retained_improvement>=.95)&(df.pearson_drop<=.03)&df.model_converged&df.nmf_converged
    df.to_csv(RESULTS/'nmf_replicates.csv',index=False)
    # Only reconstruction error selects seeds. Never use validation metrics here.
    chosen=select_primary(df)
    chosen['fraction_seeds_sufficient_95']=chosen.k.map(df.groupby('k').sufficient_95.mean())
    chosen[['k','seed','nmf_error','nmf_converged']].to_csv(RESULTS/'nmf_selected_seed_by_rank.csv',index=False)
    chosen.to_csv(RESULTS/'rank_k_performance.csv',index=False)
    decisions={}
    for threshold in [.9,.95,.99]:
        ok=(chosen.retained_improvement>=threshold)&(chosen.pearson_drop<=.03)&chosen.model_converged&chosen.nmf_converged
        kstar=int(chosen.loc[ok,'k'].min()) if ok.any() else None
        decisions[str(threshold)]=dict(kstar=kstar,seed_fraction=float(((df[df.k==kstar].retained_improvement>=threshold)&(df[df.k==kstar].pearson_drop<=.03)&df[df.k==kstar].model_converged&df[df.k==kstar].nmf_converged).mean()) if kstar is not None else None)
    save_json(RESULTS/'sufficiency_decision.json',dict(stage='A3_COMPLETE_A4_PENDING',criteria=decisions,full_rmse=float(full.log10_rmse),null_rmse=float(null.log10_rmse),full_pearson=float(full.pearson),
                  caveat='Practical threshold; no hypothesis test. Convergence required in addition to performance.'))
    print(chosen[['k','seed','nmf_relative_error','p3_pearson','p3_log10_rmse','retained_improvement','fraction_seeds_sufficient_95']].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main('--smoke' in sys.argv)
