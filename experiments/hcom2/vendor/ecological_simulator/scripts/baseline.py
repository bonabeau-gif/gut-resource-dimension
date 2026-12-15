from common import *
import numpy as np
import pandas as pd
from model import *

# These variants follow source discrepancies; they are not selected by P3 fit.
PROTOCOLS={
 'paper_equations':dict(biomass_mode='support',objective='abundance',include_dilution=True),
 'paper_biomass_archive_objective':dict(biomass_mode='support',objective='growth',include_dilution=False),
 'archived_code':dict(biomass_mode='weighted',objective='growth',include_dilution=False)}

def inputs():
    c=pd.read_csv(RESULTS/'consumption_63x98.csv',index_col=0)
    p=pd.read_csv(RESULTS/'production_inputs_63x98.csv',index_col=0)
    a=pd.read_csv(RESULTS/'hcom2_abundances_model_ready.csv',index_col=0)
    prev=a[[f'p1_r{r}' for r in range(3)]].values
    nxt=a[[f'p2_r{r}' for r in range(3)]].values
    obs=np.column_stack([np.exp(np.log(a[[f'p{k}_r{r}' for r in range(3)]].values).mean(1)) for k in [1,2,3]])
    return c,p,a,prev,nxt,obs

def main():
    assert json.loads((RESULTS/'input_audit.json').read_text())['clusters']==98
    c,p,a,prev,nxt,obs=inputs();cv=c.values;pv=p.values
    cfg=json.loads((ROOT/'config.json').read_text());rows=[];predictions=[];diag={}
    save_json(RESULTS/'baseline_protocols_prespecified.json',PROTOCOLS)
    for name,options in PROTOCOLS.items():
        print('Baseline',name,flush=True)
        r,b,used_b,tr=fit_resources(cv,pv,prev,nxt,**options)
        # Archive used the normalization entering the final fit (iteration 99).
        bp=used_b if name=='archived_code' else b
        pred,pdiag=predict(cv,pv,r,bp,a.inoculum.values)
        pd.DataFrame(tr).to_csv(RESULTS/(name+'_fit_trace.csv'),index=False)
        pd.DataFrame({'cluster':range(1,99),'resource':r}).to_csv(RESULTS/(name+'_resources.csv'),index=False)
        np.savez(RESULTS/(name+'_state.npz'),r=r,b=b,used_b=used_b,pred=pred)
        diag[name]=dict(fit_final=tr[-1],forward=pdiag)
        gm=growth_metrics(obs,pred)
        for k in range(3):
            row=dict(protocol=name,passage=k+1,**metrics(obs[:,k],pred[:,k]),**gm,nonzero_resources=int((r>0).sum()))
            rows.append(row);print(row,flush=True)
            for i,s in enumerate(c.index):
                observed_reps=a.loc[s,[f'p{k+1}_r{r}' for r in range(3)]].values.astype(float)
                predictions.append(dict(protocol=name,strain=s,passage=k+1,predicted=pred[i,k],observed=obs[i,k],observed_min=min(observed_reps),observed_max=max(observed_reps)))
        null=biomass(cv,r,options['biomass_mode']);null=null/null.sum()
        for k in range(3):rows.append(dict(protocol=name+'_monoculture_null',passage=k+1,**metrics(obs[:,k],null),nonzero_resources=int((r>0).sum())))
    # Deposited parameters are used only to verify prediction code, never refits.
    d=author_data();r=d['Ri_dynamic_obj']['Ri_noMicrocosm_dynamicAll_fit_joint'][0]
    b=d['Ri_dynamic_obj']['B_alone_iter'][98]
    pred,pdiag=predict(cv,pv,r,b,a.inoculum.values)
    for k in range(3):rows.append(dict(protocol='deposited_parameters_diagnostic',passage=k+1,**metrics(obs[:,k],pred[:,k]),nonzero_resources=int((r>0).sum())))
    diag['deposited_parameters_diagnostic']=dict(forward=pdiag)
    pd.DataFrame(rows).to_csv(RESULTS/'baseline_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(RESULTS/'baseline_predictions.csv',index=False)
    save_json(RESULTS/'baseline_diagnostics.json',diag)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
