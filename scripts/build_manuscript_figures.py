#!/usr/bin/env python3
"""Recreate main scientific plots using the result tables packaged with this study.

No simulation is triggered by this command. The plotting inputs are checked numerical
records produced by the experiment runners, and outputs are written under figures/.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'/'main';OUT.mkdir(parents=True,exist_ok=True)
REF=ROOT/'expected'
H=ROOT/'experiments'/'hcom2'/'frozen'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})

def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


def fig2():
    a=pd.read_csv(REF/'hcom2_nmf_selected_initial.csv')[['k','retained_improvement']]
    b=pd.read_csv(REF/'hcom2_nmf_selected_highrank.csv')[['k','retained_improvement']]
    ordinary=pd.concat([a,b]).drop_duplicates('k',keep='last').sort_values('k')
    fixed=pd.read_csv(REF/'hcom2_support_selected_full.csv').sort_values('k')
    fig,ax=plt.subplots(figsize=(8.1,4.5))
    ax.plot(ordinary.k,ordinary.retained_improvement,'o-',ms=4,lw=1.4,label='Ordinary NMF')
    ax.plot(fixed.k,fixed.retained_improvement,'s-',ms=4,lw=1.4,label='Fixed support, latent strengths')
    ax.axhline(1,color='0.3',ls='--',lw=1,label='Full model (G = 1)')
    ax.axhline(.95,color='0.5',ls=':',lw=1.4,label='Retained-improvement threshold')
    for x in (6,52):
        ax.axvline(x,color='0.65',ls=':',lw=1)
    ax.annotate('k = 6',(6,1.06),xytext=(3,1.10),fontsize=8)
    ax.annotate('k = 52',(52,1.05),xytext=(45,1.10),fontsize=8)
    ax.set(xlabel='Compression rank / latent-strength dimension',ylabel='Passage-three retained improvement, G',xlim=(-1,62),ylim=(-.25,1.17))
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,'figure2_retained_improvement')


def fig3():
    d=pd.read_csv(H/'generalization'/'table2b_headline_deletion_p3.csv')
    d=d[(d.label_family=='deletion')&(d.endpoint=='p3_log10_rmse')]
    d=d[d.label_budget==0.2]
    protocols=['entry_blocked','strain_blocked','resource_blocked']
    models=['ridge','random_forest','latent_factor']
    fig,ax=plt.subplots(figsize=(8,4.3))
    barw=.25
    for j,model in enumerate(models):
        values=[]; errors=[]
        for protocol in protocols:
            s=d[(d.model==model)&(d.protocol==protocol)]
            values.append(float(s.precision_top5pct.mean()) if len(s) else np.nan)
            errors.append(float(s.precision_top5pct_sd.mean()) if len(s) else np.nan)
        ax.bar(np.arange(3)+(j-1)*barw, values,barw,label=model.replace('_',' '))
        ax.errorbar(np.arange(3)+(j-1)*barw,values,yerr=errors,fmt='none',ecolor='0.3',capsize=2,lw=.7)
    ax.axhline(.049,ls=':',color='0.4',lw=1,label='Prevalence')
    ax.set_xticks(range(3),['Held-out entries','Held-out strains','Held-out resources'])
    ax.set(ylabel='Precision among top-ranked 5% of links',ylim=(0,.42))
    ax.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,'figure3_link_leverage_prediction')


def fig4():
    d=pd.read_csv(H/'generalization'/'table3_ecological_consequences.csv')
    settings=d.setting.drop_duplicates().tolist()
    fig,axs=plt.subplots(1,len(settings),figsize=(10,4),sharey=True)
    axs=np.atleast_1d(axs)
    colors={'DEPLOYABLE SUPPORT-ONLY':'#366ab4','DEPLOYABLE LEVERAGE-AWARE':'#e08d22',
      'MATCHED PERMUTED CONTROL':'#4c9f6c','RETROSPECTIVE OUTCOME-INFORMED UPPER BOUND':'#7a549a'}
    for ax,setting in zip(axs,settings):
        sub=d[d.setting==setting]
        ax.axhline(.95,color='0.5',ls='--',lw=1)
        for _,z in sub.iterrows():
            ax.scatter(z.errs_mean,z.G_mean,color=colors.get(z.information_label,'0.4'),s=30)
            ax.errorbar(z.errs_mean,z.G_mean,yerr=z.G_sd,fmt='none',ecolor='0.7',lw=.7)
        ax.set(xlabel='Support errors (known-support or hidden-link setting)')
    axs[0].set_ylabel('Retained improvement, G')
    save(fig,'figure4_ecology_vs_support_errors')


def fig5():
    d=pd.read_csv(REF/'ho_support_controls.csv')
    fig,ax=plt.subplots(figsize=(8.5,4.3));bars=ax.bar(range(len(d)),d.primary_error)
    for bar,label in zip(bars,d.support_model):
        if 'Degree-preserving' in label:bar.set_hatch('//')
    ax.set_xticks(range(len(d)),d.support_model,rotation=27,ha='right')
    ax.set_ylabel('Mixed-community prediction error (lower is better)')
    save(fig,'figure5_independent_support')


def fig6():
    d=pd.read_csv(REF/'cohort_benchmark.csv');x=np.arange(len(d));width=.27
    fig,ax=plt.subplots(figsize=(9,4.5))
    for offset,mean,sd,label in [(-1,'rrr_mean','rrr_sd','RRR'),(0,'pcr_mean','pcr_sd','PCR'),(1,'ridge_mean','ridge_sd','Ridge')]:
        ax.bar(x+width*offset,d[mean],width,yerr=d[sd],label=label,capsize=2)
    ax.axhline(0,color='0.3',lw=.8)
    ax.set_xticks(x,d.cohort,rotation=35,ha='right');ax.set_ylabel('Held-out multivariate R²')
    ax.legend(frameon=False)
    save(fig,'figure6_cohort_predictive_rank')


def fig7():
    d=pd.read_csv(REF/'rank_thresholds.csv');fig,ax=plt.subplots(figsize=(8,4.4))
    ax.plot(d.n,100*d.per_direction_share,'o',ms=6)
    for _,z in d.iterrows():
        ax.annotate(str(int(z.n)),(z.n,100*z.per_direction_share),xytext=(3,4),textcoords='offset points',fontsize=7)
    ax.set(xlabel='Rank-selection training sample size',ylabel='Signal share needed per direction (%)')
    save(fig,'figure7_sample_size_rank')


def main():
    for f in (fig2,fig3,fig4,fig5,fig6,fig7):
        f()
    print('Built figures 2–7 in',OUT)

if __name__=='__main__':main()
