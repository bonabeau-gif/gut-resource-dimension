"""Positive-edge-only logistic latent strengths; no abundance inputs."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import pearsonr,spearmanr

def unpack(theta,n,m,k):
    alpha=theta[:n];beta=theta[n:n+m];offset=n+m
    u=theta[offset:offset+n*k].reshape(n,k);v=theta[offset+n*k:].reshape(m,k)
    return alpha,beta,u,v

def reconstruct(theta,support,k):
    n,m=support.shape;alpha,beta,u,v=unpack(theta,n,m,k)
    return support*expit(alpha[:,None]+beta[None,:]+u@v.T)

def objective(theta,c,support,k,regularization):
    n,m=c.shape;alpha,beta,u,v=unpack(theta,n,m,k)
    fitted=expit(alpha[:,None]+beta[None,:]+u@v.T)
    residual=(fitted-c)*support
    loss=np.sum(residual*residual)/support.sum()+regularization*np.dot(theta,theta)
    g=2*residual*fitted*(1-fitted)/support.sum()
    grad=np.concatenate([g.sum(1),g.sum(0),(g@v).ravel(),(g.T@u).ravel()])+2*regularization*theta
    return float(loss),grad

def fit_support(c,k,seed,regularization=1e-6,epsilon=1e-6,maxiter=5000,maxfun=20000,ftol=1e-12,gtol=1e-8):
    c=np.asarray(c,float);s=c>0;n,m=c.shape
    assert s.any(1).all() and s.any(0).all()
    target=c.copy();target[s]=np.clip(target[s],epsilon,1-epsilon)
    alpha=logit(np.clip(np.sum(c,axis=1)/s.sum(1),epsilon,1-epsilon));beta=np.zeros(m)
    rng=np.random.default_rng(seed)
    theta=np.concatenate([alpha,beta,rng.normal(0,.1,(n,k)).ravel(),rng.normal(0,.1,(m,k)).ravel()])
    result=minimize(objective,theta,args=(target,s,k,regularization),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=maxiter,maxfun=maxfun,ftol=ftol,gtol=gtol,maxls=50))
    fitted=reconstruct(result.x,s,k)
    identity=np.array_equal(fitted>0,s)
    edge_obs=c[s];edge_fit=fitted[s]
    row_obs=c.sum(1);row_fit=fitted.sum(1);col_obs=c.sum(0);col_fit=fitted.sum(0)
    metrics=dict(positive_edge_mse=float(np.mean((edge_obs-edge_fit)**2)),
                 positive_edge_pearson=float(pearsonr(edge_obs,edge_fit).statistic),
                 positive_edge_spearman=float(spearmanr(edge_obs,edge_fit).statistic),
                 row_sum_pearson=float(pearsonr(row_obs,row_fit).statistic),
                 row_sum_relative_l2=float(np.linalg.norm(row_fit-row_obs)/np.linalg.norm(row_obs)),
                 column_sum_pearson=float(pearsonr(col_obs,col_fit).statistic),
                 column_sum_relative_l2=float(np.linalg.norm(col_fit-col_obs)/np.linalg.norm(col_obs)),
                 support_identical=bool(identity),min_positive=float(edge_fit.min()),max_positive=float(edge_fit.max()),
                 optimizer_converged=bool(result.success),optimizer_status=int(result.status),
                 optimizer_message=str(result.message),optimizer_iterations=int(result.nit),optimizer_evaluations=int(result.nfev),
                 penalized_loss=float(result.fun),max_abs_gradient=float(np.max(abs(result.jac))),
                 parameters=len(theta),ordinary_matrix_rank=int(np.linalg.matrix_rank(fitted)))
    if not identity:raise ValueError('Support identity lost numerically')
    return fitted,result.x,metrics
