"""Matrix GARCH(1,1), diagonal BEKK coefficients, Gaussian QMLE. Adapted from the replication code of Yu et. al. (2025)
"""
from __future__ import annotations

import logging
import warnings
from copy import copy

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from ..data import prepare_data_many
from ..random_streams import gaussian_rng

logger = logging.getLogger(__name__)

@njit(cache=True)
def _ll_grad_natural(x, A0, a1, a2, B0, b1, b2, w, alpha, beta):
    """Mean half Gaussian negative log likelihood and exact forward score.

    Parameter layout: (w,alpha,beta,A0 lower free,A1diag,A2diag,
    B0 lower free,B1diag,B2diag). All likelihood operations use m/n blocks,
    never the (m*n)x(m*n) covariance matrix.
    """
    tlen, m, n = x.shape
    ma = m * (m + 1) // 2 - 1
    nb = n * (n + 1) // 2 - 1
    na = ma + 2 * m
    nc = nb + 2 * n
    p = 3 + na + nc
    g = np.zeros(p)
    dR = np.zeros((na, m, m))
    dC = np.zeros((nc, n, n))
    row_prev = x[0] @ x[0].T
    col_prev = x[0].T @ x[0]
    y_prev = np.sum(x[0] * x[0])
    dy_prev = np.zeros(3)
    total = 0.0
    constA = A0 @ A0.T
    constB = B0 @ B0.T

    for t in range(1, tlen):
        zprev = x[t-1]
        gramR = zprev @ zprev.T
        gramC = zprev.T @ zprev
        row = np.empty((m, m))
        col = np.empty((n, n))
        for i in range(m):
            for j in range(m):
                row[i,j] = constA[i,j] + a1[i]*a1[j]*gramR[i,j] + a2[i]*a2[j]*row_prev[i,j]
        for i in range(n):
            for j in range(n):
                col[i,j] = constB[i,j] + b1[i]*b1[j]*gramC[i,j] + b2[i]*b2[j]*col_prev[i,j]
        y = w + alpha*np.sum(zprev*zprev) + beta*y_prev
        dy = np.empty(3)
        dy[0] = 1.0 + beta*dy_prev[0]
        dy[1] = np.sum(zprev*zprev) + beta*dy_prev[1]
        dy[2] = y_prev + beta*dy_prev[2]

        signR, lR = np.linalg.slogdet(row)
        signC, lC = np.linalg.slogdet(col)
        if signR <= 0 or signC <= 0 or not np.isfinite(y) or y <= 0:
            return 1e100, g
        IR = np.linalg.inv(row)
        IC = np.linalg.inv(col)
        cur = x[t]
        H = cur @ IC @ cur.T
        K = cur.T @ IR @ cur
        q = np.sum(IR * H.T)
        trR = np.trace(row)
        trC = np.trace(col)
        mn = m*n
        sq = trR*trC*q / y
        lt = 0.5*(mn*np.log(y) + n*lR - mn*np.log(trR) +
                  m*lC - mn*np.log(trC) + sq)
        if not np.isfinite(lt):
            return 1e100, g
        total += lt

        # Matrix derivatives of l_t. Symmetric matrices mean trace(G dS) is a sum.
        GH = IR @ H @ IR
        GK = IC @ K @ IC
        GR = np.empty((m,m))
        GC = np.empty((n,n))
        for i in range(m):
            for j in range(m):
                ident = 1.0 if i == j else 0.0
                GR[i,j] = 0.5*(n*IR[i,j] - mn/trR*ident +
                    trC/y*(q*ident - trR*GH[i,j]))
        for i in range(n):
            for j in range(n):
                ident = 1.0 if i == j else 0.0
                GC[i,j] = 0.5*(m*IC[i,j] - mn/trC*ident +
                    trR/y*(q*ident - trC*GK[i,j]))
        dldy = 0.5*(mn/y - sq/y)
        for k in range(3):
            g[k] += dldy*dy[k]

        kr = 0
        # R free Cholesky elements, ordered lower-column-major to mirror R.
        for c in range(m):
            for r in range(c,m):
                if c == 0 and r == 0:
                    continue
                accum = 0.0
                for i in range(m):
                    for j in range(m):
                        d = a2[i]*a2[j]*dR[kr,i,j]
                        if i == r:
                            d += A0[j,c]
                        if j == r:
                            d += A0[i,c]
                        dR[kr,i,j] = d
                        accum += GR[i,j]*d
                g[3+kr] += accum
                kr += 1
        for h in range(m):
            k = ma+h
            accum = 0.0
            for i in range(m):
                for j in range(m):
                    d = a2[i]*a2[j]*dR[k,i,j]
                    if i == h:
                        d += a1[j]*gramR[i,j]
                    if j == h:
                        d += a1[i]*gramR[i,j]
                    dR[k,i,j] = d
                    accum += GR[i,j]*d
            g[3+k] += accum
        for h in range(m):
            k = ma+m+h
            accum = 0.0
            for i in range(m):
                for j in range(m):
                    d = a2[i]*a2[j]*dR[k,i,j]
                    if i == h:
                        d += a2[j]*row_prev[i,j]
                    if j == h:
                        d += a2[i]*row_prev[i,j]
                    dR[k,i,j] = d
                    accum += GR[i,j]*d
            g[3+k] += accum

        kc = 0
        for c in range(n):
            for r in range(c,n):
                if c == 0 and r == 0:
                    continue
                accum = 0.0
                for i in range(n):
                    for j in range(n):
                        d = b2[i]*b2[j]*dC[kc,i,j]
                        if i == r:
                            d += B0[j,c]
                        if j == r:
                            d += B0[i,c]
                        dC[kc,i,j] = d
                        accum += GC[i,j]*d
                g[3+na+kc] += accum
                kc += 1
        for h in range(n):
            k = nb+h
            accum = 0.0
            for i in range(n):
                for j in range(n):
                    d = b2[i]*b2[j]*dC[k,i,j]
                    if i == h:
                        d += b1[j]*gramC[i,j]
                    if j == h:
                        d += b1[i]*gramC[i,j]
                    dC[k,i,j] = d
                    accum += GC[i,j]*d
            g[3+na+k] += accum
        for h in range(n):
            k = nb+n+h
            accum = 0.0
            for i in range(n):
                for j in range(n):
                    d = b2[i]*b2[j]*dC[k,i,j]
                    if i == h:
                        d += b2[j]*col_prev[i,j]
                    if j == h:
                        d += b2[i]*col_prev[i,j]
                    dC[k,i,j] = d
                    accum += GC[i,j]*d
            g[3+na+k] += accum
        row_prev = row
        col_prev = col
        y_prev = y
        dy_prev = dy
    return total / (tlen-1), g / (tlen-1)


def _lower_free_indices(size):
    return [(i,j) for j in range(size) for i in range(j,size) if (i,j)!=(0,0)]


def _parameters(q, m, n):
    """Map unconstrained-ish optimization coordinates to stable natural params.

    alpha+beta<.995 and every (A1_ii,A2_ii) and (B1_ii,B2_ii)
    has squared Euclidean norm < .995**2, sufficient for diagonal
    BEKK stationarity constraints in Assumption 3.3(i) of Yu et. al. (2025).
    """
    lim = 0.995
    w = np.exp(q[0])
    logits = np.r_[q[1:3],0.0]
    p = np.exp(logits - np.max(logits))
    p /= p.sum()
    alpha, beta = lim*p[0],lim*p[1]
    idx = 3
    A0 = np.zeros((m,m))
    A0[0,0] = 1.0
    for r,c in _lower_free_indices(m):
        A0[r,c] = np.exp(q[idx]) if r == c else q[idx]
        idx += 1
    a1 = lim*np.tanh(q[idx:idx+m]); idx += m
    a2 = np.sqrt(lim**2-a1**2)*np.tanh(q[idx:idx+m]); idx += m
    B0 = np.zeros((n,n))
    B0[0,0] = 1.0
    for r,c in _lower_free_indices(n):
        B0[r,c] = np.exp(q[idx]) if r == c else q[idx]
        idx += 1
    b1 = lim*np.tanh(q[idx:idx+n]); idx += n
    b2 = np.sqrt(lim**2-b1**2)*np.tanh(q[idx:idx+n]); idx += n
    return w,alpha,beta,A0,a1,a2,B0,b1,b2


def _natural_gradient_to_q(q, grad, m, n, params):
    w, alpha,beta,A0,a1,a2,B0,b1,b2 = params
    lim = .995
    out = np.empty_like(q)
    out[0] = grad[0]*w
    out[1] = grad[1]*alpha*(1-alpha/lim) - grad[2]*alpha*beta/lim
    out[2] = grad[2]*beta*(1-beta/lim) - grad[1]*alpha*beta/lim
    idx=3
    for r,c in _lower_free_indices(m):
        out[idx] = grad[idx] * (A0[r,c] if r == c else 1.0)
        idx+=1
    d1 = lim*(1-np.tanh(q[idx:idx+m])**2)
    a2q=q[idx+m:idx+2*m]
    dr2dr1 = -a1/np.sqrt(lim**2-a1**2)*np.tanh(a2q)
    out[idx:idx+m] = (grad[idx:idx+m]+grad[idx+m:idx+2*m]*dr2dr1)*d1
    out[idx+m:idx+2*m] = (grad[idx+m:idx+2*m]*np.sqrt(lim**2-a1**2)*
                            (1-np.tanh(a2q)**2))
    idx+=2*m
    for r,c in _lower_free_indices(n):
        out[idx] = grad[idx] * (B0[r,c] if r == c else 1.0)
        idx+=1
    d1 = lim*(1-np.tanh(q[idx:idx+n])**2)
    b2q=q[idx+n:idx+2*n]
    dr2dr1 = -b1/np.sqrt(lim**2-b1**2)*np.tanh(b2q)
    out[idx:idx+n] = (grad[idx:idx+n]+grad[idx+n:idx+2*n]*dr2dr1)*d1
    out[idx+n:idx+2*n] = (grad[idx+n:idx+2*n]*np.sqrt(lim**2-b1**2)*
                            (1-np.tanh(b2q)**2))
    return out


def _starting_q(x):
    T,m,n=x.shape
    ave = np.mean(np.sum(x*x,axis=(1,2)))
    w = max(.12*ave,1e-8)
    al,be=.10,.78
    lim=.995
    q=[np.log(w),np.log(al/(lim-al-be)),np.log(be/(lim-al-be))]
    # Preliminary scatter matrices; A0[0,0] and B0[0,0] fixed at 1.
    mats=[np.mean(x @ np.transpose(x,(0,2,1)),axis=0),
          np.mean(np.transpose(x,(0,2,1)) @ x,axis=0)]
    for j,(s,k) in enumerate(zip(mats,(m,n))):
        chol=np.linalg.cholesky(s + (max(np.trace(s)/k,1e-6)*.03)*np.eye(k))
        chol /= chol[0,0]
        for r,c in _lower_free_indices(k):
            q.append(np.log(chol[r,c]) if r==c else chol[r,c])
        v1=np.repeat(.12,k)
        v2=np.repeat(.75,k)
        q.extend(np.arctanh(v1/lim))
        q.extend(np.arctanh(v2/np.sqrt(lim**2-v1**2)))
    return np.asarray(q,dtype=float)


def _forward(x, params):
    w,alpha,beta,A0,a1,a2,B0,b1,b2=params
    T,m,n=x.shape
    S1=np.full((T,m,m),np.nan)
    S2=np.full((T,n,n),np.nan)
    U=np.full_like(S1,np.nan)
    V=np.full_like(S2,np.nan)
    y=np.full(T,np.nan)
    Z=np.full_like(x,np.nan)
    # Following the R likelihood: matrix t=0 only seeds recurrence.
    S1[0] = x[0] @ x[0].T
    S2[0] = x[0].T @ x[0]
    y[0] = np.sum(x[0]**2)
    CA=A0@A0.T; CB=B0@B0.T
    for t in range(1,T):
        S1[t] = CA + np.outer(a1,a1)*(x[t-1]@x[t-1].T) + np.outer(a2,a2)*S1[t-1]
        S2[t] = CB + np.outer(b1,b1)*(x[t-1].T@x[t-1]) + np.outer(b2,b2)*S2[t-1]
        y[t] = w+alpha*np.sum(x[t-1]**2)+beta*y[t-1]
        U[t] = y[t]*S1[t]/np.trace(S1[t])
        V[t] = S2[t]/np.trace(S2[t])
        # U^{-1/2} X V^{-1/2}: use symmetric inverse roots, not just
        # triangular Cholesky whiteners (latter also whiten but rotate Z).
        eigR, vecR=np.linalg.eigh(U[t]); eigC,vecC=np.linalg.eigh(V[t])
        invR=(vecR*(1/np.sqrt(eigR)))@vecR.T
        invC=(vecC*(1/np.sqrt(eigC)))@vecC.T
        Z[t]=invR@x[t]@invC
    return S1,S2,y,U,V,Z


def _correlation(cov):
    d=np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1))
    result=cov/d[..., :,None]/d[...,None,:]
    # Numerical clamping only, not data adjustment.
    return np.clip(result,-1,1)


class MatrixGARCH:
    """Estimate an m x n matrix-GARCH(1,1) with n input DataFrames.

    Parameters
    ----------
    maxiter : int
        Maximum iterations per starting point.
    n_starts : int
        Multistart random initial parameter perturbations, 1 means deterministic.
    demean : bool
        Subtract each location/variable series sample mean.
    rescale : bool
        Apply a common RMS scale before estimation; results (covariances,
        total variance and residuals) are mapped back to original units.
        Coefficient matrices and w are in the scaled estimation units.
    """
    def __init__(self, maxiter=1000, n_starts=1, demean=True, rescale=True,
                 random_state=123, verbose=False):
        self.maxiter=maxiter
        self.n_starts=n_starts
        self.demean=demean
        self.rescale=rescale
        self.random_state=random_state
        self.verbose=verbose

    def fit(self, *variables: pd.DataFrame,
            variable_names=None, align='strict',
            missing='raise', transform='none'):
        x,ix,loc=prepare_data_many(*variables, align=align,
                                  missing=missing,transform=transform)
        T,m,n=x.shape
        if variable_names is None:
            variable_names=tuple(f'Variable {j+1}' for j in range(n))
        if len(variable_names)!=n or len(set(variable_names))!=n:
            raise ValueError('variable_names must contain one unique name per DataFrame')
        self.time_index_=pd.Index(ix)
        self.location_names_=list(loc)
        self.variable_names_=list(variable_names)
        self.mean_=x.mean(axis=0) if self.demean else np.zeros((m,n))
        centered=x-self.mean_
        self.scale_=float(np.sqrt(np.mean(centered**2))) if self.rescale else 1.
        if self.scale_<=0 or not np.isfinite(self.scale_):
            raise ValueError('Cannot fit a constant-valued dataset')
        # Keep each date's matrix contiguous for Numba's matrix products.
        x = np.divide(centered, self.scale_, order='C')
        self.x_=x
        self.x_original_=centered
        start=_starting_q(x)
        rng=np.random.default_rng(self.random_state)
        bounds=[(-20,20),(-12,12),(-12,12)]
        for r,c in _lower_free_indices(m):
            bounds.append((-5,5) if r==c else (-12,12))
        bounds += [(-5,5)]*(2*m)
        for r,c in _lower_free_indices(n):
            bounds.append((-5,5) if r==c else (-12,12))
        bounds += [(-5,5)]*(2*n)
        # On bad starts return a differentiable-ish large penalty; actual fit
        # success also requires finite filtered matrices, checked afterwards.
        def fun(q):
            params=_parameters(q,m,n)
            ll,gg=_ll_grad_natural(x,params[3],params[4],params[5],
                                     params[6],params[7],params[8],
                                     params[0],params[1],params[2])
            if not np.isfinite(ll) or ll>1e70:
                return 1e70,np.zeros_like(q)
            return ll,_natural_gradient_to_q(q,gg,m,n,params)
        best=None
        self.start_results_=[]
        for k in range(self.n_starts):
            logger.debug("Fitting matrix GARCH, optimizer start %d/%d", k + 1, self.n_starts)
            q=start.copy() if k==0 else np.clip(start+rng.normal(0,.20,len(start)),
                                               [a for a,b in bounds],[b for a,b in bounds])
            iteration = 0

            def log_iteration(intermediate_result):
                nonlocal iteration
                iteration += 1
                mean_nll = float(intermediate_result.fun)
                logger.debug(
                    "Matrix GARCH start %d/%d, iteration %d: mean NLL=%.10g, log likelihood=%.10g",
                    k + 1, self.n_starts, iteration, mean_nll, -mean_nll * (T - 1),
                )

            callback = log_iteration if logger.isEnabledFor(logging.DEBUG) else None
            opt=minimize(fun,q,method='L-BFGS-B',jac=True,bounds=bounds,callback=callback,
                         options={'maxiter':self.maxiter,'ftol':1e-5,
                                  'gtol':2e-5,'maxls':35})
            logger.debug(
                "Matrix GARCH start %d/%d finished: iterations=%d, mean NLL=%.10g, success=%s, message=%s",
                k + 1, self.n_starts, opt.nit, opt.fun, opt.success, opt.message,
            )
            self.start_results_.append(opt)
            if self.verbose:
                print(f'Start {k+1}/{self.n_starts}: objective={opt.fun:.6f}; '
                      f'success={opt.success}; message={opt.message}')
            if np.isfinite(opt.fun) and (best is None or opt.fun<best.fun):
                best=opt
        if best is None:
            raise RuntimeError('All QMLE optimization attempts failed')
        self.optimization_=best
        self.converged_=bool(best.success)
        if not best.success:
            warnings.warn('Optimizer did not satisfy convergence criteria: '+str(best.message),
                          RuntimeWarning,stacklevel=2)
        self.loglikelihood_=-float(best.fun)*(T-1)
        self.mean_nll_=float(best.fun)
        self.params_=_parameters(best.x,m,n)
        w,a,b,A0,A1,A2,B0,B1,B2=self.params_
        self.coefficients_={'w':w,'alpha':a,'beta':b,'A0':A0,
                            'A1':np.diag(A1),'A2':np.diag(A2),
                            'B0':B0,'B1':np.diag(B1),'B2':np.diag(B2)}
        S1,S2,y,U,V,Z=_forward(x,self.params_)
        self.S1_=S1
        self.S2_=S2
        self.trace_=pd.Series(y*self.scale_**2,index=self.time_index_,name='trace')
        self.row_covariances_=U*self.scale_**2
        self.column_covariances_=y[:,None,None]*V*self.scale_**2
        # V is normalized to trace one; y*V is the actual column covariance.
        self.V_normalized_=V
        # Marginal variance of series (i, j) is U[i, i] * V[j, j].
        # The recursion initializer at t=0 has no fitted conditional variance.
        self.conditional_variances_=(
            np.diagonal(self.row_covariances_,axis1=1,axis2=2)[:,:,None]
            * np.diagonal(V,axis1=1,axis2=2)[:,None,:]
        )
        self.conditional_variances_[0]=np.nan
        self.conditional_volatilities_=np.sqrt(self.conditional_variances_)
        self.marginal_standardized_residuals_=(
            self.x_original_/self.conditional_volatilities_
        )
        self.row_correlations_=_correlation(self.row_covariances_)
        self.column_correlations_=_correlation(self.column_covariances_)
        self.standardized_residuals_=Z
        self.residual_energy_=pd.Series(np.nansum(Z**2,axis=(1,2)),
                                         index=self.time_index_,name='residual_energy')
        self.residual_energy_.iloc[0]=np.nan
        return self

    def parameter_summary(self):
        c=self.coefficients_
        rows=[('w',c['w']),('alpha',c['alpha']),('beta',c['beta'])]
        for k in ('A0','A1','A2','B0','B1','B2'):
            a=c[k]
            if k.endswith('0'):
                entries=[(i,j) for j in range(len(a)) for i in range(j,len(a))]
            else:
                entries=[(i,i) for i in range(len(a))]
            for i,j in entries:
                rows.append((f'{k}[{i+1},{j+1}]',a[i,j]))
        return pd.DataFrame(rows,columns=['parameter','estimate']).set_index('parameter')

    def correlation_at(self, date=-1):
        """Return (locations x locations, variables x variables) DataFrames."""
        t=self._date_position(date)
        return (pd.DataFrame(self.row_correlations_[t],index=self.location_names_,
                             columns=self.location_names_),
                pd.DataFrame(self.column_correlations_[t],index=self.variable_names_,
                             columns=self.variable_names_))

    def _date_position(self,date):
        if isinstance(date,(int,np.integer)):
            return int(date)
        idx=self.time_index_.get_loc(date)
        if not isinstance(idx,(int,np.integer)):
            raise ValueError('date must identify one observation')
        return int(idx)

    def covariance_at(self,date=-1):
        """The (mn)x(mn) conditional covariance, with R/Fortran vector order:
        [loc1-var1, ..., locm-var1, loc1-var2, ..., locm-var2].
        """
        t=self._date_position(date)
        return np.kron(self.V_normalized_[t],self.row_covariances_[t])

    def correlation_series(self, dimension='row', first=None, second=None):
        if dimension=='row':
            names=self.location_names_
            array=self.row_correlations_
        elif dimension=='column':
            names=self.variable_names_
            array=self.column_correlations_
        else:
            raise ValueError('dimension must be row or column')
        if first is None or second is None:
            raise ValueError('Both first and second names must be specified')
        i=names.index(first);j=names.index(second)
        return pd.Series(array[:,i,j],index=self.time_index_,
                         name=f'{first} vs {second}')

    def diagnostics(self,lags=10):
        """Ljung-Box tests on standardized residual energy and each entry.

        THESE ARE DESCRIPTIVE tests, NOT the paper's parameter-corrected
        portmanteau Q_T(L) statistic (which needs the sandwich correction).
        """
        from statsmodels.stats.diagnostic import acorr_ljungbox
        z=self.standardized_residuals_[1:]
        lag=min(int(lags),len(z)//4)
        if lag<1: raise ValueError('lags must be at least 1')
        energy=(z*z).sum(axis=(1,2))-z.shape[1]*z.shape[2]
        out=[]
        for label,series in [('Residual energy',energy)]+[
            (f'Z[{r+1},{c+1}]',z[:,r,c])
            for r in range(z.shape[1]) for c in range(z.shape[2])]:
            lb=acorr_ljungbox(series,lags=[lag],return_df=True).iloc[0]
            out.append({'series':label,'lag':lag,'LB_stat':lb['lb_stat'],
                        'p_value':lb['lb_pvalue']})
        return pd.DataFrame(out).set_index('series')

    def forecast_one_step(self):
        """One-step-ahead conditional covariance/correlation after last date."""
        w,a,b,A0,A1,A2,B0,B1,B2=self.params_
        X=self.x_[-1]
        Sr=A0@A0.T+np.outer(A1,A1)*(X@X.T)+np.outer(A2,A2)*self.S1_[-1]
        Sc=B0@B0.T+np.outer(B1,B1)*(X.T@X)+np.outer(B2,B2)*self.S2_[-1]
        y=w+a*np.sum(X*X)+b*self.trace_.iloc[-1]/self.scale_**2
        U=y*Sr/np.trace(Sr)*self.scale_**2
        V=Sc/np.trace(Sc)
        return {'row_covariance':pd.DataFrame(U,index=self.location_names_,
                            columns=self.location_names_),
                'column_covariance':pd.DataFrame(y*V*self.scale_**2,
                            index=self.variable_names_,columns=self.variable_names_),
                'row_correlation':pd.DataFrame(_correlation(U),
                            index=self.location_names_,columns=self.location_names_),
                'column_correlation':pd.DataFrame(_correlation(V),
                            index=self.variable_names_,columns=self.variable_names_),
                'vector_covariance':np.kron(V,U),'total_variance':y*self.scale_**2}


def simulate_matrix_innovations(model, horizon, n_simulations, random_state):
    """Return draws [simulation, horizon, city, variable] in input units.

    Draws include the Matrix-GARCH fitted mean and undo its common RMS scale;
    any input differencing/log transform is reversed during reconstruction.
    """
    if hasattr(model, "simulate"):
        paths = model.simulate(horizon, n_simulations, random_state)
        if not np.isfinite(paths).all():
            raise ValueError("Nonfinite simulated GARCH paths")
        return paths
    rng = gaussian_rng(random_state)
    w, alpha, beta, a0, a1, a2, b0, b1, b2 = model.params_
    x = np.broadcast_to(model.x_[-1], (n_simulations,) + model.x_[-1].shape).copy()
    sr = np.broadcast_to(model.S1_[-1], (n_simulations,) + model.S1_[-1].shape).copy()
    sc = np.broadcast_to(model.S2_[-1], (n_simulations,) + model.S2_[-1].shape).copy()
    energy = np.full(n_simulations, model.trace_.iloc[-1] / model.scale_**2)
    paths = np.empty((n_simulations, horizon) + x.shape[1:])
    for step in range(horizon):
        xt = x.swapaxes(-1, -2)
        sr = a0 @ a0.T + np.outer(a1, a1) * (x @ xt) + np.outer(a2, a2) * sr
        sc = b0 @ b0.T + np.outer(b1, b1) * (xt @ x) + np.outer(b2, b2) * sc
        energy = w + alpha * np.sum(x*x, axis=(1, 2)) + beta * energy
        u = energy[:, None, None] * sr / np.trace(sr, axis1=1, axis2=2)[:, None, None]
        v = sc / np.trace(sc, axis1=1, axis2=2)[:, None, None]
        z = rng.standard_normal(x.shape)
        x = np.linalg.cholesky(u) @ z @ np.linalg.cholesky(v).swapaxes(-1, -2)
        paths[:, step] = x * model.scale_ + model.mean_
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite simulated Matrix-GARCH paths")
    return paths


def fit(frames, variables, options):
    return MatrixGARCH(**options).fit(*frames, variable_names=variables, align="strict")


def terminal(fitted):
    model = copy(fitted)
    keys = ("mean_", "scale_", "params_", "location_names_", "variable_names_")
    model.__dict__ = {key: getattr(fitted, key) for key in keys}
    for key in ("x_", "S1_", "S2_", "trace_", "time_index_"):
        setattr(model, key, getattr(fitted, key)[-1:].copy())
    return model


def advance(model, observed, date):
    w, alpha, beta, a0, a1, a2, b0, b1, b2 = model.params_
    x = model.x_[-1]
    row = a0 @ a0.T + np.outer(a1, a1) * (x @ x.T) + np.outer(a2, a2) * model.S1_[-1]
    column = b0 @ b0.T + np.outer(b1, b1) * (x.T @ x) + np.outer(b2, b2) * model.S2_[-1]
    energy = w + alpha * np.sum(x*x) + beta * model.trace_.iloc[-1] / model.scale_**2
    model.S1_, model.S2_ = row[None], column[None]
    model.time_index_ = pd.DatetimeIndex([date])
    model.trace_ = pd.Series([energy * model.scale_**2], index=model.time_index_)
    model.x_ = ((observed - model.mean_) / model.scale_)[None]


def simulate(model, horizon, size, rng):
    return simulate_matrix_innovations(model, horizon, size, rng)
