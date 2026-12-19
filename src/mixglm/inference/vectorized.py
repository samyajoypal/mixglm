"""Analytical joint information for unpenalised mixtures with constant weights."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from scipy import special

from mixglm.families._count_numerics import nb2_loglink_derivatives, nb2_logpmf
from mixglm.families.registry import FamilyRegistry, register_defaults
from mixglm.families.transformed_location import TRANSFORMED
from mixglm.identifiability import audit_family_tuple
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.links.logit import LogitLink
from mixglm.penalties.base import NoPenalty
from .analytic_blocks import ANALYTIC_FAMILIES, _skew_normal, _student_t
from .louis import LouisResult, _build_index, _pack_theta


@dataclass
class JointInformation(LouisResult):
    """Unregularised results in fitted coordinates. Inspect issues before inference."""
    score: Optional[np.ndarray] = None
    loglik: float = np.nan
    stationarity: float = np.nan
    condition: float = np.nan
    issues: Tuple[str, ...] = ()
    restrictions: Tuple[str, ...] = ()
    newton_decrement: float = np.nan
    fit_map: Optional[np.ndarray] = None
    fit_cov: Optional[np.ndarray] = None
    fit_theta: Optional[np.ndarray] = None


@lru_cache(maxsize=1)
def _builtin_types():
    # Do not let a custom registry override inherit a built-in derivative.
    registry = FamilyRegistry()
    register_defaults(registry=registry)
    return {name: type(registry.create(name)) for name in ANALYTIC_FAMILIES}


def _recession_issue(x, y, group):
    """Look for a simultaneous improving direction in count/logit regressions."""
    if group not in ("binary", "nonnegative_int"):
        return None
    from scipy.optimize import linprog
    scale = np.max(abs(x), axis=0)
    z = x / np.where(scale > 0, scale, 1.)
    if group == "binary":
        eq = None
        directions = (2*y-1)[:, None]*z
    else:
        # A log-mean direction must preserve every positive row and can
        # decrease any zero row, strictly for at least one observation.
        eq = z[y > 0]
        if not len(eq):
            eq = None
        elif np.linalg.matrix_rank(eq) == x.shape[1]:
            return None
        directions = -z[y == 0]
        if not len(directions):
            return None
    # Homogeneous cone: sum of nonnegative improvements can be scaled to 1.
    a = -np.vstack([directions, directions.sum(axis=0)])
    b = np.r_[np.zeros(len(directions)), -1.]
    lp = linprog(np.zeros(x.shape[1]), A_ub=a, b_ub=b, A_eq=eq,
                 b_eq=None if eq is None else np.zeros(len(eq)),
                 bounds=(None, None), method="highs")
    if lp.status == 2:
        return None
    if not lp.success:
        return "inconclusive recession check"
    return "binary separation" if group == "binary" else "count recession direction"


def _count(name, y, mu, extra, g, h):
    nb = name in ("nb2", "zinb")
    if nb:
        alpha = np.exp(extra["log_alpha"])
        g[:,0], h[:,0,0], g[:,1], h[:,1,1], h[:,0,1] = nb2_loglink_derivatives(y,mu,alpha)
        h[:,1,0] = h[:,0,1]
    else:
        g[:,0], h[:,0,0] = y-mu, -mu
    if name not in ("zip","zinb"):
        return
    # A zero has an extra latent allocation between the atom and the count law.
    lt = extra["logit_theta"]
    theta = special.expit(lt)
    g[:,-1], h[:,-1,-1] = -theta, -theta*special.expit(-lt)
    zero = y == 0
    if not zero.any():
        return
    logp = nb2_logpmf(y[zero],mu[zero],alpha) if nb else -mu[zero]
    w, r = special.expit(logp-lt), special.expit(lt-logp)
    base = g[zero,:-1]
    g[zero,:-1] = w[:,None]*base
    g[zero,-1] += r
    h[zero,:-1,:-1] = (w[:,None,None]*h[zero,:-1,:-1] +
                        (w*r)[:,None,None]*base[:,:,None]*base[:,None,:])
    h[zero,:-1,-1] = h[zero,-1,:-1] = -(w*r)[:,None]*base
    h[zero,-1,-1] += w*r


def _derivatives(family, y, mu, extra):
    """Rows are observations; local coordinates are predictor then nuisance."""
    name = family.name
    n, q = len(y), 1+len(family.extra_param_names)
    g, h = np.zeros((n,q)), np.zeros((n,q,q))
    if name in ("poisson","nb2","zip","zinb"):
        _count(name,y,mu,extra,g,h)
    elif name in TRANSFORMED or name in ("gp1","gp2"):
        fn = family.derivatives if name in TRANSFORMED else family.loglink_derivatives
        g[:,0], h[:,0,0], g[:,1], h[:,1,1], h[:,0,1] = fn(y,mu,extra)
        h[:,1,0] = h[:,0,1]
    elif name in ("skew_normal","student_t"):
        block = (_student_t if name=="student_t" else _skew_normal)(y,mu,extra)
        g[:,0], g[:,1:] = block.score_mu, block.score_extra.T
        h[:,0,0], h[:,1:,1:] = block.hess_mu_mu, np.moveaxis(block.hess_extra_extra, -1, 0)
        h[:,0,1:] = h[:,1:,0] = block.hess_mu_extra.T
    elif name in ("gaussian","lognormal"):
        normal = name=="gaussian"
        r = (y if normal else np.log(y))-mu
        v = np.exp(extra["log_sigma2"] if normal else 2*extra["log_sigma"])
        a = .5 if normal else 1.
        g[:,0], h[:,0,0] = r/v, -1/v
        g[:,1], h[:,1,1] = a*(r*r/v-1), -2*a*a*r*r/v
        h[:,0,1] = h[:,1,0] = -2*a*r/v
    elif name in ("gamma","exponential"):
        k = np.exp(extra["log_shape"]) if name=="gamma" else 1.
        g[:,0], h[:,0,0] = k*(y/mu-1), -k*y/mu
        if name=="gamma":
            g[:,1] = k*(np.log(y/mu)-y/mu-special.digamma(k)+np.log(k)+1)
            h[:,1,1] = g[:,1]+k-k*k*special.polygamma(1,k)
            h[:,0,1] = h[:,1,0] = g[:,0]
    elif name=="inverse_gaussian":
        lam = np.exp(extra["log_lambda"])
        g[:,0], h[:,0,0] = lam*(y/mu-1)/mu, lam*(1-2*y/mu)/mu
        h[:,1,1] = -.5*lam*(y/mu-1)**2/y
        g[:,1] = .5+h[:,1,1]
        h[:,0,1] = h[:,1,0] = g[:,0]
    elif name=="geometric":
        g[:,0], h[:,0,0] = (y-mu)/(1+mu), -(y+1)*(mu/(1+mu))/(1+mu)
    elif name=="bernoulli":
        g[:,0], h[:,0,0] = y-mu, -mu*(1-mu)
    elif name=="beta":
        phi = np.exp(extra["log_phi"])
        a, b = mu*phi, (1-mu)*phi
        u, v = np.log(y)-special.digamma(a), np.log1p(-y)-special.digamma(b)
        da, db = special.polygamma(1,a), special.polygamma(1,b)
        m = phi*mu*(1-mu)
        g[:,0], g[:,1] = m*(u-v), phi*special.digamma(phi)+a*u+b*v
        h[:,0,0] = (1-2*mu)*g[:,0]-m*m*(da+db)
        h[:,1,1] = g[:,1]+phi*phi*special.polygamma(1,phi)-a*a*da-b*b*db
        h[:,0,1] = h[:,1,0] = g[:,0]+m*(b*db-a*da)
    else:
        raise NotImplementedError(name)
    return g,h


def _domain(name, y, mu):
    if name in ("gamma","exponential","geometric","inverse_gaussian") and np.any(mu <= 1e-12):
        raise ValueError(f"{name}: clipped mean")
    if name in ("beta","bernoulli"):
        eps = 1e-8 if name=="beta" else 1e-12
        if np.any((mu<=eps)|(mu>=1-eps)):
            raise ValueError(f"{name}: clipped probability")
        if name=="beta" and np.any((y<=eps)|(y>=1-eps)):
            raise ValueError("beta: clipped observation")
        if name=="bernoulli" and not np.isin(y,[0.,1.]).all():
            raise ValueError("Bernoulli observations must be binary")
    if name in ("gamma","exponential","lognormal","inverse_gaussian") and np.any(y<=1e-300):
        raise ValueError("Clipped positive observation")


def _accumulate(x, y, offset, components, pi, beta, extras, idx, info, score, totals):
    """Add a row batch. The only dense cross-component product is a score Gram matrix."""
    n, k = len(y), len(pi)
    eta = x @ beta.T + offset[:,None]
    logparts = np.empty_like(eta)
    means = []
    for j,c in enumerate(components):
        if type(c.link) is not IdentityLink and np.any(np.abs(eta[:,j]) >= 700):
            raise ValueError("Predictor outside smooth link domain")
        mu = c.link.inverse(eta[:,j])
        _domain(c.family.name,y,mu)
        means.append(mu)
        logparts[:,j] = np.log(pi[j])+c.family.loglik_component(y,mu,extras[j])
    ll = special.logsumexp(logparts,axis=1)
    w = np.exp(logparts-ll[:,None])
    totals += w.sum(axis=0)
    mix = slice(0,k-1)
    # Conditional mean of complete scores, omitting the deterministic -pi
    # in the mixing block (it cancels in the conditional covariance).
    mean = np.empty((n,len(score)))
    mean[:,mix] = w[:,mix]
    for j,c in enumerate(components):
        b, e = idx.beta_slices[j], idx.extra_slices[j]
        a = w[:,j]
        active = a > 0
        if active.all():
            g,h = _derivatives(c.family,y,means[j],extras[j])
        else:
            q = 1+e.stop-e.start
            g,h = np.zeros((n,q)), np.zeros((n,q,q))
            if active.any():
                g[active],h[active] = _derivatives(c.family,y[active],means[j][active],extras[j])
        mean[:,b] = (a*g[:,0])[:,None]*x
        mean[:,e] = a[:,None]*g[:,1:]
        # Negative expectation of H + ss' within the occupied component.
        local = -a[:,None,None]*h
        if k > 1:
            weighted = np.sqrt(a)[:,None]*g
            local -= weighted[:,:,None]*weighted[:,None,:]
        info[b,b] += x.T @ (local[:,0,0,None]*x)
        if e.stop>e.start:
            cross = x.T @ local[:,0,1:]
            info[b,e] += cross
            info[e,b] += cross.T
            info[e,e] += local[:,1:,1:].sum(axis=0)
        if j<k-1:
            block = slice(b.start,e.stop)
            cross = mean[:,block].sum(axis=0)
            info[j,block] -= cross
            info[block,j] -= cross
    if k > 1:
        info += mean.T @ mean
    score += mean.sum(axis=0)
    return ll.sum()


def vectorized_louis(*, y, X, components, pi, betas, extras, offset=None, batch_size=8192,
                     information_only=False, min_pi=0.):
    """Full analytical Louis matrix, arbitrary K, built-in families and default links.

    All parameters are in fitted coordinates. Memberships are recomputed. No
    penalisation, masked fits, ridge, variance clipping or numerical fallback.
    information_only skips inversion and is not sufficient for Wald inference.
    """
    x, y = np.asarray(X,float), np.asarray(y,float)
    pi, beta = np.asarray(pi,float), np.asarray(betas,float)
    k = len(components)
    if x.ndim!=2 or not x.size or y.shape!=(len(x),) or not k:
        raise ValueError("Provide a nonempty design, components and one response per row")
    n,p = x.shape
    off = np.zeros(n) if offset is None else np.asarray(offset,float)
    if beta.shape!=(k,p) or len(extras)!=k or off.shape!=(n,) or pi.shape!=(k,):
        raise ValueError("Incompatible parameter, design or offset dimensions")
    if not all(np.isfinite(z).all() for z in (x,y,off,beta,pi)) or np.any(pi<=0) or abs(pi.sum()-1)>1e-10:
        raise ValueError("Inputs must be finite and weights strictly positive and sum to one")
    if not isinstance(batch_size,int) or batch_size<1:
        raise ValueError("batch_size must be a positive integer")
    issues, sources, groups = [], {}, set()
    if not np.isfinite(min_pi) or min_pi < 0 or k*min_pi >= 1:
        raise ValueError("Invalid mixing-weight constraint")
    if pi.min() <= min_pi + 1e-8:
        issues.append("active mixing-weight constraint")
    if pi.min()<=1e-4:
        issues.append("small mixing weight")
    for j,c in enumerate(components):
        f, ex = c.family, extras[j]
        if type(f) is not _builtin_types().get(f.name) or type(c.link) is not {
                "identity":IdentityLink, "log":LogLink, "logit":LogitLink}[f.default_link_name]:
            raise NotImplementedError(f"No analytical default-link block for {c.name}")
        if type(c.penalty) is not NoPenalty or (c.coef_mask is not None and
                                               (len(c.coef_mask)!=p or not all(c.coef_mask))):
            raise ValueError("Requires an unrestricted unpenalised fit")
        groups.add("binary" if f.name=="bernoulli" else f.support.kind)
        f.support.validate_y(y)
        f.validate_extra(ex)
        if set(ex)!=set(f.extra_param_names):
            raise ValueError(f"Unexpected nuisance coordinates for {f.name}")
        for key,(lo,hi) in f.bounds_extra().items():
            v = float(ex[key])
            if not np.isfinite(v) or (lo is not None and v<lo) or (hi is not None and v>hi):
                raise ValueError(f"Invalid {key} for {f.name}")
            if ((lo is not None and v-lo<=1e-5) or (hi is not None and hi-v<=1e-5)
                or (key=="log_alpha" and v<=np.log(1e-5))
                or (key=="logit_theta" and special.expit(-abs(v))<=1e-5)):
                issues.append(f"component {j}: {key} near boundary")
        key = f"{f.name}:analytic"
        sources[key] = sources.get(key,0)+n
    if len(groups)>1:
        raise ValueError("Components must use a common response group")
    idx = _build_index(components,p)
    theta = _pack_theta(pi=pi,betas=beta,extras=extras,components=components,idx=idx)
    theta[:k-1] = np.log(pi[:-1])-np.log(pi[-1])
    info = np.zeros((len(theta),len(theta)))
    totals, score = np.zeros(k), np.zeros_like(theta)
    ll = 0.
    for i in range(0,n,batch_size):
        s = slice(i,i+batch_size)
        ll += _accumulate(x[s],y[s],off[s],components,pi,beta,extras,idx,info,score,totals)
    m = pi[:-1]
    info[:k-1,:k-1] += np.diag(n*m-totals[:-1])-n*np.outer(m,m)
    score[:k-1] -= n*m
    info = (info+info.T)/2
    if not np.isfinite(info).all() or not np.isfinite(score).all() or not np.isfinite(ll):
        raise ValueError("Non-finite log likelihood, score or information")
    residual = max(np.max(abs(score))/n, .5*np.ptp(totals/pi)/n)
    if residual>1e-5:
        issues.append("not stationary")
    audit = audit_family_tuple([c.family.name for c in components])
    if audit.status=="known_nonidentifiable":
        issues.append("known nonidentifiability")
    cov = se = None
    cond = decrement = np.nan
    if not information_only:
        issue = _recession_issue(x, y, next(iter(groups)))
        if issue:
            issues.append(issue)
        eig = np.linalg.eigvalsh(info)
        cond = eig[-1]/eig[0] if eig[0]>0 else np.inf
        if cond>1e12:
            issues.append("non-positive or ill-conditioned information")
        else:
            v = np.linalg.inv(info)
            if np.isfinite(v).all() and (v.diagonal()>0).all():
                cov = (v+v.T)/2
                se = np.sqrt(cov.diagonal())
                # Norm of the quadratic Newton step in joint SE units.
                decrement = float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(info), score)))
                if not np.isfinite(decrement) or decrement > .01:
                    issues.append("large information-scaled score")
            else:
                issues.append("invalid covariance")
    return JointInformation(theta,info,cov,se,idx.names,sources,score,float(ll),float(residual),
                            float(cond),tuple(issues),tuple(a.code for a in audit.issues),decrement)
