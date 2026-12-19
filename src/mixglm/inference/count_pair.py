"""Vectorised Louis information for unpenalised two-component count regressions."""
import numpy as np
from scipy.special import expit

from mixglm.families._count_numerics import nb2_loglink_derivatives
from mixglm.families.generalized_poisson import GeneralizedPoissonFamily
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.poisson import PoissonFamily
from mixglm.links.log import LogLink
from mixglm.penalties.base import NoPenalty
from .louis import LouisResult, _build_index, _pack_theta


def count_pair_louis(*, y, X, components, pi, betas, extras, offset=None):
    """Full summed information at supplied parameters, in fitted coordinates.

    For log-link Poisson, NB2, GP-1 and GP-2 pairs. Recomputes memberships.
    No ridge or variance clipping. Non-positive or ill-conditioned information
    yields cov=se=None. Does not check identification, stationarity, selection,
    or whether the sampling model is appropriate for a Wald interval.
    """
    x, y = np.asarray(X, float), np.asarray(y, float)
    pi, beta = np.asarray(pi, float), np.asarray(betas, float)
    if x.ndim != 2 or not x.size or y.shape != (len(x),):
        raise ValueError("Expected a non-empty design and one response per row.")
    n, p = x.shape
    if len(components) != 2 or len(extras) != 2 or beta.shape != (2,p):
        raise ValueError("Expected parameters for two full regressions.")
    if pi.shape != (2,) or not np.all(pi > 1e-4) or abs(pi.sum()-1) > 1e-10:
        raise ValueError("Expected two interior probabilities summing to one.")
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    if off.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("Expected finite counts and one offset per row.")
    eta = x @ beta.T + off[:,None]
    if not np.isfinite(eta).all() or np.max(abs(eta)) >= 700:
        raise ValueError("Log means must be finite and inside the link clipping limits.")
    mu = np.exp(eta)
    parts = np.empty((n,2))
    for k, comp in enumerate(components):
        if (type(comp.link) is not LogLink or type(comp.penalty) is not NoPenalty
                or comp.coef_mask is not None and not all(comp.coef_mask)
                or type(comp.family) not in (PoissonFamily, NegativeBinomial2Family, GeneralizedPoissonFamily)):
            raise ValueError("Only unrestricted, unpenalised log-link Poisson, NB2, GP-1 and GP-2 pairs.")
        if comp.coef_mask is not None and len(comp.coef_mask) != p:
            raise ValueError("Coefficient mask does not match the design.")
        if comp.family.extra_param_names:
            comp.family.validate_extra(extras[k])
            lo, hi = comp.family.bounds_extra()["log_alpha"]
            if not max(lo + 1e-5, np.log(1e-5)) < extras[k]["log_alpha"] < hi - 1e-5:
                raise ValueError("Dispersion near the Poisson limit or a numerical boundary.")
        parts[:,k] = np.log(pi[k]) + comp.family.loglik_component(y, mu[:,k], extras[k])
    log_odds = parts[:,0]-parts[:,1]
    weights = (expit(log_odds), expit(-log_odds))
    idx = _build_index(components, p)
    theta = _pack_theta(pi=pi, betas=beta, extras=extras, components=components, idx=idx)
    info = np.zeros((len(theta),len(theta)))
    info[0,0] = n*pi[0]*pi[1]
    # Conditional score covariance for two classes is w0*w1*(s0-s1)(s0-s1)'.
    delta = np.empty((n,len(theta)))
    delta[:,0] = 1.
    sources = {}
    for k, comp in enumerate(components):
        w, sign, b = weights[k], 1-2*k, idx.beta_slices[k]
        fam = comp.family
        key = f"{fam.name}:analytic"
        sources[key] = sources.get(key,0) + n
        if type(fam) is PoissonFamily:
            s, h = y-mu[:,k], -mu[:,k]
        else:
            if type(fam) is NegativeBinomial2Family:
                deriv = nb2_loglink_derivatives(y, mu[:,k], np.exp(extras[k]["log_alpha"]))
            else:
                deriv = fam.loglink_derivatives(y, mu[:,k], extras[k])
            s, h, sa, haa, hea = deriv
            j = idx.extra_slices[k].start
            delta[:,j] = sign*sa
            info[j,j] = -w @ haa
            info[b,j] = info[j,b] = x.T @ (-w*hea)
        delta[:,b] = (sign*s)[:,None]*x
        info[b,b] = x.T @ ((-w*h)[:,None]*x)
    info -= delta.T @ ((weights[0]*weights[1])[:,None]*delta)
    info = (info + info.T)/2
    if not np.isfinite(info).all():
        raise ValueError("Non-finite information.")
    eig = np.linalg.eigvalsh(info)
    cov = se = None
    if eig[0] > 0 and eig[-1]/eig[0] <= 1e12:
        v = np.linalg.inv(info)
        if np.isfinite(v).all() and np.all(v.diagonal() > 0):
            cov = (v+v.T)/2
            se = np.sqrt(cov.diagonal())
    return LouisResult(theta, info, cov, se, idx.names, sources)
