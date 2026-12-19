"""Overdispersed GP-1 and GP-2, using the statsmodels mean parametrisation."""
import numpy as np
from scipy.special import expit, gammaln

from .base import FamilySupport, UnivariateFamily


class GeneralizedPoissonFamily(UnivariateFamily):
    """Var(Y|x) = mu * (1 + alpha * mu**(p-1))**2; alpha > 0."""

    is_discrete = True
    support = FamilySupport(kind="nonnegative_int")
    default_link_name = "log"
    extra_param_names = ("log_alpha",)

    def __init__(self, p):
        if p not in (1, 2):
            raise ValueError("Generalised Poisson p must be 1 or 2.")
        self.p = int(p)
        self.name = f"gp{self.p}"

    def initialize_extra(self, y, tau_k):
        y, w = np.asarray(y, float), np.asarray(tau_k, float)
        if w.sum() <= 0:
            w = np.ones_like(y)
        mean = max(float(np.average(y, weights=w)), 1e-8)
        var = np.average((y-mean)**2, weights=w)
        alpha = (np.sqrt(var/mean)-1) / mean**(self.p-1)
        return {"log_alpha": float(np.log(np.clip(alpha, 0.05, 100.)))}

    def bounds_extra(self):
        return {"log_alpha": (np.log(1e-12), np.log(1e6))}

    def validate_extra(self, extra):
        super().validate_extra(extra)
        if not np.isfinite(float(extra["log_alpha"])):
            raise ValueError("log_alpha must be finite.")

    def _terms(self, y, mu, extra):
        self.validate_extra(extra)
        y, mu = np.broadcast_arrays(np.asarray(y, float), np.asarray(mu, float))
        self.support.validate_y(y)
        if not (np.isfinite(y).all() and np.isfinite(mu).all() and (mu>0).all()):
            raise ValueError("GP requires finite counts and finite positive means.")
        eta = np.log(mu)
        b = float(extra["log_alpha"]) + (self.p-1)*eta
        log_y = np.log(y, out=np.full_like(y, -np.inf), where=y>0)
        # u = log(mu/(1+exp(b))); v = log((mu + y*exp(b))/(1+exp(b))).
        u = eta - np.logaddexp(0., b)
        v = np.logaddexp(u, log_y - np.logaddexp(0., -b))
        return y, u, v, b, log_y + b - eta

    def logpdf_or_logpmf(self, y, params):
        y, u, v, _, _ = self._terms(y, params.mu, params.extra)
        return u + (y-1)*v - np.exp(v) - gammaln(y+1)

    def loglink_derivatives(self, y, mu, extra):
        """Score and Hessian in eta and log alpha, in the NB2 block order."""
        y, _, v, b, log_odds = self._terms(y, mu, extra)
        k = self.p-1
        q, s = expit(b), expit(log_odds)
        dq, ds = q*expit(-b), s*expit(-log_odds)
        rate = np.exp(v)
        # ell = u + (y-1)v - exp(v) - log(y!), v-u = softplus(log_odds).
        # Combine terms before multiplying, avoiding cancellation for y=0.
        a = y-rate
        ge = expit(-b) if k else np.ones_like(q)
        ve, va = ge + (k-1)*s, s-q
        se = a*ge + (a-1)*(k-1)*s
        sa = -a*q + (a-1)*s
        hee = -a*k*k*dq + (a-1)*(k-1)**2*ds - rate*ve**2
        haa = -a*dq + (a-1)*ds - rate*va**2
        hea = -a*k*dq + (a-1)*(k-1)*ds - rate*ve*va
        return se, hee, sa, haa, hea
