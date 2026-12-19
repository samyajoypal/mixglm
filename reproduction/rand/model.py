"""NB2 then Poisson: log odds, five NB slopes incl. intercept, log alpha, five PO."""

import numpy as np
from scipy.special import expit, gammaln, log_expit

from experiments.revision.run_revision_audit import components_for
from mixglm.families._count_numerics import nb2_loglink_derivatives
from mixglm.inference.louis import _build_index, _pack_theta, _unpack_theta, louis_observed_information


class RandModel:
    def __init__(self, x, y, age_sd):
        self.x, self.y = x, y
        self.const = gammaln(y + 1)
        self.age = np.zeros(12)
        self.age[[2, 8]] = [-10 / age_sd, 10 / age_sd]
        self.components = components_for(dict(families=["nb2", "poisson"], lam=0., mask=None))
        self.idx = _build_index(self.components, x.shape[1])
        assert self.idx.names == ["eta_pi[0]", *[f"beta[0][{i}]" for i in range(5)],
                                  "extra[0].log_alpha_t", *[f"beta[1][{i}]" for i in range(5)]]

    def state(self, t):
        pi, betas, extras = _unpack_theta(t, components=self.components, idx=self.idx)
        return dict(pi=pi, betas=betas, extras=extras)

    def pack(self, fit):
        return _pack_theta(pi=fit.pi, betas=fit.betas, extras=fit.extras,
                           components=self.components, idx=self.idx)

    def parts(self, t):
        # Independent direct NB2 (size r) and Poisson log probabilities, with constants.
        a = self.x @ t[1:6]
        b = self.x @ t[7:]
        r = np.exp(-t[6])
        nb = (log_expit(t[0]) + gammaln(self.y+r) - gammaln(r) - self.const
              + self.y*(a+t[6]) - (self.y+r)*np.logaddexp(0., a+t[6]))
        po = log_expit(-t[0]) + self.y*b - np.exp(b) - self.const
        return nb, po, a, b

    def loglik(self, t):
        nb, po, _, _ = self.parts(t)
        return float(np.logaddexp(nb, po).sum())

    def posterior(self, t):
        nb, po, _, _ = self.parts(t)
        return expit(nb-po)

    def original(self, t):
        z = self.posterior(t)
        obj = louis_observed_information(y=self.y, X=self.x, components=self.components,
                  **self.state(t), tau=np.column_stack([z, 1-z]), ridge=0., derivative_method="analytic")
        return obj.info, obj.cov

    def score(self, t):
        nb, po, a, b = self.parts(t)
        z = expit(nb-po)
        s, _, u, _, _ = nb2_loglink_derivatives(self.y, np.exp(a), np.exp(t[6]))
        return np.r_[np.sum(z-expit(t[0])), self.x.T @ (z*s), z @ u,
                     self.x.T @ ((1-z)*(self.y-np.exp(b)))]

    def vectorised(self, t):
        """Two-component Louis prototype: conditional score variance = z(1-z) dd'."""
        x, y = self.x, self.y
        nb, po, a, b = self.parts(t)
        z = expit(nb-po)
        s, h, u, v, w = nb2_loglink_derivatives(y, np.exp(a), np.exp(t[6]))
        mu = np.exp(b)
        info = np.zeros((12, 12))
        info[0, 0] = len(y)*expit(t[0])*expit(-t[0])
        info[1:6, 1:6] = x.T @ ((-z*h)[:, None]*x)
        info[1:6, 6] = info[6, 1:6] = x.T @ (-z*w)
        info[6, 6] = -z @ v
        info[7:, 7:] = x.T @ (((1-z)*mu)[:, None]*x)
        d = np.column_stack((np.ones(len(y)), s[:, None]*x, u, (mu-y)[:, None]*x))
        info -= d.T @ ((z*(1-z))[:, None]*d)
        return (info+info.T)/2
