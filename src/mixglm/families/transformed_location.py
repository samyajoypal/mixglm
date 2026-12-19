"""Smooth location-scale regressions T(Y) = eta + sigma Z."""
from functools import partial

import numpy as np
from scipy import integrate, special

from .base import FamilySupport, UnivariateFamily


# Do not re-register Gaussian or lognormal as new distributions.
KERNELS = ("logistic", "gumbel_l", "gumbel_r", "hypsecant", "moyal")
TRANSFORMED = {k: ("real", k) for k in KERNELS}
TRANSFORMED.update({
    "weibull": ("positive", "gumbel_l"),
    "inverse_weibull": ("positive", "gumbel_r"),
    "loglogistic": ("positive", "logistic"),
    "log_hypsecant": ("positive", "hypsecant"),
    "log_moyal": ("positive", "moyal"),
})
TRANSFORMED.update({"logit_"+k: ("unit_interval", k) for k in ("normal", *KERNELS)})


def register_transformed(registry):
    for name in TRANSFORMED:
        registry.register(name, partial(TransformedLocationFamily, name), overwrite=True)


class _OpenUnitSupport(FamilySupport):
    def validate_y(self, y):
        y = np.asarray(y)
        if not np.all((y > 0) & (y < 1)):
            raise ValueError("Logit-transformed responses must be strictly between zero and one.")


def _kernel(kernel, z):
    """Standard log density and first two derivatives with respect to z."""
    if kernel == "normal":
        return -.5*(np.log(2*np.pi)+z*z), -z, -np.ones_like(z)
    if kernel == "logistic":
        return (special.log_expit(z)+special.log_expit(-z), -np.tanh(.5*z),
                -2*special.expit(z)*special.expit(-z))
    if kernel == "hypsecant":
        log_sech = np.log(2.)-np.logaddexp(z, -z)
        return log_sech-np.log(np.pi), -np.tanh(z), -np.exp(2*log_sech)
    with np.errstate(over="ignore"):
        if kernel == "moyal":
            a = np.exp(-z)
            return -.5*(np.log(2*np.pi)+z+a), .5*(a-1), -.5*a
        sign = 1 if kernel == "gumbel_l" else -1
        a = np.exp(sign*z)
        return sign*z-a, sign*(1-a), -a


class TransformedLocationFamily(UnivariateFamily):
    """The inverse link returns location on the transformed scale, not E[Y]."""

    is_discrete = False
    default_link_name = "identity"
    extra_param_names = ("log_sigma",)

    def __init__(self, name):
        self.name = name
        kind, self.kernel = TRANSFORMED[name]
        self._support = _OpenUnitSupport(kind) if kind == "unit_interval" else FamilySupport(kind)
        self.max_sigma = 1e4
        if kind == "positive":
            # Keep the exponential moment finite and away from its pole.
            self.max_sigma = {"moyal": .4999, "gumbel_l": 100.}.get(self.kernel, .9999)

    @property
    def support(self):
        return self._support

    def bounds_extra(self):
        return {"log_sigma": (np.log(1e-8), np.log(self.max_sigma))}

    def validate_extra(self, extra):
        super().validate_extra(extra)
        lo, hi = self.bounds_extra()["log_sigma"]
        if not lo <= float(extra["log_sigma"]) <= hi:
            raise ValueError(f"{self.name}: log_sigma outside allowed interval.")

    def transform_response(self, y):
        y = np.asarray(y, float)
        self.support.validate_y(y)
        if not np.isfinite(y).all():
            raise ValueError("Expected finite responses.")
        if self.support.kind == "positive":
            return np.log(y)
        if self.support.kind == "unit_interval":
            return special.logit(y)
        return y

    def initialize_extra(self, y, tau_k):
        t = self.transform_response(y)
        w = np.asarray(tau_k, float)
        if w.sum() <= 0:
            w = np.ones_like(t)
        sd = np.sqrt(np.average((t-np.average(t, weights=w))**2, weights=w))
        return {"log_sigma": float(np.log(np.clip(sd/1.5, 1e-3, .8*self.max_sigma)))}

    def logpdf_or_logpmf(self, y, params):
        self.validate_extra(params.extra)
        ls = float(params.extra["log_sigma"])
        t = self.transform_response(y)
        logpdf, _, _ = _kernel(self.kernel, (t-params.mu)*np.exp(-ls))
        if self.support.kind == "positive":
            logpdf = logpdf - t
        elif self.support.kind == "unit_interval":
            logpdf = logpdf - np.log(y) - np.log1p(-np.asarray(y))
        return logpdf-ls

    def derivatives(self, y, mu, extra):
        self.validate_extra(extra)
        inv = np.exp(-float(extra["log_sigma"]))
        z = (self.transform_response(y)-mu)*inv
        _, g, h = _kernel(self.kernel, z)
        # Chain rule for (location, log scale); the response Jacobian is constant.
        return -g*inv, h*inv**2, -1-z*g, z*(g+z*h), inv*(g+z*h)

    def mean_from_mu(self, mu, extra):
        self.validate_extra(extra)
        s = np.exp(float(extra["log_sigma"]))
        mu = np.asarray(mu, float)
        if self.support.kind == "real":
            shift = {"gumbel_l": -np.euler_gamma, "gumbel_r": np.euler_gamma,
                     "moyal": np.euler_gamma+np.log(2.)}.get(self.kernel, 0.)
            return mu + s*shift
        if self.support.kind == "positive":
            if self.kernel == "gumbel_l":
                log_mgf = special.gammaln(1+s)
            elif self.kernel == "gumbel_r":
                log_mgf = special.gammaln(1-s)
            elif self.kernel == "logistic":
                log_mgf = special.gammaln(1-s)+special.gammaln(1+s)
            elif self.kernel == "hypsecant":
                log_mgf = -np.log(np.cos(.5*np.pi*s))
            else:
                log_mgf = special.gammaln(.5-s)-special.gammaln(.5)-s*np.log(2.)
            return np.exp(mu+log_mgf)
        # The logistic-normal mean (and its analogues) is not expit(mu).
        def integrand(z):
            return special.expit(mu+s*z)*np.exp(_kernel(self.kernel, z)[0])
        value, error = integrate.quad_vec(integrand, -np.inf, np.inf, norm="max", epsabs=1e-10)
        if not np.isfinite(error) or error > 1e-7:
            raise ArithmeticError("Bounded mean quadrature did not converge.")
        return np.asarray(value)
