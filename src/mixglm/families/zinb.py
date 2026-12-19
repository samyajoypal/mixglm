from __future__ import annotations
import numpy as np
from typing import Dict, Any, Tuple, Optional
from scipy.special import expit
from mixglm.families._count_numerics import nb2_logpmf, zero_inflated_logpmf
from mixglm.families.base import UnivariateFamily, FamilySupport, FamilyParams, Array

class ZINB2Family(UnivariateFamily):
    name: str = "zinb"
    is_discrete: bool = True

    @property
    def support(self) -> FamilySupport:
        return FamilySupport(kind="nonnegative_int")

    @property
    def default_link_name(self) -> str:
        return "log"

    @property
    def extra_param_names(self) -> Tuple[str, ...]:
        return ("log_alpha", "logit_theta")

    def initialize_extra(self, y: Array, tau_k: Array) -> Dict[str, Any]:
        w = np.asarray(tau_k, dtype=float)
        ws = float(np.sum(w)) + 1e-8
        frac = float(np.sum((y == 0) * w) / ws)
        theta = max(1e-3, min(frac * 0.5, 0.99))
        return {
            "log_alpha": 0.0,
            "logit_theta": float(np.log(theta / (1.0 - theta)))
        }

    def bounds_extra(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        return {"log_alpha": (np.log(1e-12), np.log(1e6)), "logit_theta": (None, None)}

    def logpdf_or_logpmf(self, y: Array, params: FamilyParams) -> Array:
        la = float(params.extra.get("log_alpha", 0.0))
        lt = float(params.extra.get("logit_theta", -20.0))
        return zero_inflated_logpmf(y, nb2_logpmf(y, params.mu, np.exp(la)), lt)

    def mean_from_mu(self, mu: Array, extra: Dict[str, Any]) -> Array:
        mu = np.asarray(mu, dtype=float)
        lt = float(extra.get("logit_theta", -20.0))
        return expit(-lt) * mu
