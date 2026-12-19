# src/mixglm/families/registry.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Callable, List

from mixglm.families.base import UnivariateFamily


@dataclass
class FamilyRegistry:
    """
    Simple registry for univariate families.

    Allows:
    - registering a family factory under a name
    - creating families by name (useful for selection/model-space exploration)
    """
    _factories: Dict[str, Callable[[], UnivariateFamily]]

    def __init__(self) -> None:
        self._factories = {}

    def register(self, name: str, factory: Callable[[], UnivariateFamily], *, overwrite: bool = False) -> None:
        key = str(name).lower()
        if (key in self._factories) and (not overwrite):
            raise KeyError(f"Family '{name}' already registered. Use overwrite=True to replace.")
        self._factories[key] = factory

    def create(self, name: str) -> UnivariateFamily:
        key = str(name).lower()
        if key not in self._factories:
            raise KeyError(f"Family '{name}' not registered. Available: {sorted(self._factories.keys())}")
        return self._factories[key]()

    def available(self) -> List[str]:
        return sorted(self._factories.keys())


# Global registry instance
FAMILIES = FamilyRegistry()


def register_defaults(*, registry: FamilyRegistry = FAMILIES) -> None:
    """
    Register built-in families.
    Safe to call multiple times (overwrite=True).
    """
    # local imports to avoid heavy import chains
    from mixglm.families.gaussian import GaussianFamily
    from mixglm.families.student_t import StudentTFamily

    from mixglm.families.poisson import PoissonFamily
    from mixglm.families.negative_binomial import NegativeBinomial2Family
    from mixglm.families.generalized_poisson import GeneralizedPoissonFamily
    from mixglm.families.transformed_location import register_transformed

    from mixglm.families.gamma import GammaFamily
    from mixglm.families.exponential import ExponentialFamily
    from mixglm.families.lognormal import LogNormalFamily
    from mixglm.families.inverse_gaussian import InverseGaussianFamily

    from mixglm.families.bernoulli import BernoulliFamily
    from mixglm.families.geometric import GeometricFamily
    from mixglm.families.zip import ZIPoissonFamily
    from mixglm.families.zinb import ZINB2Family

    from mixglm.families.beta import BetaFamily

    from mixglm.families.skew_normal import SkewNormalFamily
    from mixglm.families.genhyperbolic import GeneralizedHyperbolicFamily

    # skew-t variants
    from mixglm.families.skew_t import SkewTFamily              # SciPy jf_skew_t
    from mixglm.families.azzalini_skew_t import AzzaliniSkewTFamily  # external skewt-scipy

    # --- register ---
    registry.register("gaussian", lambda: GaussianFamily(), overwrite=True)
    registry.register("student_t", lambda: StudentTFamily(), overwrite=True)

    registry.register("poisson", lambda: PoissonFamily(), overwrite=True)
    registry.register("nb2", lambda: NegativeBinomial2Family(), overwrite=True)
    registry.register("gp1", lambda: GeneralizedPoissonFamily(1), overwrite=True)
    registry.register("gp2", lambda: GeneralizedPoissonFamily(2), overwrite=True)
    register_transformed(registry)

    registry.register("gamma", lambda: GammaFamily(), overwrite=True)
    registry.register("exponential", lambda: ExponentialFamily(), overwrite=True)
    registry.register("lognormal", lambda: LogNormalFamily(), overwrite=True)
    registry.register("inverse_gaussian", lambda: InverseGaussianFamily(), overwrite=True)

    registry.register("bernoulli", lambda: BernoulliFamily(), overwrite=True)
    registry.register("geometric", lambda: GeometricFamily(), overwrite=True)
    registry.register("zip", lambda: ZIPoissonFamily(), overwrite=True)
    registry.register("zinb", lambda: ZINB2Family(), overwrite=True)

    registry.register("beta", lambda: BetaFamily(), overwrite=True)

    registry.register("skew_normal", lambda: SkewNormalFamily(), overwrite=True)
    registry.register("genhyperbolic", lambda: GeneralizedHyperbolicFamily(), overwrite=True)

    # skew-t: keep both names explicit to avoid ambiguity in papers
    registry.register("jf_skew_t", lambda: SkewTFamily(), overwrite=True)
    registry.register("azzalini_skew_t", lambda: AzzaliniSkewTFamily(), overwrite=True)
