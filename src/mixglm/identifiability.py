"""Bounded structural audit of an unrestricted mixture's family-name tuple.

Rule version 1.2 covers two exact base/inflated role exchanges (Poisson/ZIP
and NB2/ZINB), continuous zero-mass reallocation between inflated components,
overlapping subfamilies, opposite-shape skew normals, and repeated
Bernoulli/beta components. This is not
an identifiability theorem or a fitted-parameter diagnostic. In particular,
an empty issue list means UNVERIFIED, never identifiable.

The rules assume the built-in family parameterizations, constant positive
mixing weights, freely estimated component-specific nuisance parameters, and
unrestricted regressions with their default links on a common design. They do
not inspect design rank/support, coefficient masks, offsets, custom registry
overrides, fitted parameters, or identifying constraints. Ordinary component
label permutations, coincident components in general, and all other possible
failures are outside this finite rule set. Penalties and optimizer convergence
are not identification certificates.

The algebraic witnesses concern the mathematical families, with parameters
away from numerical clipping thresholds. A known failure establishes that the
unrestricted model is not injective, not that every fitted point has the same
ambiguity or that every restricted version fails.

``known_nonidentifiable`` is reserved for exact mixture transformations
below. ``needs_restrictions`` flags an overlap/design concern or an inflated
tuple not covered by those transformations; it does not assert generic
nonidentifiability. Some such warnings include exact failures on a submodel.
Even a singleton ZIP/ZINB remains unverified, not intrinsically nonidentifiable.
Increment RULE_VERSION when the rules or their interpretations change.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Sequence, Tuple


RULE_VERSION = "1.2"

AuditStatus = Literal[
    "known_nonidentifiable", "needs_restrictions", "unverified"
]


@dataclass(frozen=True)
class IdentifiabilityIssue:
    """A rule finding; component indices are zero-based input positions."""

    code: str
    status: AuditStatus
    component_indices: Tuple[int, ...]
    description: str


@dataclass(frozen=True)
class IdentifiabilityAudit:
    """Immutable diagnostic, with no positive identification certificate.

    ``status`` reports the strongest finding. ``structurally_risky=False``
    means only that no rule matched, not that the tuple passed an exhaustive
    audit. The original component ordering and multiplicities are preserved.
    """

    family_names: Tuple[str, ...]
    issues: Tuple[IdentifiabilityIssue, ...]
    rule_version: str = RULE_VERSION

    @property
    def status(self) -> AuditStatus:
        if any(issue.status == "known_nonidentifiable" for issue in self.issues):
            return "known_nonidentifiable"
        if any(issue.status == "needs_restrictions" for issue in self.issues):
            return "needs_restrictions"
        return "unverified"

    @property
    def structurally_risky(self) -> bool:
        return bool(self.issues)


_NAME_ALIASES = {"p": "poisson", "skewnormal": "skew_normal", "zinb2": "zinb"}
_INFLATED_BASES = {"zip": "poisson", "zinb": "nb2"}

_BASE_INFLATED_PAIRS = {
    frozenset(("poisson", "zip")): "poisson_zip_role_exchange",
    frozenset(("nb2", "zinb")): "nb2_zinb_role_exchange",
}

_OVERLAPPING_PAIRS = {
    frozenset(("weibull", "exponential")): (
        "weibull_exponential_overlap",
        "Weibull(log_sigma=0) equals exponential at mean exp(eta).",
    ),
    frozenset(("weibull", "gamma")): (
        "weibull_gamma_overlap",
        "Weibull(log_sigma=0) and Gamma(log_shape=0) both include exponential.",
    ),
    frozenset(("logit_logistic", "beta")): (
        "logit_logistic_beta_overlap",
        "Logit-logistic with location zero and scale one equals Beta(1,1).",
    ),
    frozenset(("gp1", "gp2")): (
        "gp_dispersion_overlap",
        "At a common constant mean m, GP-1(alpha=a) equals GP-2(alpha=a/m).",
    ),
    frozenset(("gamma", "exponential")): (
        "gamma_exponential_overlap",
        "Gamma(log_shape=0) equals exponential at the same mu(x).",
    ),
    frozenset(("nb2", "geometric")): (
        "nb2_geometric_overlap",
        "NB2(log_alpha=0) equals geometric at the same mu(x).",
    ),
    frozenset(("gaussian", "skew_normal")): (
        "gaussian_skew_normal_overlap",
        "Skew-normal(shape=0) equals Gaussian at the same location mu(x), "
        "with log_sigma2=2*log_scale.",
    ),
}


def audit_family_tuple(family_names: Sequence[str]) -> IdentifiabilityAudit:
    """Audit names without fitting, registry mutation, or new dependencies.

    Names are case-insensitive with surrounding whitespace ignored; the
    shorthands P, skewnormal, and ZINB2 normalize to registry names. Other names
    pass through, so custom/unknown families are unverified unless a listed
    rule applies to other components. Registry membership and response-support
    compatibility are not validated here. Pass at least one nonempty string,
    not a bare string. Family objects and ComponentSpec objects are not inputs.

    Known witnesses hold for all x, not just an intercept-only design:

    * Base/inflated pair: write its contribution as
      a*f_u + b*((1-t)*f_v + t*delta_0). Set a'=b*(1-t), b'=a+b*t,
      t'=b*t/b', and exchange u and v (including NB2 dispersions). The
      distribution and total weight a+b are unchanged. This is not merely a
      permutation of the original component distributions: the inflated slot
      retains its family label but gets a different kernel and inflation.
    * Two inflated components: hold c_i=pi_i*(1-theta_i) fixed. Set
      pi_1'=pi_1+d, pi_2'=pi_2-d, theta_i'=1-c_i/pi_i'. For
      -pi_1*theta_1 < d < pi_2*theta_2 all parameters remain interior and the
      total structural zero mass is unchanged. Kernels need not match.

    Unchanged spectator components allow either witness inside larger tuples.
    A single inflated component with a different base family has no such
    witness from these rules and receives only a needs-restrictions warning.
    """
    if isinstance(family_names, (str, bytes)):
        raise TypeError("family_names must be a sequence of names, not a string.")

    normalized = []
    for name in family_names:
        if not isinstance(name, str):
            raise TypeError("Each family name must be a string.")
        key = name.strip().lower()
        if not key:
            raise ValueError("Family names must not be empty.")
        normalized.append(_NAME_ALIASES.get(key, key))
    names = tuple(normalized)
    if not names:
        raise ValueError("At least one family name is required.")

    issues = []
    inflated = tuple(i for i, name in enumerate(names) if name in _INFLATED_BASES)
    if len(inflated) >= 2:
        issues.append(IdentifiabilityIssue(
            code="zero_mass_reallocation",
            status="known_nonidentifiable",
            component_indices=inflated,
            description=(
                "At least two independently zero-inflated components permit "
                "continuous reallocation of structural zero mass. Keep each "
                "pi_i*(1-theta_i) fixed, shift weight between two components, "
                "and set theta_i'=1-pi_i*(1-theta_i)/pi_i'. All conditional "
                "laws are unchanged, even with different kernels, regressions, "
                "or dispersions. Restrictions on weights/inflation require a "
                "separate audit; distinct base parameters alone do not fix this."
            ),
        ))
    elif len(inflated) == 1 and len(names) > 1:
        base = _INFLATED_BASES[names[inflated[0]]]
        if base not in names:
            issues.append(IdentifiabilityIssue(
                code="zero_inflated_mixture",
                status="needs_restrictions",
                component_indices=tuple(range(len(names))),
                description=(
                    "A multi-component tuple contains a freely zero-inflated "
                    "family. Its weight and zero allocation require separate "
                    "identification analysis or justified restrictions. No "
                    "exact role-exchange or continuous reallocation witness "
                    "is asserted here: the other families are not its matching "
                    "base family. This warning is not proof of nonidentifiability."
                ),
            ))

    for i, j in combinations(range(len(names)), 2):
        pair = frozenset((names[i], names[j]))
        if pair in _BASE_INFLATED_PAIRS:
            issues.append(IdentifiabilityIssue(
                code=_BASE_INFLATED_PAIRS[pair],
                status="known_nonidentifiable",
                component_indices=(i, j),
                description=(
                    "The base and its zero-inflated family admit an exact "
                    "role exchange: a*f_u+b*((1-t)*f_v+t*delta_0) is unchanged "
                    "by swapping base kernels and using a'=b*(1-t), b'=a+b*t, "
                    "t'=b*t/b'. Exchange entire regressions and, for NB2/ZINB, "
                    "dispersions, which may be distinct. This is more than "
                    "ordinary component-label switching and holds for every x. "
                    "Removing it requires restrictions that exclude this "
                    "transformation, with a separate identification argument."
                ),
            ))
        if pair in _OVERLAPPING_PAIRS:
            code, identity = _OVERLAPPING_PAIRS[pair]
            issues.append(IdentifiabilityIssue(
                code=code,
                status="needs_restrictions",
                component_indices=(i, j),
                description=(
                    identity + " On this overlapping submodel, coincident "
                    "component laws allow continuous weight splitting and "
                    "family labels are ambiguous. Exclude the overlap or "
                    "justify identifying restrictions. This is a conditional "
                    "alias, not a claim of generic nonidentifiability away "
                    "from the overlap."
                ),
            ))

    skew = tuple(i for i, name in enumerate(names) if name == "skew_normal")
    if len(skew) >= 2:
        issues.append(IdentifiabilityIssue(
            code="opposite_skew_normal",
            status="known_nonidentifiable",
            component_indices=skew,
            description=(
                "Equal-weight skew normals with common location/scale and "
                "opposite nonzero shapes average to a Gaussian. Different "
                "shape magnitudes give distinct two-component representations, "
                "even with nonconstant regressions. Excluding shape zero alone "
                "does not identify the unrestricted model."
            ),
        ))

    beta = tuple(i for i, name in enumerate(names) if name == "beta")
    if len(beta) >= 2:
        issues.append(IdentifiabilityIssue(
            code="beta_order_alias",
            status="needs_restrictions",
            component_indices=beta,
            description=(
                "Beta(a,b) equals a/(a+b)*Beta(a+1,b) + "
                "b/(a+b)*Beta(a,b+1). Thus an intercept-only submodel has "
                "an exact one-versus-two distinct-atom representation; "
                "the unrestricted library fails identification across orders. "
                "This rule does not assert failure at every regression design."
            ),
        ))

    bernoulli = tuple(i for i, name in enumerate(names) if name == "bernoulli")
    if len(bernoulli) >= 2:
        issues.append(IdentifiabilityIssue(
            code="repeated_bernoulli",
            status="known_nonidentifiable",
            component_indices=bernoulli,
            description=(
                "Opposite logistic predictors with equal weights give "
                "Bernoulli(1/2) for every x, even in full-rank continuous "
                "designs. Different nonzero regression vectors give different "
                "two-atom representations. Intercept-only examples also "
                "exist. This is a failure of the unrestricted model, not a "
                "verdict on every restricted model or particular design."
            ),
        ))

    return IdentifiabilityAudit(family_names=names, issues=tuple(issues))
