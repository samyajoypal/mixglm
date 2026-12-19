"""Full Louis matrices versus numerical observed Hessians; no fitted models."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.simulations.validate_louis_derivatives import CASES
from experiments.revision.run_revision_audit import atomic_bytes, plain
from mixglm.families.base import FamilyParams
from mixglm.families.registry import FAMILIES, register_defaults as register_families
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec
from mixglm.inference.louis import (_build_index, _pack_theta, _unpack_theta,
                                    louis_observed_information)


def observed_hessian(function, theta, epsilon):
    """Central differences of the scalar observed log likelihood, not scores."""
    d = len(theta)
    h = epsilon * np.maximum(1, np.abs(theta))
    vectors = np.diag(h)
    result = np.empty((d, d))
    f0 = function(theta)
    for j in range(d):
        result[j, j] = (function(theta + vectors[j]) - 2 * f0 + function(theta - vectors[j])) / h[j] ** 2
        for k in range(j):
            value = (function(theta + vectors[j] + vectors[k]) - function(theta + vectors[j] - vectors[k])
                     - function(theta - vectors[j] + vectors[k]) + function(theta - vectors[j] - vectors[k])) / (4 * h[j] * h[k])
            result[j, k] = result[k, j] = value
    return result


def run(output):
    register_families()
    register_links()
    cases = {family: (link, extra) for family, link, _, _, extra in CASES}
    tuples = [(family, family) for family in cases] + [("poisson", "nb2"), ("gamma", "lognormal"), ("gaussian", "student_t")]
    rng = np.random.default_rng(20261116)
    settings = {"seed": 20261116, "n": 24, "p": 2, "interior_repetitions": 3,
                "finite_difference_steps": [1e-3, 3e-4, 1e-4], "relative_tolerance": 1e-3,
                "ridge": 0, "near_boundary": "weight .015; sigma .2, NB alpha .02, inflation .001, t df 1000, skew shape .001, beta precision 100 where applicable"}
    rows = []
    for families in tuples:
        for repetition in range(4):
            near = repetition == 3
            X = np.column_stack((np.ones(24), rng.uniform(-1, 1, 24)))
            offset = rng.normal(0, .05, 24)
            beta = rng.normal(0, .25, (2, 2))
            pi = np.array([.015, .985]) if near else rng.dirichlet([4, 4])
            extras = [{k: float(v + rng.uniform(-.3, .3)) for k, v in cases[family][1].items()} for family in families]
            if near:
                limits = {"log_sigma2": np.log(.2 ** 2), "log_sigma": np.log(.2), "log_scale": np.log(.2),
                          "log_alpha": np.log(.02), "logit_theta": np.log(.001 / .999),
                          "log_nu_m2": np.log(998), "shape": .001, "log_phi": np.log(100)}
                extras[0].update({k: limits[k] for k in extras[0] if k in limits})
            components = [ComponentSpec(FAMILIES.create(family), LINKS.create(cases[family][0])) for family in families]
            family = families[0]
            if family == "bernoulli":
                y = rng.binomial(1, .45, 24)
            elif family == "beta":
                y = rng.beta(2, 3, 24)
            elif family in ("poisson", "nb2", "zip", "zinb", "geometric"):
                y = rng.poisson(2, 24)
                y[:4] = 0
            elif family in ("gamma", "lognormal", "exponential", "inverse_gaussian"):
                y = rng.lognormal(0, .6, 24)
            else:
                y = rng.normal(0, 1, 24)
            index = _build_index(components, p=2)
            theta = _pack_theta(pi=pi, betas=beta, extras=extras, components=components, idx=index)
            def logparts(parameters):
                weights, coefficients, nuisance = _unpack_theta(parameters, components=components, idx=index)
                parts = [np.log(weights[k]) + comp.family.logpdf_or_logpmf(y,
                    FamilyParams(comp.link.inverse(X @ coefficients[k] + offset), nuisance[k])) for k, comp in enumerate(components)]
                return np.column_stack(parts)
            def likelihood(parameters):
                return float(np.sum(logsumexp(logparts(parameters), axis=1)))
            row = {"families": families, "repetition": repetition, "regime": "near_boundary" if near else "interior"}
            try:
                parts = logparts(theta)
                tau = np.exp(parts - logsumexp(parts, axis=1)[:, None])
                begin = time.perf_counter()
                information = louis_observed_information(y=y, X=X, components=components, pi=pi, betas=beta,
                    extras=extras, tau=tau, ridge=0, derivative_method="analytic", offset=offset)
                row["analytic_seconds"] = time.perf_counter() - begin
                row["derivative_sources"] = information.derivative_sources
                row["dimension"] = len(theta)
                row["steps"] = []
                for step in settings["finite_difference_steps"]:
                    begin = time.perf_counter()
                    numerical = -observed_hessian(likelihood, theta, step)
                    seconds = time.perf_counter() - begin
                    error = float(np.max(np.abs(information.info - numerical)))
                    relative = error / max(1, float(np.max(np.abs(numerical))))
                    row["steps"].append({"step": step, "seconds": seconds, "max_absolute_error": error,
                                         "relative_error": relative, "passed": bool(np.isfinite(relative) and relative <= settings["relative_tolerance"])})
                # A single favourable step is insufficient for the reported agreement check.
                row["passed"] = sum(s["passed"] for s in row["steps"]) >= 2
                row["status"] = "ok"
            except Exception as exc:
                row.update(status="failed", passed=False, error=str(exc))
            rows.append(row)
    result = {"settings": settings, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "new_fits": 0, "rows": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows),
              "qualification": "Algebraic/numerical identity check, not evidence of identifiability, positive-definite information, interval coverage, or universally faster computation. Gaussian/ZIP/beta homogeneous matrices may be singular."}
    atomic_bytes(output, (json.dumps(plain(result), indent=2, allow_nan=False) + "\n").encode(), immutable=True)
    print(json.dumps({"total": len(rows), "passed": result["passed"], "failures": [r for r in rows if not r["passed"]]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
