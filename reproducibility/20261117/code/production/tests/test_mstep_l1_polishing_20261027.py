"""Local coefficient regressions; --benchmark runs six small subproblems only."""

import json
import sys
import time
import unittest
from decimal import Decimal, localcontext
from unittest.mock import patch

import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import OptimizeResult

from mixglm.em import mstep
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.gamma import GammaFamily
from mixglm.families.inverse_gaussian import InverseGaussianFamily
from mixglm.families.lognormal import LogNormalFamily
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.poisson import PoissonFamily
from mixglm.families.skew_normal import SkewNormalFamily
from mixglm.families.student_t import StudentTFamily
from mixglm.families.zip import ZIPoissonFamily
from mixglm.families.zinb import ZINB2Family
from mixglm.inference.analytic_blocks import _skew_normal_mills, component_derivatives
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.optim.finite_diff import finite_diff_grad
from mixglm.optim.proximal import ProxGradResult
from mixglm.penalties.elastic_net import ElasticNetPenalty
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.weighted_lasso import WeightedLassoPenalty


def objective(options, beta):
    comp = options["comp"]
    offset = options.get("offset", np.zeros(len(options["y"])))
    return comp.family.component_nll(
        options["y"], comp.link.inverse(options["X"] @ beta + offset),
        options["extra_k"], options["tau_k"]
    ) + comp.penalty.value(beta[1:])


def kkt(options, beta):
    g = mstep._analytic_coefficient_gradient(
        X=options["X"], y=options["y"], weights=options["tau_k"],
        comp=options["comp"], beta=beta, extra=options["extra_k"],
        offset=options.get("offset", np.zeros(len(options["y"]))))
    return mstep._coefficient_kkt(beta, g, options["comp"]) / len(options["y"])


def representative_problem(kind):
    rng = np.random.default_rng(20261027)
    n, p = 320, 12
    z = rng.normal(size=(n, p))
    z[:, 1:] += 0.7 * z[:, :1]
    scales = np.geomspace(0.03, 30.0, p)
    X = np.column_stack((np.ones(n), z * scales))
    offset = rng.normal(scale=0.15, size=n)
    eta = 0.4 + 0.7 * z[:, 0] - 0.4 * z[:, 3] + offset
    if kind == "gaussian":
        family, link, extra = GaussianFamily(), IdentityLink(), {"log_sigma2": 0.0}
        y = eta + rng.normal(size=n)
        penalty = ElasticNetPenalty(1.2, l1_ratio=0.6)
    elif kind == "poisson":
        family, link, extra = PoissonFamily(), LogLink(), {}
        y = rng.poisson(np.exp(eta)).astype(float)
        penalty = LassoPenalty(1.2)
    else:
        family, link = NegativeBinomial2Family(), LogLink()
        extra = {"log_alpha": np.log(0.6)}
        y = rng.negative_binomial(1 / 0.6, 1 / (1 + 0.6 * np.exp(eta))).astype(float)
        penalty = WeightedLassoPenalty(1.2, tuple(scales))
    tau = rng.uniform(0.05, 0.95, size=n)
    tau[::13] = 0.0
    beta0 = rng.normal(scale=0.2, size=p + 1) / np.r_[1.0, scales]
    return dict(X=X, y=y, tau_k=tau, comp=ComponentSpec(family, link, penalty),
                beta0=beta0, extra_k=extra, offset=offset, max_iter=200, tol=1e-6)


class SplitObjectiveTests(unittest.TestCase):
    def test_split_objective_and_gradient_all_audited_families(self):
        rng = np.random.default_rng(17)
        X = np.column_stack((np.ones(9), rng.normal(size=(9, 4))))
        X[:, 1:] *= [0.2, 3.0, 2.0, 0.5]
        real = rng.normal(size=9)
        positive = np.exp(real)
        counts = np.array([0, 0, 1, 3, 2, 8, 1, 0, 2], dtype=float)
        cases = [
            (GaussianFamily(), IdentityLink(), real, {"log_sigma2": 0.3}),
            (StudentTFamily(), IdentityLink(), real, {"log_sigma": 0.2, "log_nu_m2": 1.4}),
            (SkewNormalFamily(), IdentityLink(), real, {"log_scale": 0.1, "shape": -0.7}),
            (LogNormalFamily(), IdentityLink(), positive, {"log_sigma": 0.2}),
            (GammaFamily(), LogLink(), positive, {"log_shape": 0.3}),
            (InverseGaussianFamily(), LogLink(), positive, {"log_lambda": 0.3}),
            (PoissonFamily(), LogLink(), counts, {}),
            (NegativeBinomial2Family(), LogLink(), counts, {"log_alpha": -0.4}),
            (ZIPoissonFamily(), LogLink(), counts, {"logit_theta": -0.8}),
            (ZINB2Family(), LogLink(), counts, {"log_alpha": -0.4, "logit_theta": -0.8}),
        ]
        mask = np.array([True, True, False, True, True])
        scale = np.sqrt(np.mean(X[:, mask] ** 2, axis=0))
        penalties = (LassoPenalty(0.8), ElasticNetPenalty(0.8, l1_ratio=0.35),
                     WeightedLassoPenalty(0.8, (0.5, 4.0, 1.5, 2.0)))
        for family, link, y, extra in cases:
            for penalty in penalties:
                options = dict(X=X, y=y, tau_k=np.linspace(0, 1, 9),
                               comp=ComponentSpec(family, link, penalty, coef_mask=mask),
                               beta0=np.array([0.1, -0.2, 7.0, 0.1, 0.0]),
                               extra_k=extra, offset=np.linspace(-0.2, 0.2, 9), max_iter=1)

                def audit(fun, x0, **kwargs):
                    self.assertEqual(kwargs["method"], "L-BFGS-B")
                    self.assertTrue(kwargs["jac"])
                    self.assertEqual(kwargs["bounds"], [(None, None)] + [(0.0, None)] * 6)
                    start = options["beta0"].copy()
                    start[~mask] = 0.0
                    self.assertAlmostEqual(fun(x0)[0], objective(options, start) / len(y))
                    z = np.abs(x0) + 0.2
                    value, jac = fun(z)
                    fd = finite_diff_grad(lambda v: fun(v)[0], z)
                    np.testing.assert_allclose(jac, fd, rtol=2e-6, atol=3e-7)
                    beta = np.zeros(5)
                    beta[mask] = np.r_[z[0], z[1:4] - z[4:]] / scale
                    l1 = np.full(4, penalty.lam)
                    if type(penalty) is WeightedLassoPenalty:
                        l1 *= penalty.weights
                    elif type(penalty) is ElasticNetPenalty:
                        l1 *= penalty.l1_ratio
                    overlap = 2 * np.dot(l1[mask[1:]] / scale[1:], np.minimum(z[1:4], z[4:]))
                    self.assertAlmostEqual(value, (objective(options, beta) + overlap) / len(y))
                    raise NotImplementedError("audit only; exercise prox fallback")

                with self.subTest(family=family.name, penalty=penalty.name), patch.object(
                    mstep, "minimize", side_effect=audit
                ) as solver:
                    result = mstep.optimize_beta(**options)
                    self.assertEqual(solver.call_count, 1)
                    self.assertEqual(result[2], 0.0)
                    self.assertEqual(options["beta0"][2], 7.0)


class SupportAndConvergenceTests(unittest.TestCase):
    def test_exact_l1_support_boundary(self):
        X = hadamard(8)[:, :2].astype(float)
        for penalty in (LassoPenalty(2.0), WeightedLassoPenalty(1.0, (2.0,)),
                        ElasticNetPenalty(4.0, l1_ratio=0.5)):
            l2 = 2.0 if type(penalty) is ElasticNetPenalty else 0.0
            for delta in (-1e-4, 0.0, 1e-4):
                for sign in (-1.0, 1.0):
                    options = dict(X=X, y=sign * (0.25 + delta) * X[:, 1],
                                   tau_k=np.ones(8), beta0=np.zeros(2),
                                   comp=ComponentSpec(GaussianFamily(), IdentityLink(), penalty),
                                   extra_k={"log_sigma2": 0.0}, tol=1e-9)
                    info = {}
                    with self.subTest(penalty=penalty.name, delta=delta, sign=sign):
                        beta = mstep.optimize_beta(**options, diagnostics=info)
                        if delta <= 0.0:
                            self.assertEqual(beta[1], 0.0)
                        else:
                            self.assertGreater(sign * beta[1], 0.0)
                            self.assertAlmostEqual(beta[1], sign * 8 * delta / (8 + l2), places=10)
                        self.assertTrue(info["converged"])
                        self.assertLessEqual(kkt(options, beta), options["tol"])

    def test_orthogonal_support_threshold_mask_and_unpenalized_intercept(self):
        X = hadamard(8)[:, :5].astype(float)
        penalties = (LassoPenalty(1.0), ElasticNetPenalty(2.0, l1_ratio=0.5),
                     WeightedLassoPenalty(1.0, (1.0, 2.0, 0.5, 3.0)))
        for penalty in penalties:
            l1 = np.ones(4)
            l2 = 0.0
            if type(penalty) is WeightedLassoPenalty:
                l1 *= penalty.weights
            elif type(penalty) is ElasticNetPenalty:
                l2 = 1.0
            truth = np.r_[2.0, l1[0] / 4 + 0.2, l1[1] / 4 - 0.1,
                          -l1[2] / 4 - 0.3, 5.0]
            offset = np.linspace(-0.2, 0.2, 8)
            options = dict(X=X, y=X @ truth + offset, tau_k=np.full(8, 0.5),
                           comp=ComponentSpec(GaussianFamily(), IdentityLink(), penalty,
                                              coef_mask=(True, True, True, True, False)),
                           beta0=np.array([-1.0, -0.1, 0.4, 0.1, 7.0]),
                           extra_k={"log_sigma2": 0.0}, offset=offset, tol=1e-7)
            info = {}
            with self.subTest(penalty=penalty.name), patch.object(
                mstep, "prox_grad", side_effect=AssertionError("unexpected prox fallback")
            ), patch.object(mstep, "finite_diff_grad", side_effect=AssertionError("FD called")):
                result = mstep.optimize_beta(**options, diagnostics=info)
                expected = np.r_[2.0, 0.8 / (4 + l2), 0.0, -1.2 / (4 + l2), 0.0]
                np.testing.assert_allclose(result, expected, atol=3e-7, rtol=0)
                np.testing.assert_array_equal(result[[2, 4]], [0.0, 0.0])
                self.assertTrue(info["converged"])
                self.assertLessEqual(kkt(options, result), options["tol"])

    def test_small_nonzero_coefficient_is_not_thresholded_to_zero(self):
        X = hadamard(8)[:, :2].astype(float)
        X[:, 1] *= 1e9
        options = dict(X=X, y=X[:, 1] * 2e-13, tau_k=np.ones(8),
                       comp=ComponentSpec(GaussianFamily(), IdentityLink(), LassoPenalty(1e5)),
                       beta0=np.zeros(2), extra_k={"log_sigma2": 0.0})
        info = {}
        result = mstep.optimize_beta(**options, diagnostics=info)
        self.assertGreater(result[1], 0.0)
        self.assertLess(result[1], 1e-12)
        np.testing.assert_allclose(result[1], 1.875e-13, rtol=1e-12, atol=0)
        self.assertTrue(info["converged"])
        self.assertLessEqual(kkt(options, result), 1e-6)

    def test_zero_mass_and_zero_design_columns_reach_exact_zero(self):
        options = dict(X=np.column_stack((np.ones(8), np.zeros((8, 2)))),
                       y=np.zeros(8), tau_k=np.zeros(8),
                       comp=ComponentSpec(GaussianFamily(), IdentityLink(),
                                          WeightedLassoPenalty(0.7, (1.0, 3.0))),
                       beta0=np.array([3.0, 1.0, -2.0]), extra_k={"log_sigma2": 0.0})
        info = {}
        result = mstep.optimize_beta(**options, diagnostics=info)
        np.testing.assert_array_equal(result, [3.0, 0.0, 0.0])
        self.assertTrue(info["converged"])

    def test_zero_lambda_and_masked_slopes_stay_unsplit(self):
        for penalty, mask in ((LassoPenalty(0), None),
                              (WeightedLassoPenalty(0, (2.0,)), None),
                              (ElasticNetPenalty(0.5, l1_ratio=0.0), None),
                              (LassoPenalty(3), (True, False))):
            with self.subTest(penalty=penalty, mask=mask), patch.object(
                mstep, "minimize", wraps=mstep.minimize
            ) as solver:
                result = mstep.optimize_beta(
                    X=hadamard(8)[:, :2], y=np.full(8, 2.0), tau_k=np.ones(8),
                    comp=ComponentSpec(GaussianFamily(), IdentityLink(), penalty, coef_mask=mask),
                    beta0=np.zeros(2), extra_k={"log_sigma2": 0.0})
                self.assertEqual(solver.call_args.kwargs["bounds"],
                                 [(None, None)] * (1 if mask else 2))
                np.testing.assert_allclose(result, [2.0, 0.0], atol=1e-6)

    def test_representative_weighted_subproblems_converge_without_fd_or_prox(self):
        for kind in ("gaussian", "poisson", "nb2"):
            options = representative_problem(kind)
            info = {}
            with self.subTest(kind=kind), patch.object(
                mstep, "finite_diff_grad", side_effect=AssertionError("FD called")
            ), patch.object(mstep, "prox_grad", side_effect=AssertionError("prox called")):
                result = mstep.optimize_beta(**options, diagnostics=info)
                self.assertLessEqual(objective(options, result), objective(options, options["beta0"]))
                self.assertLessEqual(kkt(options, result), options["tol"])
                self.assertTrue(info["converged"])
                self.assertFalse(info["rejected"])
                self.assertEqual(info["solver"], "lbfgsb_split")
                again = mstep.optimize_beta(**dict(options, beta0=result), diagnostics=info)
                np.testing.assert_array_equal(again, result)
                self.assertEqual(info["solver"], "initial_kkt")


class BoundedSafeguardTests(unittest.TestCase):
    def options(self):
        X = hadamard(8)[:, :2].astype(float)
        return dict(X=X, y=2.0 + 0.5 * X[:, 1], tau_k=np.ones(8),
                    comp=ComponentSpec(GaussianFamily(), IdentityLink(), LassoPenalty(1.0)),
                    beta0=np.zeros(2), extra_k={"log_sigma2": 0.0}, max_iter=3)

    def test_bad_solver_results_fall_back_without_false_success(self):
        options = dict(self.options(), max_iter=4)
        for x, fun, status in (([np.nan, 0, 0], 0.0, 0), ([100, 1, 0], 0.0, 0),
                               ([0, -1, 0], 0.0, 0), ([0, 0, 0], np.nan, 0),
                               ([0, 0, 0], 0.0, 0), ([0, 0, 0], 0.0, 2)):
            result = OptimizeResult(x=np.array(x, dtype=float), fun=fun, jac=np.zeros(3),
                                    nit=1, status=status, success=True)
            info = {}

            def failed_prox(**kwargs):
                np.testing.assert_array_equal(kwargs["x0"], options["beta0"])
                return ProxGradResult(kwargs["x0"], 1, False,
                                      objective(options, kwargs["x0"]), 1e-2, "line_search_failed")

            with self.subTest(x=x, fun=fun, status=status), patch.object(
                mstep, "minimize", return_value=result
            ) as solver, patch.object(mstep, "prox_grad", side_effect=failed_prox) as fallback:
                beta = mstep.optimize_beta(**options, diagnostics=info)
                np.testing.assert_array_equal(beta, options["beta0"])
                self.assertLessEqual(solver.call_count, 3)
                fallback.assert_called_once()
                self.assertFalse(info["converged"])
                self.assertTrue(info["rejected"])

    def test_scaled_projected_convergence_cannot_replace_raw_kkt(self):
        options = dict(self.options(), max_iter=4)
        options["X"][:, 1] *= 1e8
        candidate = OptimizeResult(x=np.zeros(3), fun=0.0, jac=np.zeros(3),
                                   nit=1, status=0, success=True)
        with patch.object(mstep, "minimize", return_value=candidate), patch.object(
            mstep, "prox_grad", wraps=mstep.prox_grad
        ) as fallback:
            info = {}
            beta = mstep.optimize_beta(**options, diagnostics=info)
            fallback.assert_called_once()
            if info["converged"]:
                self.assertLessEqual(kkt(options, beta), 1e-6)

    def test_failure_falls_back_from_last_monotone_candidate(self):
        options = dict(self.options(), max_iter=200)
        better = OptimizeResult(x=np.array([1.0, 0.1, 0.0]), fun=0.0,
                                jac=np.zeros(3), nit=1, status=0, success=True)
        worse = OptimizeResult(x=np.array([100.0, 0.0, 0.0]), fun=0.0,
                               jac=np.zeros(3), nit=1, status=0, success=True)
        with patch.object(mstep, "minimize", side_effect=[better, worse]), patch.object(
            mstep, "prox_grad", wraps=mstep.prox_grad
        ) as fallback:
            info = {}
            beta = mstep.optimize_beta(**options, diagnostics=info)
            np.testing.assert_array_equal(fallback.call_args.kwargs["x0"], [1.0, 0.1])
            self.assertLessEqual(objective(options, beta), objective(options, np.array([1.0, 0.1])))
            self.assertTrue(info["converged"])
            self.assertLessEqual(kkt(options, beta), 1e-6)

    def test_clipped_positive_l1_problem_uses_finite_difference_prox(self):
        options = self.options()
        options.update(y=np.ones(8), beta0=np.array([-700.0, 0.0]), max_iter=1,
                       comp=ComponentSpec(PoissonFamily(), LogLink(), LassoPenalty(1.0)),
                       extra_k={})
        with patch.object(mstep, "minimize", side_effect=AssertionError("clipped bounded solve")), patch.object(
            mstep, "finite_diff_grad", wraps=mstep.finite_diff_grad
        ) as fd:
            info = {}
            beta = mstep.optimize_beta(**options, diagnostics=info)
            self.assertGreater(fd.call_count, 0)
            self.assertEqual(info["solver"], "prox_grad")
            self.assertLessEqual(objective(options, beta), objective(options, options["beta0"]))

    def test_unsupported_family_or_penalty_retains_prox(self):
        class UnauditedGaussian(GaussianFamily):
            pass

        class UnauditedLasso(LassoPenalty):
            pass

        for family, penalty in ((UnauditedGaussian(), LassoPenalty(1.0)),
                                (GaussianFamily(), UnauditedLasso(1.0))):
            options = self.options()
            options["comp"] = ComponentSpec(family, IdentityLink(), penalty)
            with self.subTest(family=family, penalty=penalty), patch.object(
                mstep, "minimize", side_effect=AssertionError("unaudited bounded solve")
            ), patch.object(mstep, "prox_grad", wraps=mstep.prox_grad) as fallback:
                result = mstep.optimize_beta(**options)
                fallback.assert_called_once()
                self.assertLessEqual(objective(options, result), objective(options, options["beta0"]))

    def test_invalid_initial_value_is_not_success(self):
        options = self.options()
        with patch.object(GaussianFamily, "component_nll", return_value=np.nan):
            info = {}
            beta = mstep.optimize_beta(**options, diagnostics=info)
            np.testing.assert_array_equal(beta, options["beta0"])
            self.assertFalse(info["converged"])
            self.assertTrue(info["rejected"])


class SharedIterationBudgetTests(unittest.TestCase):
    def setUp(self):
        X = hadamard(8)[:, :2].astype(float)
        self.options = dict(X=X, y=2.0 + 0.5 * X[:, 1], tau_k=np.ones(8),
                            comp=ComponentSpec(GaussianFamily(), IdentityLink(), LassoPenalty(1.0)),
                            beta0=np.zeros(2), extra_k={"log_sigma2": 0.0}, max_iter=3)

    def result(self, x=(1.0, 0.1, 0.0), nit=3, status=1):
        return OptimizeResult(x=np.array(x), fun=0.0, jac=np.zeros(len(x)),
                              nit=nit, status=status, success=status == 0)

    def test_exhaustion_returns_best_iterate_without_prox_or_certificate(self):
        for penalty in (LassoPenalty(1.0), NoPenalty()):
            options = dict(self.options, comp=ComponentSpec(GaussianFamily(), IdentityLink(), penalty))
            split = type(penalty) is LassoPenalty
            candidate = self.result(x=(1.0, 0.1, 0.0) if split else (1.0, 0.1))
            with self.subTest(penalty=penalty.name), patch.object(
                mstep, "minimize", return_value=candidate
            ) as solver, patch.object(mstep, "prox_grad", side_effect=AssertionError("budget exhausted")):
                info = {}
                beta = mstep.optimize_beta(**options, diagnostics=info)
                solver.assert_called_once()
                np.testing.assert_array_equal(beta, [1.0, 0.1])
                self.assertLess(objective(options, beta), objective(options, options["beta0"]))
                self.assertGreater(kkt(options, beta), 1e-6)
                self.assertEqual(info["status"], "max_iter")
                self.assertFalse(info["converged"])
                self.assertFalse(info["rejected"])

    def test_last_iteration_can_converge_only_with_original_kkt(self):
        with patch.object(mstep, "minimize", return_value=self.result(x=(2.0, 0.375, 0.0))), patch.object(
            mstep, "prox_grad", side_effect=AssertionError("budget exhausted")
        ):
            info = {}
            beta = mstep.optimize_beta(**self.options, diagnostics=info)
            self.assertTrue(info["converged"])
            self.assertFalse(info["rejected"])
            self.assertLessEqual(kkt(self.options, beta), 1e-6)

    def test_failed_or_invalid_exhausted_solve_never_marks_success(self):
        for candidate in (self.result(x=(np.nan, 0.0, 0.0), status=0),
                          self.result(x=(100.0, 0.0, 0.0), status=0),
                          self.result(x=(2.0, 0.375, 0.0), status=2)):
            with self.subTest(x=candidate.x, status=candidate.status), patch.object(
                mstep, "minimize", return_value=candidate
            ), patch.object(mstep, "prox_grad", side_effect=AssertionError("budget exhausted")):
                info = {}
                beta = mstep.optimize_beta(**self.options, diagnostics=info)
                self.assertLessEqual(objective(self.options, beta), objective(self.options, self.options["beta0"]))
                self.assertFalse(info["converged"])
                self.assertTrue(info["rejected"])
                self.assertEqual(info["status"], "solver_failed")

    def test_restarts_share_budget(self):
        candidates = [self.result(nit=nit, status=0) for nit in (2, 1, 2)]
        with patch.object(mstep, "minimize", side_effect=candidates) as solver, patch.object(
            mstep, "prox_grad", side_effect=AssertionError("budget exhausted")
        ):
            info = {}
            beta = mstep.optimize_beta(**dict(self.options, max_iter=5), diagnostics=info)
            self.assertEqual([call.kwargs["options"]["maxiter"] for call in solver.call_args_list], [5, 3, 2])
            np.testing.assert_array_equal(beta, [1.0, 0.1])
            self.assertFalse(info["converged"])
            self.assertEqual(info["status"], "max_iter")

    def test_callbacks_are_not_double_counted_when_prox_gets_remainder(self):
        def failed_solve(fun, x0, callback, **kwargs):
            callback(x0)
            callback(x0)
            return self.result(nit=2, status=2)

        with patch.object(mstep, "minimize", side_effect=failed_solve), patch.object(
            mstep, "prox_grad", wraps=mstep.prox_grad
        ) as fallback:
            beta = mstep.optimize_beta(**dict(self.options, max_iter=7))
            fallback.assert_called_once()
            self.assertEqual(fallback.call_args.kwargs["max_iter"], 5)
            np.testing.assert_array_equal(fallback.call_args.kwargs["x0"], [1.0, 0.1])
            self.assertLessEqual(objective(self.options, beta), objective(self.options, np.array([1.0, 0.1])))

    def test_rejected_candidate_iterations_are_still_charged(self):
        with patch.object(mstep, "minimize", return_value=self.result(x=(100.0, 0.0, 0.0), nit=2)), patch.object(
            mstep, "prox_grad", wraps=mstep.prox_grad
        ) as fallback:
            mstep.optimize_beta(**dict(self.options, max_iter=5))
            self.assertEqual(fallback.call_args.kwargs["max_iter"], 3)
            np.testing.assert_array_equal(fallback.call_args.kwargs["x0"], self.options["beta0"])

    def test_exception_after_iterations_keeps_spent_budget(self):
        def failed_solve(fun, x0, callback, **kwargs):
            callback(x0)
            callback(x0)
            raise FloatingPointError("mid-solve failure")

        with patch.object(mstep, "minimize", side_effect=failed_solve), patch.object(
            mstep, "prox_grad", wraps=mstep.prox_grad
        ) as fallback:
            mstep.optimize_beta(**dict(self.options, max_iter=5))
            self.assertEqual(fallback.call_args.kwargs["max_iter"], 3)
            np.testing.assert_array_equal(fallback.call_args.kwargs["x0"], self.options["beta0"])


class SkewNormalTailScoreTests(unittest.TestCase):
    # 80-digit Decimal evaluations of Laplace's continued fraction, 512 levels.
    # Entries are a, lambda(-a), lambda'(-a), independent of binary64 erfcx.
    mills_fixtures = (
        (8, "8.121368112236112680653520238905514653861519573254929",
         "-0.985675116556659089824264464309010981258700232217578"),
        (16, "16.062020989654506054358803307854974676089908837214334",
         "-0.996182437629821216764872584891197603901996166199826"),
        (80, "80.012496096798234468157414773962260736794370954518516",
         "-0.999843896293948298319568179389911185360693058582138"),
        (10000, "10000.000099999998000000099999992600000705999918380011041",
         "-0.999999990000000599999950000005179999364600089781986"),
        (100000000, "100000000.000000009999999999999998000000000000001",
         "-0.999999999999999900000000000000059999999999999950000"),
    )

    def test_shared_mills_and_derivative_match_high_precision_fixtures(self):
        t = -np.array([row[0] for row in self.mills_fixtures], dtype=float)
        lam, prime = _skew_normal_mills(t, derivative=True)
        np.testing.assert_allclose(lam, [float(row[1]) for row in self.mills_fixtures],
                                   rtol=5e-16, atol=0)
        np.testing.assert_allclose(prime, [float(row[2]) for row in self.mills_fixtures],
                                   rtol=0, atol=5e-16)
        np.testing.assert_array_equal(lam, _skew_normal_mills(t))
        for value in (np.nextafter(-8.0, -np.inf), -8.0, np.nextafter(-8.0, np.inf)):
            _, derivative = _skew_normal_mills(value, derivative=True)
            self.assertLess(abs(float(derivative) - float(self.mills_fixtures[0][2])), 2e-14)

    def test_scalar_blocks_match_vectorized_scores_at_extreme_shapes(self):
        family = SkewNormalFamily()
        eta = np.array([2.0, -1.0, 0.5])
        for shape in (-1e8, 1e8):
            extra = {"log_scale": 0.0, "shape": shape}
            y = eta + np.array([-1.0, 0.0, 1.0])
            score, nuisance = mstep._analytic_scores(y=y, eta=eta,
                comp=ComponentSpec(family, IdentityLink()), extra=extra)
            blocks = [component_derivatives(y=float(yi), eta=float(ei), family=family,
                                            link=IdentityLink(), extra=extra)
                      for yi, ei in zip(y, eta)]
            np.testing.assert_allclose([b.score_eta for b in blocks], score, rtol=2e-15)
            np.testing.assert_allclose([b.score_extra for b in blocks], nuisance, rtol=2e-15)
            self.assertTrue(all(b.analytic for b in blocks))

    def test_full_tail_hessians_match_high_precision_fixtures(self):
        for a, lam_string, prime_string in self.mills_fixtures:
            for sign in (-1, 1):
                with localcontext() as context:
                    context.prec = 70
                    shape, z = Decimal(sign * a), Decimal(-sign)
                    lam, prime = Decimal(lam_string), Decimal(prime_string)
                    lz = -z + shape * lam
                    lzz = -1 + shape * shape * prime
                    cross = lam + shape * z * prime
                    expected = np.array([
                        [lzz, lz + z * lzz, -cross],
                        [lz + z * lzz, z * lz + z * z * lzz, -z * cross],
                        [-cross, -z * cross, z * z * prime],
                    ], dtype=float)
                block = component_derivatives(y=float(2 - sign), eta=2.0,
                    family=SkewNormalFamily(), link=IdentityLink(),
                    extra={"log_scale": 0.0, "shape": float(sign * a)})
                actual = np.empty((3, 3))
                actual[0, 0] = block.hess_eta_eta
                actual[0, 1:] = block.hess_eta_extra
                actual[1:, 0] = block.hess_eta_extra
                actual[1:, 1:] = block.hess_extra_extra
                with self.subTest(shape=sign * a):
                    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-15)

    def test_moderate_hessians_match_finite_differences_of_scores(self):
        family = SkewNormalFamily()
        comp = ComponentSpec(family, IdentityLink())

        def scores(q):
            score, nuisance = mstep._analytic_scores(y=np.array([1.0]), eta=np.array([q[0]]),
                comp=comp, extra={"log_scale": q[1], "shape": q[2]})
            return np.r_[score, nuisance[0]]

        for shape in (-2.0, 0.0, 0.7):
            q = np.array([0.3, 0.2, shape])
            block = component_derivatives(y=1.0, eta=q[0], family=family, link=IdentityLink(),
                                         extra={"log_scale": q[1], "shape": q[2]})
            actual = np.empty((3, 3))
            actual[0, 0] = block.hess_eta_eta
            actual[0, 1:] = actual[1:, 0] = block.hess_eta_extra
            actual[1:, 1:] = block.hess_extra_extra
            h = 1e-5
            expected = np.column_stack([(scores(q + h * e) - scores(q - h * e)) / (2 * h)
                                        for e in np.eye(3)])
            with self.subTest(shape=shape):
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=2e-9)

    def test_extreme_negative_tail_matches_mills_limit_and_density_gradient(self):
        for sign in (-1.0, 1.0):
            family = SkewNormalFamily()
            extra = {"log_scale": 0.0, "shape": sign * 1e8}
            comp = ComponentSpec(family, IdentityLink())
            eta, y = np.array([2.0]), np.array([2.0 - sign])
            with self.subTest(shape=extra["shape"]):
                score, nuisance = mstep._analytic_scores(y=y, eta=eta, comp=comp, extra=extra)
                # phi(-a)/Phi(-a) = a + 1/a + O(a^-3); the correction
                # at a=1e8 is below the relative accuracy asserted here.
                np.testing.assert_allclose(score, [-sign * 1e16], rtol=5e-16)
                np.testing.assert_allclose(nuisance, [[1e16, -sign * 1e8]], rtol=5e-16)
                h = 1e-4
                fd = (family.loglik_component(y, eta + h, extra)
                      - family.loglik_component(y, eta - h, extra)) / (2 * h)
                np.testing.assert_allclose(score, fd, rtol=1e-9)
                for j, name in enumerate(family.extra_param_names):
                    h = 1e-5 if name == "log_scale" else 1e3
                    plus, minus = dict(extra), dict(extra)
                    plus[name] += h
                    minus[name] -= h
                    fd = (family.loglik_component(y, eta, plus)
                          - family.loglik_component(y, eta, minus)) / (2 * h)
                    np.testing.assert_allclose(nuisance[:, j], fd, rtol=1e-9)

    def test_both_tail_branches_and_zero_are_finite_without_overflow(self):
        y = np.array([-1.0, 0.0, 1.0])
        extra = {"log_scale": 0.0, "shape": 1e8}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            score, nuisance = mstep._analytic_scores(y=y, eta=np.zeros(3),
                comp=ComponentSpec(SkewNormalFamily(), IdentityLink()), extra=extra)
        np.testing.assert_allclose(score, [-1e16, -1e8 * np.sqrt(2 / np.pi), 1.0], rtol=5e-16)
        np.testing.assert_allclose(nuisance, [[1e16, -1e8], [-1.0, 0.0], [0.0, 0.0]], rtol=5e-16)

    def test_weighted_extreme_tail_gradient_retains_zero_mass_rows(self):
        X = np.array([[1.0, 1.0], [1.0, -2.0], [1.0, 0.0]])
        y = np.array([1.0, 1.0, 3.0])
        beta = np.array([2.0, 0.0])
        weights = np.array([0.25, 0.0, 0.5])
        extra = {"log_scale": 0.0, "shape": 1e8}
        comp = ComponentSpec(SkewNormalFamily(), IdentityLink())
        gradient = mstep._analytic_coefficient_gradient(X=X, y=y, weights=weights,
            comp=comp, beta=beta, extra=extra, offset=np.zeros(3))
        np.testing.assert_allclose(gradient, [2.5e15 - 0.5, 2.5e15], rtol=5e-16)


def benchmark():
    """Fixed responsibilities, same 200-iteration/tolerance budgets; no EM fits."""
    rows = []
    for kind in ("gaussian", "poisson", "nb2"):
        options = representative_problem(kind)
        for solver in ("split", "prox"):
            info = {}
            with patch.object(mstep, "_analytic_coefficient_gradient",
                              wraps=mstep._analytic_coefficient_gradient) as gradient:
                start = time.perf_counter()
                if solver == "prox":
                    with patch.object(mstep, "minimize", side_effect=NotImplementedError):
                        beta = mstep.optimize_beta(**options, diagnostics=info)
                else:
                    beta = mstep.optimize_beta(**options, diagnostics=info)
                elapsed = time.perf_counter() - start
                calls = gradient.call_count
            rows.append(dict(family=kind, method=solver, seconds=elapsed, gradient_calls=calls,
                             objective=objective(options, beta), kkt=kkt(options, beta), **info))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
