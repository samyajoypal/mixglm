import unittest
from unittest.mock import patch

import numpy as np

from mixglm.em import mstep, pem
from mixglm.em.init import init_parameters, init_tau_quantile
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
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.optim.finite_diff import finite_diff_grad
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.ridge import RidgePenalty


class ExtendedScoresTests(unittest.TestCase):
    def cases(self):
        counts = np.array([0, 0, 1, 3, 2, 8], dtype=float)
        real = np.array([-1.8, -0.3, 0.2, 0.7, 2.0, 1.1])
        positive = np.exp(0.4 * real)
        return [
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

    def test_weighted_beta_and_nuisance_scores_match_implemented_objective(self):
        X = np.column_stack([np.ones(6), np.linspace(-0.8, 0.9, 6)])
        beta = np.array([0.2, -0.1])
        offset = np.linspace(-0.1, 0.15, 6)
        weights = np.array([0.2, 0.0, 0.4, 0.9, 0.1, 1.0])
        for family, link, y, extra in self.cases():
            with self.subTest(family=family.name):
                comp = ComponentSpec(family, link)
                options = dict(X=X, y=y, weights=weights, comp=comp, beta=beta,
                               extra=extra, offset=offset)
                actual = mstep._analytic_coefficient_gradient(**options)
                expected = finite_diff_grad(lambda b: family.component_nll(
                    y, link.inverse(X @ b + offset), extra, weights), beta)
                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-7)
                names = family.extra_param_names
                x0 = np.array([extra[name] for name in names])
                actual = mstep._analytic_extra_gradient(**options)
                expected = finite_diff_grad(lambda x: family.component_nll(
                    y, link.inverse(X @ beta + offset), dict(zip(names, x)), weights), x0)
                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-7)

    def test_all_audited_families_have_complete_not_necessarily_passed_diagnostics(self):
        for family, link, y, extra in self.cases():
            with self.subTest(family=family.name):
                diag = pem.first_order_diagnostics(
                    X=np.ones((6, 1)), y=y, components=[ComponentSpec(family, link)],
                    pi=[1.0], betas=[np.array([0.2])], extras=[extra])
                self.assertEqual(diag["stationarity_complete"], [1.0])
                self.assertEqual(diag["stationarity_passed"], [0.0])

    def test_nuisance_solver_passes_analytic_jacobian_and_retains_gem(self):
        for family, link, y, extra in self.cases():
            if not extra:
                continue
            comp = ComponentSpec(family, link)
            X, beta = np.ones((6, 1)), np.array([0.1])
            old = family.component_nll(y, link.inverse(X @ beta), extra, np.ones(6))
            with self.subTest(family=family.name), patch.object(
                mstep, "minimize", wraps=mstep.minimize
            ) as solver:
                new = mstep.optimize_extra(X=X, y=y, tau_k=np.ones(6), comp=comp,
                                          beta_k=beta, extra0=extra, max_iter=20)
                self.assertTrue(callable(solver.call_args.kwargs["jac"]))
                self.assertLessEqual(family.component_nll(
                    y, link.inverse(X @ beta), new, np.ones(6)), old)

    def test_extra_domain_guards_refuse_floors(self):
        cases = [
            (ZIPoissonFamily(), LogLink(), [0, 1], -700.0, {"logit_theta": -40.0}),
            (ZINB2Family(), LogLink(), [0, 1], 700.0, {"log_alpha": 0.0, "logit_theta": 40.0}),
            (GammaFamily(), LogLink(), [1, 2], -30.0, {"log_shape": 0.0}),
            (InverseGaussianFamily(), LogLink(), [1, 2], -30.0, {"log_lambda": 0.0}),
            (LogNormalFamily(), IdentityLink(), [1, 2], 0.0, {"log_sigma": -30.0}),
            (SkewNormalFamily(), IdentityLink(), [-1, 2], 0.0, {"log_scale": -30.0, "shape": 0.0}),
        ]
        for family, link, y, beta, extra in cases:
            with self.subTest(family=family.name), self.assertRaisesRegex(
                NotImplementedError, "clipped_domain"
            ):
                mstep._analytic_extra_gradient(
                    X=np.ones((2, 1)), y=np.array(y), weights=np.ones(2),
                    comp=ComponentSpec(family, link), beta=np.array([beta]),
                    extra=extra, offset=np.zeros(2))


class TinyCountIntegrationTests(unittest.TestCase):
    def test_zero_inflation_boundary_is_reported_without_artificial_clipping(self):
        for family, extra in ((ZIPoissonFamily(), {}),
                              (ZINB2Family(), {"log_alpha": -20.0})):
            for logit in (-40.0, 40.0):
                with self.subTest(family=family.name, logit=logit):
                    diag = pem.first_order_diagnostics(
                        y=np.array([0, 1]), X=np.ones((2, 1)),
                        components=[ComponentSpec(family, LogLink())], pi=[1.0],
                        betas=[np.array([-30.0])], extras=[dict(extra, logit_theta=logit)])
                    self.assertEqual(diag["stationarity_complete"], [1.0])
                    self.assertEqual(diag["stationarity_inflation_boundary"], [1.0])

    def test_tiny_means_have_correct_nonzero_scores_without_fd(self):
        y = np.array([0, 1, 2], dtype=float)
        X = np.ones((3, 1))
        for family, extra in ((PoissonFamily(), {}),
                              (NegativeBinomial2Family(), {"log_alpha": np.log(1e-12)})):
            comp = ComponentSpec(family, LogLink())
            for eta in (-30.0, -300.0, -600.0):
                with self.subTest(family=family.name, eta=eta), patch.object(
                    mstep, "finite_diff_grad", side_effect=AssertionError("FD called")
                ):
                    beta = np.array([eta])
                    grad = mstep._analytic_coefficient_gradient(
                        X=X, y=y, weights=np.ones(3), comp=comp, beta=beta,
                        extra=extra, offset=np.zeros(3))
                    np.testing.assert_allclose(grad, [-3.0], atol=1e-11)
                    finite = finite_diff_grad(lambda b: family.component_nll(
                        y, np.exp(X @ b), extra, np.ones(3)), beta)
                    np.testing.assert_allclose(grad, finite, rtol=2e-7)
                    out = mstep.optimize_beta(X=X, y=y, tau_k=np.ones(3), comp=comp,
                                              beta0=beta, extra_k=extra, max_iter=3)
                    self.assertGreater(out[0], eta)

    def test_tiny_alpha_uses_stable_shared_score_with_separate_boundary_flag(self):
        from mixglm.families._count_numerics import nb2_logalpha_derivatives
        y = np.array([0, 1, 2, 6], dtype=float)
        X, mu = np.ones((4, 1)), np.ones(4)
        family = NegativeBinomial2Family()
        for alpha in (1e-12, 1e-9, 1e-6):
            extra = {"log_alpha": np.log(alpha)}
            comp = ComponentSpec(family, LogLink())
            with self.subTest(alpha=alpha):
                score = nb2_logalpha_derivatives(y, mu, alpha)[0]
                if alpha <= 1e-9:
                    np.testing.assert_allclose(score, 0.5 * alpha * ((y - mu) ** 2 - y),
                                               rtol=2e-8, atol=1e-20)
                diag = pem.first_order_diagnostics(
                    y=y, X=X, components=[comp], pi=[1.0], betas=[np.zeros(1)], extras=[extra])
                self.assertEqual(diag["stationarity_complete"], [1.0])
                self.assertEqual(diag["stationarity_near_poisson"], [1.0])
                np.testing.assert_allclose(diag["stationarity_extra_residual"], [abs(np.mean(score))])
                with patch.object(mstep, "finite_diff_grad", side_effect=AssertionError("FD called")):
                    mstep.optimize_extra(X=X, y=y, tau_k=np.ones(4), comp=comp,
                                         beta_k=np.zeros(1), extra0=extra, max_iter=4)

    def test_all_zero_recession_is_not_hidden_by_small_residual(self):
        diag = pem.first_order_diagnostics(
            y=np.zeros(4), X=np.ones((4, 1)), components=[ComponentSpec(PoissonFamily(), LogLink())],
            pi=[1.0], betas=[np.array([-30.0])], extras=[{}])
        self.assertEqual(diag["stationarity_passed"], [1.0])
        self.assertEqual(diag["stationarity_count_zero_recession"], [1.0])
        self.assertEqual(diag["stationarity_log_link_boundary"], [0.0])

    def test_numerical_stationarity_is_not_a_general_separation_test(self):
        X = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=float)
        y = np.array([1, 1, 0, 0], dtype=float)
        direction = np.array([0.0, -1.0])
        # The recession preserves positive-count means and decreases zero means.
        np.testing.assert_array_equal((X @ direction)[y > 0], 0.0)
        self.assertTrue(np.all((X @ direction)[y == 0] < 0.0))
        diag = pem.first_order_diagnostics(
            y=y, X=X, components=[ComponentSpec(PoissonFamily(), LogLink())],
            pi=[1.0], betas=[np.array([0.0, -30.0])], extras=[{}])
        self.assertEqual(diag["stationarity_passed"], [1.0])
        self.assertEqual(diag["stationarity_count_zero_recession"], [0.0])


class CountInitializationTests(unittest.TestCase):
    def test_tied_quantiles_balance_mass_without_row_order_dependence(self):
        y = np.r_[np.zeros(90), np.arange(1, 11)]
        tau = init_tau_quantile(y, 4)
        np.testing.assert_allclose(tau.sum(axis=1), 1.0)
        np.testing.assert_allclose(tau.sum(axis=0), 25.0)
        np.testing.assert_allclose(tau[:90], np.tile(tau[0], (90, 1)))
        permutation = np.random.default_rng(16).permutation(len(y))
        np.testing.assert_allclose(init_tau_quantile(y[permutation], 4), tau[permutation])
        np.testing.assert_allclose(init_tau_quantile(np.zeros(10), 3), 1.0 / 3.0)
        np.testing.assert_allclose(init_tau_quantile(y, 1), 1.0)

    def test_zero_heavy_seed_matches_weighted_count_total_with_offset_and_masks(self):
        y = np.r_[np.zeros(90), np.arange(1, 11)]
        X = np.column_stack([np.ones(100), np.linspace(-1, 1, 100), np.arange(100)])
        offset = np.linspace(-3.0, 2.0, 100)
        components = [ComponentSpec(PoissonFamily(), LogLink(), LassoPenalty(0.4),
                                    coef_mask=[True, True, False]) for _ in range(3)]
        state = init_parameters(y=y, X=X, components=components, init="quantile",
                                rng=np.random.default_rng(8), offset=offset)
        for k, beta in enumerate(state.betas):
            self.assertEqual(beta[2], 0.0)
            np.testing.assert_allclose(state.tau[:, k] @ np.exp(X @ beta + offset),
                                       state.tau[:, k] @ y, rtol=1e-12)
        self.assertTrue(np.all(np.isfinite(state.betas)))


class SmoothBetaSolverTests(unittest.TestCase):
    def test_scaled_masked_weighted_gaussian_matches_original_ridge_equations(self):
        rng = np.random.default_rng(32)
        X = np.column_stack([np.ones(80), rng.normal(size=(80, 3))])
        X[:, 1] *= 1e3
        X[:, 2] *= 1e-3
        y = 0.4 + 0.002 * X[:, 1] + 700 * X[:, 2] + rng.normal(size=80)
        offset = rng.normal(scale=0.2, size=80)
        weights = rng.uniform(0.1, 1.0, size=80)
        mask = np.array([True, True, True, False])
        for penalty in (NoPenalty(), RidgePenalty(0.6)):
            with self.subTest(penalty=penalty.name):
                comp = ComponentSpec(GaussianFamily(), IdentityLink(), penalty, coef_mask=mask)
                info = {}
                beta = mstep.optimize_beta(
                    X=X, y=y, tau_k=weights, comp=comp, beta0=np.zeros(4),
                    extra_k={"log_sigma2": 0.0}, offset=offset, diagnostics=info,
                    tol=1e-6)
                A = X[:, mask].T @ (weights[:, None] * X[:, mask])
                A += np.diag([0.0, penalty.lam, penalty.lam])
                rhs = X[:, mask].T @ (weights * (y - offset))
                expected = np.linalg.solve(A, rhs)
                np.testing.assert_allclose(beta[mask], expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(beta[~mask], [0.0])
                gradient = mstep._analytic_coefficient_gradient(
                    X=X, y=y, weights=weights, comp=comp, beta=beta,
                    extra={"log_sigma2": 0.0}, offset=offset)
                self.assertLessEqual(mstep._coefficient_kkt(beta, gradient, comp) / len(y), 1e-6)
                self.assertTrue(info["converged"])

    def test_extreme_tiny_mean_warm_seed_recovers_without_fd(self):
        y = np.array([0, 0, 1, 1, 2, 2], dtype=float)
        for family, extra in ((PoissonFamily(), {}),
                              (NegativeBinomial2Family(), {"log_alpha": -20.0})):
            with self.subTest(family=family.name), patch.object(
                mstep, "finite_diff_grad", side_effect=AssertionError("FD called")
            ):
                info = {}
                beta = mstep.optimize_beta(
                    X=np.ones((6, 1)), y=y, tau_k=np.ones(6),
                    comp=ComponentSpec(family, LogLink()), beta0=np.array([-600.0]),
                    extra_k=extra, diagnostics=info)
                np.testing.assert_allclose(beta, [0.0], atol=1e-5)
                self.assertTrue(info["converged"])


if __name__ == "__main__":
    unittest.main()
