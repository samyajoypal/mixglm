import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mixglm.em import mstep, pem
from mixglm.em.init import InitState
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.poisson import PoissonFamily
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.student_t import StudentTFamily
from mixglm.inference.analytic_blocks import component_derivatives
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.optim.finite_diff import finite_diff_grad
from mixglm.optim.proximal import prox_grad
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.elastic_net import ElasticNetPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.ridge import RidgePenalty
from mixglm.penalties.weighted_lasso import WeightedLassoPenalty


class UnauditedStudentTFamily(StudentTFamily):
    pass


class AnalyticGradientTests(unittest.TestCase):
    def test_vector_scores_match_fd_and_existing_scalar_api(self):
        rng = np.random.default_rng(43)
        X = np.column_stack([np.ones(17), rng.normal(size=(17, 4))])
        beta = rng.normal(scale=0.15, size=5)
        offset = rng.normal(scale=0.2, size=17)
        weights = rng.uniform(0, 1, size=17)
        for family, link, extra, y in (
            (PoissonFamily(), LogLink(), {}, rng.poisson(2, size=17)),
            (NegativeBinomial2Family(), LogLink(), {"log_alpha": np.log(0.4)}, rng.poisson(2, size=17)),
            (GaussianFamily(), IdentityLink(), {"log_sigma2": np.log(0.7)}, rng.normal(size=17)),
        ):
            comp = ComponentSpec(family, link)
            with self.subTest(family=family.name):
                gradient = mstep._analytic_coefficient_gradient(
                    X=X, y=y, weights=weights, comp=comp, beta=beta, extra=extra, offset=offset)
                fd = finite_diff_grad(lambda b: family.component_nll(
                    y, link.inverse(X @ b + offset), extra, weights), beta)
                scores = np.array([component_derivatives(
                    y=float(yi), eta=float(eta), family=family, link=link, extra=extra,
                    method="analytic").score_eta for yi, eta in zip(y, X @ beta + offset)])
                np.testing.assert_allclose(gradient, fd, rtol=2e-6, atol=1e-7)
                np.testing.assert_allclose(gradient, -(X.T @ (weights * scores)), rtol=1e-12, atol=1e-12)

    def test_poisson_and_nb_optimization_do_not_use_fd_in_unclipped_region(self):
        X = np.column_stack([np.ones(12), np.linspace(-1, 1, 12)])
        y = np.tile([0, 1, 2], 4)
        for family, extra in ((PoissonFamily(), {}),
                              (NegativeBinomial2Family(), {"log_alpha": -1.0})):
            comp = ComponentSpec(family, LogLink())
            with self.subTest(family=family.name), patch.object(
                mstep, "finite_diff_grad", side_effect=AssertionError("FD called")
            ):
                beta = mstep.optimize_beta(X=X, y=y, tau_k=np.ones(12), comp=comp,
                                           beta0=np.zeros(2), extra_k=extra, max_iter=40)
                self.assertTrue(np.all(np.isfinite(beta)))

    def test_clipped_regions_refuse_smooth_score_and_optimizer_uses_fd(self):
        for eta in (-701.0, -700.0, 700.0, 701.0):
            with self.subTest(eta=eta), self.assertRaisesRegex(NotImplementedError, "clipped_domain"):
                mstep._analytic_coefficient_gradient(
                    X=np.ones((3, 1)), y=np.ones(3), weights=np.ones(3),
                    comp=ComponentSpec(PoissonFamily(), LogLink()), beta=np.array([eta]),
                    extra={}, offset=np.zeros(3))
        with patch.object(mstep, "finite_diff_grad", wraps=finite_diff_grad) as fd:
            mstep.optimize_beta(X=np.ones((3, 1)), y=np.ones(3), tau_k=np.ones(3),
                                comp=ComponentSpec(PoissonFamily(), LogLink()),
                                beta0=np.array([-700.0]), extra_k={}, max_iter=1)
            self.assertGreater(fd.call_count, 0)


class KKTTests(unittest.TestCase):
    def check(self, family=None, link=None, *, X=None, y=None, betas=None, extras=None,
              pi=None, masks=None, penalties=None, min_pi=1e-6):
        family = GaussianFamily() if family is None else family
        link = IdentityLink() if link is None else link
        y = np.array([-1.0, 1.0]) if y is None else np.asarray(y)
        X = np.ones((len(y), 1)) if X is None else np.asarray(X)
        betas = [np.zeros(X.shape[1])] if betas is None else betas
        K = len(betas)
        extras = [{"log_sigma2": 0.0} for _ in range(K)] if extras is None else extras
        components = [ComponentSpec(family, link, NoPenalty() if penalties is None else penalties[k],
                                    coef_mask=None if masks is None else masks[k]) for k in range(K)]
        return pem.first_order_diagnostics(y=y, X=X, components=components,
                                           pi=np.ones(K) / K if pi is None else pi,
                                           betas=betas, extras=extras, min_pi=min_pi)

    def test_gaussian_exact_solution_and_each_free_block(self):
        self.assertEqual(self.check()["stationarity_residual"], [0.0])
        shifted = self.check(betas=[np.array([0.3])])
        self.assertAlmostEqual(shifted["stationarity_beta_residual"][0], 0.3)
        wrong_variance = self.check(extras=[{"log_sigma2": np.log(2.0)}])
        self.assertAlmostEqual(wrong_variance["stationarity_extra_residual"][0], 0.25)
        self.assertEqual(wrong_variance["stationarity_passed"], [0.0])

    def test_nuisance_bound_kkt_uses_one_sided_sign_at_both_bounds(self):
        lo, hi = GaussianFamily().bounds_extra()["log_sigma2"]
        for bound, scale, passed in ((lo, 0.0, True), (lo, 1.0, False),
                                     (hi, 2e4, True), (hi, 1.0, False)):
            with self.subTest(bound=bound, scale=scale):
                result = self.check(y=[-scale, scale], extras=[{"log_sigma2": bound}])
                self.assertEqual(result["stationarity_complete"], [1.0])
                self.assertEqual(result["stationarity_passed"], [float(passed)])

    def test_masked_coordinates_and_no_free_parameters(self):
        result = self.check(X=np.array([[1, 1], [1, -1]]), masks=[[True, False]])
        self.assertEqual(result["stationarity_passed"], [1.0])
        result = self.check(PoissonFamily(), LogLink(), y=[1, 1], extras=[{}])
        self.assertEqual(result["stationarity_extra_status_code"], [pem.STATIONARITY_STATUS_CODES["no_free_parameters"]])
        self.assertEqual(result["stationarity_passed"], [1.0])

    def test_penalty_subgradient_at_zero_and_nonzero_intercept_excluded(self):
        for penalty, l1, l2 in ((NoPenalty(), 0, 0), (LassoPenalty(2), 2, 0),
                                (RidgePenalty(2), 0, 2),
                                (ElasticNetPenalty(2, l1_ratio=0.25), 0.5, 1.5),
                                (WeightedLassoPenalty(2, (3.0,)), 6, 0)):
            comp = ComponentSpec(GaussianFamily(), IdentityLink(), penalty)
            with self.subTest(penalty=penalty.name):
                self.assertEqual(mstep._coefficient_kkt(np.array([100.0, 0.0]),
                                                       np.array([0.0, l1]), comp), 0.0)
                self.assertAlmostEqual(mstep._coefficient_kkt(np.array([100.0, 0.0]),
                                                             np.array([0.0, l1 + 0.3]), comp), 0.3)
                self.assertEqual(mstep._coefficient_kkt(np.array([100.0, 2.0]),
                                                       np.array([0.0, -l1 - 2 * l2]), comp), 0.0)
                self.assertEqual(mstep._coefficient_kkt(np.array([100.0, 2.0]),
                                                       np.array([4.0, -l1 - 2 * l2]), comp), 4.0)

    def test_sample_size_normalization_is_replication_invariant(self):
        X = np.array([[1, 0], [1, 1]])
        base = self.check(X=X, betas=[np.array([0.1, 0.2])], penalties=[LassoPenalty(0.4)])
        replicated = self.check(X=np.tile(X, (5, 1)), y=np.tile([-1.0, 1.0], 5),
                                betas=[np.array([0.1, 0.2])], penalties=[LassoPenalty(2.0)])
        for key in ("stationarity_residual", "stationarity_beta_residual", "stationarity_extra_residual"):
            np.testing.assert_allclose(base[key], replicated[key], atol=1e-14)

    def test_mixing_bound_kkt_and_zero_weight_density_ratio(self):
        for pi, expected in (([0.8, 0.2], 0.0), ([0.5, 0.5], 1.0)):
            result = self.check(PoissonFamily(), LogLink(), y=np.zeros(4),
                                betas=[np.array([-3.0]), np.array([10.0])], extras=[{}, {}],
                                pi=pi, min_pi=0.2)
            self.assertAlmostEqual(result["stationarity_mixing_residual"][0], expected)
        # A dead component can offer a descent direction, despite tau_k == 0.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = self.check(PoissonFamily(), LogLink(), y=np.zeros(4),
                                betas=[np.array([1.0]), np.array([-1.0])], extras=[{}, {}],
                                pi=[1.0, 0.0], min_pi=0.0)
        self.assertGreater(result["stationarity_mixing_residual"][0], 1.0)

    def test_clipping_and_unsupported_implementations_are_incomplete(self):
        cases = (
            (PoissonFamily(), LogLink(), [1, 2], -700.0, {}, "clipped_domain"),
            (UnauditedStudentTFamily(), IdentityLink(), [-1, 1], 0.0,
             {"log_sigma": 0.0, "log_nu_m2": 1.0}, "unsupported_derivative"),
            (StudentTFamily(), IdentityLink(), [-1, 1], 0.0,
             {"log_sigma": np.log(1e-8), "log_nu_m2": 1.0}, "clipped_domain"),
        )
        for family, link, y, beta, extra, status in cases:
            with self.subTest(family=family.name):
                result = self.check(family, link, y=y, betas=[np.array([beta])], extras=[extra])
                self.assertEqual(result["stationarity_complete"], [0.0])
                self.assertEqual(result["stationarity_passed"], [0.0])
                self.assertEqual(result["stationarity_residual"], [float("inf")])
                self.assertIn(pem.STATIONARITY_STATUS_CODES[status],
                              result["stationarity_beta_status_code"] + result["stationarity_extra_status_code"])


class ConvergenceTests(unittest.TestCase):
    def test_legacy_stopping_is_distinct_from_strict_stationarity(self):
        options = dict(y=np.zeros(4), X=np.ones((4, 1)),
                       components=[ComponentSpec(PoissonFamily(), LogLink())], max_iter=2, n_starts=1)
        state = InitState(pi=np.ones(1), betas=[np.zeros(1)], extras=[{}], tau=np.ones((4, 1)))
        with patch.object(pem, "init_parameters", return_value=state), patch.object(
            pem, "mstep_component", side_effect=lambda **kw: (kw["beta_k"], kw["extra_k"])
        ):
            legacy = pem.fit_pem(**options)
            strict = pem.fit_pem(**options, stationarity_tol=1e-5)
            warm = pem.fit_pem(**options, initial_state=state)
        self.assertTrue(legacy.converged)
        self.assertEqual(legacy.history["stationarity_passed"], [0.0])
        for result in (strict, warm):
            self.assertFalse(result.converged)
            self.assertEqual(result.history["start_status_code"], [pem.START_STATUS_CODES["not_stationary"]])

    def test_unsupported_derivatives_never_converge_in_strict_mode(self):
        family = UnauditedStudentTFamily()
        state = InitState(pi=np.ones(1), betas=[np.zeros(1)],
                          extras=[{"log_sigma": 0.0, "log_nu_m2": 1.0}], tau=np.ones((2, 1)))
        with patch.object(pem, "mstep_component", side_effect=lambda **kw: (kw["beta_k"], kw["extra_k"])):
            result = pem.fit_pem(y=np.array([-1.0, 1.0]), X=np.ones((2, 1)),
                                 components=[ComponentSpec(family, IdentityLink())], initial_state=state)
        self.assertFalse(result.converged)
        self.assertEqual(result.history["start_status_code"], [pem.START_STATUS_CODES["stationarity_incomplete"]])

    def test_tiny_decreasing_prox_steps_and_large_rounded_coordinates_are_not_stationary(self):
        for x0, step in ((1.0, 1e-12), (1e20, 1e-300)):
            result = prox_grad(x0=np.array([x0]), smooth_obj=lambda x: float(x[0]),
                               grad=lambda x: np.ones(1), penalty_value=lambda x: 0.0,
                               prox=lambda x, step: x, step0=step, max_iter=3)
            self.assertFalse(result.converged)

    def test_nuisance_optimizer_cannot_accept_out_of_bounds_result(self):
        with patch.object(mstep, "minimize", return_value=SimpleNamespace(
            x=np.array([-30.0]), success=True
        )):
            info = {}
            result = mstep.optimize_extra(X=np.ones((3, 1)), y=np.zeros(3), tau_k=np.ones(3),
                                          comp=ComponentSpec(GaussianFamily(), IdentityLink()),
                                          beta_k=np.zeros(1), extra0={"log_sigma2": 0.0}, diagnostics=info)
        self.assertEqual(result, {"log_sigma2": 0.0})
        self.assertTrue(info["rejected"])


if __name__ == "__main__":
    unittest.main()
