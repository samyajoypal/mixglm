import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mixglm.em import observed_polish
from mixglm.em.observed_polish import ObservedObjective, polish_observed, _polish_weights
from mixglm.em.pem import fit_pem, first_order_diagnostics, _penalized_objective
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
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.elastic_net import ElasticNetPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.ridge import RidgePenalty
from mixglm.penalties.weighted_lasso import WeightedLassoPenalty


class ObservedPolishTests(unittest.TestCase):
    def gaussian_options(self, min_pi=1e-6):
        return dict(y=np.array([-1., 1.]), X=np.ones((2, 1)),
                    components=[ComponentSpec(GaussianFamily(), IdentityLink()) for _ in range(2)],
                    pi=np.array([.5, .5]), betas=[np.zeros(1), np.zeros(1)],
                    extras=[{"log_sigma2": 0.}, {"log_sigma2": np.log(1e8)}],
                    offset=np.zeros(2), min_pi=min_pi)

    def certificate(self, options):
        def certify(pi, betas, extras):
            return bool(first_order_diagnostics(**dict(options, pi=pi, betas=betas,
                extras=extras), tolerance=1e-5)["stationarity_passed"][0])
        return certify

    def objective(self, options, state):
        return _penalized_objective(options["y"], options["X"], options["components"],
                                    *state, offset=options["offset"])[1]

    def test_certifies_solver_endpoint_when_objective_ties_before_callback(self):
        X = np.column_stack([np.ones(4), 1e4 * np.array([-1., 1., -1., 1.])])
        options = dict(y=np.array([-1., -1., 1., 1.]), X=X,
                       components=[ComponentSpec(GaussianFamily(), IdentityLink())],
                       pi=np.ones(1), betas=[np.array([0., 1e-12])],
                       extras=[{"log_sigma2": 0.}], offset=np.zeros(4), min_pi=1e-6)

        def certify(pi, betas, extras):
            return bool(first_order_diagnostics(**dict(options, pi=pi, betas=betas,
                extras=extras), tolerance=1e-5)["stationarity_passed"][0])

        self.assertFalse(certify(options["pi"], options["betas"], options["extras"]))
        candidate, info = polish_observed(**options, tolerance=1e-5,
                                          max_iter=10, certify=certify)
        self.assertTrue(certify(*candidate))
        self.assertEqual(info["certified"], 1.)
        self.assertLess(info["iterations"], 10)
        self.assertGreaterEqual(self.objective(options, candidate), self.objective(
            options, (options["pi"], options["betas"], options["extras"])))

    def test_weight_bounds_enter_and_release_exactly_at_zero_and_positive_floor(self):
        for floor in (0., 1e-6):
            for pi in ([.5, .5], [floor, 1. - floor]):
                with self.subTest(min_pi=floor, pi=pi):
                    options = self.gaussian_options(floor)
                    options["pi"] = np.array(pi)
                    certify = self.certificate(options)
                    original = (options["pi"].copy(), options["betas"], options["extras"])
                    with np.errstate(divide="ignore"):
                        self.assertFalse(certify(*original))
                        candidate, info = polish_observed(**options, tolerance=1e-5,
                                                          max_iter=100, certify=certify)
                        self.assertTrue(certify(*candidate))
                        self.assertGreaterEqual(self.objective(options, candidate),
                                                self.objective(options, original))
                    self.assertEqual(candidate[0][1], floor)
                    self.assertGreater(candidate[0][0], floor)
                    self.assertEqual(info["certified"], 1.)
                    self.assertLessEqual(info["iterations"], 100)
                    np.testing.assert_array_equal(options["pi"], original[0])

    def test_stationary_boundary_input_is_preserved_without_solver_iterations(self):
        for floor in (0., 1e-6):
            options = self.gaussian_options(floor)
            options["pi"] = np.array([1. - floor, floor])
            with self.subTest(min_pi=floor), np.errstate(divide="ignore"), patch.object(
                observed_polish, "minimize", side_effect=AssertionError("solver called")
            ):
                candidate, info = polish_observed(**options, tolerance=1e-5,
                    max_iter=100, certify=self.certificate(options))
                np.testing.assert_array_equal(candidate[0], options["pi"])
                self.assertEqual(info["iterations"], 0.)
                self.assertEqual(info["certified"], 1.)

    def test_active_face_gradient_and_exact_floor_with_masks_and_split_penalties(self):
        X = np.column_stack([np.ones(6), np.linspace(-.8, .9, 6), np.arange(6)])
        components = [
            ComponentSpec(GaussianFamily(), IdentityLink(), WeightedLassoPenalty(.3, (.5, 2.)),
                          coef_mask=[True, True, False]),
            ComponentSpec(GaussianFamily(), IdentityLink(), ElasticNetPenalty(.3, .4)),
            ComponentSpec(GaussianFamily(), IdentityLink()),
        ]
        for floor in (0., 1e-6):
            with self.subTest(min_pi=floor):
                problem = ObservedObjective(np.array([-1.8, -.3, .2, .7, 2., 1.1]), X,
                    components, [floor, .4, .6 - floor],
                    [np.array([.2, .3, 0.]), np.array([-.1, .2, -.1]), np.zeros(3)],
                    [{"log_sigma2": .3}] * 3, np.linspace(-.1, .15, 6), floor)
                x = problem.x0.copy()
                for coordinates, _, _, _ in problem.blocks:
                    for _, pos, neg in coordinates:
                        if neg is not None:
                            x[pos] += .05
                            x[neg] += .05
                self.assertEqual(problem.n_mix, 1)
                value, gradient = problem.value_gradient(x)
                self.assertTrue(np.isfinite(value))
                expected = finite_diff_grad(lambda z: problem.value_gradient(z)[0], x)
                np.testing.assert_allclose(gradient, expected, rtol=2e-5, atol=2e-7)
                for shift in (-5., 0., 5.):
                    trial = x.copy()
                    trial[0] += shift
                    pi, betas, _, _ = problem.unpack(trial)
                    self.assertEqual(pi[0], floor)
                    self.assertEqual(betas[0][2], 0.)
                    self.assertAlmostEqual(pi.sum(), 1.)

    def test_joint_and_weight_solvers_share_one_iteration_budget(self):
        options = dict(y=np.array([0., 2., 1., 5.]),
            X=np.column_stack([np.ones(4), [-1., 1., -1., 1.]]),
            components=[ComponentSpec(PoissonFamily(), LogLink()),
                        ComponentSpec(NegativeBinomial2Family(), LogLink())],
            pi=np.array([.5, .5]), betas=[np.zeros(2), np.zeros(2)],
            extras=[{}, {"log_alpha": 0.}], offset=np.zeros(4), min_pi=1e-6)
        minimize = observed_polish.minimize
        for budget in (1, 2, 9, 10, 31):
            calls = []

            def traced(*args, **kwargs):
                allocated = kwargs["options"]["maxiter"]
                self.assertLessEqual(allocated, budget - sum(c[1] for c in calls))
                result = minimize(*args, **kwargs)
                calls.append((kwargs["method"], int(getattr(result, "nit", 0))))
                return result

            with self.subTest(budget=budget), patch.object(observed_polish, "minimize", traced):
                candidate, info = polish_observed(**options, tolerance=1e-5,
                                                  max_iter=budget, certify=lambda *args: False)
                self.assertLessEqual(info["iterations"], budget)
                self.assertEqual(info["iterations"], sum(c[1] for c in calls))
                self.assertEqual(info["iterations"], info["joint_iterations"] + info["weight_iterations"])
                self.assertGreaterEqual(self.objective(options, candidate), self.objective(
                    options, (options["pi"], options["betas"], options["extras"])))

    def test_weight_only_gradient_matches_objective_in_excess_coordinates(self):
        minimize = observed_polish.minimize

        def check(fun, x, **kwargs):
            value, gradient = fun(x)
            self.assertTrue(np.isfinite(value))
            finite = finite_diff_grad(lambda q: fun(q)[0], x)
            np.testing.assert_allclose(gradient, finite, rtol=2e-6, atol=2e-7)
            return minimize(fun, x, **kwargs)

        for floor in (0., 1e-6):
            with self.subTest(min_pi=floor), patch.object(observed_polish, "minimize", check):
                _polish_weights(**self.gaussian_options(floor), max_iter=10)

    def test_empty_simplex_face_is_rejected_before_indexing(self):
        floor = .5 - 1e-13
        options = self.gaussian_options(floor)
        options["pi"] = np.full(2, floor)
        with self.assertRaisesRegex(ValueError, "at least one weight"):
            ObservedObjective(**options)

    def test_invalid_or_worsening_weight_solver_endpoint_is_rejected(self):
        options = self.gaussian_options()
        options["pi"] = np.array([.9, .1])
        for q in ([np.nan, 1.], [-.1, 1.1], [.2, .2], [0., 1.]):
            with self.subTest(q=q), patch.object(observed_polish, "minimize",
                return_value=SimpleNamespace(x=np.array(q), nit=1)):
                pi, used, _ = _polish_weights(**options, max_iter=10)
                np.testing.assert_array_equal(pi, options["pi"])
                self.assertEqual(used, 1)

    def test_empty_joint_coordinates_skip_scipy(self):
        comp = SimpleNamespace(family=PoissonFamily(), link=LogLink(),
                               penalty=NoPenalty(), coef_mask=np.array([False]))
        with patch.object(observed_polish, "minimize", side_effect=AssertionError("solver called")):
            candidate, info = polish_observed(y=np.ones(2), X=np.ones((2, 1)),
                components=[comp], pi=np.ones(1), betas=[np.zeros(1)], extras=[{}],
                offset=np.zeros(2), min_pi=0., tolerance=1e-5, max_iter=10,
                certify=lambda *args: False)
            self.assertEqual(info["iterations"], 0.)
            self.assertEqual(info["certified"], 0.)
            np.testing.assert_array_equal(candidate[0], [1.])

    def test_deadline_baseexception_propagates_from_both_solvers(self):
        class Deadline(BaseException):
            pass

        for K in (1, 2):
            options = self.gaussian_options()
            for key in ("components", "betas", "extras"):
                options[key] = options[key][:K]
            options["pi"] = np.ones(K) / K
            with self.subTest(K=K), patch.object(observed_polish, "minimize", side_effect=Deadline):
                with self.assertRaises(Deadline):
                    polish_observed(**options, tolerance=1e-5, max_iter=100,
                                     certify=lambda *args: False)

    def test_callback_stopiteration_preserves_certified_state_and_actual_iteration_count(self):
        options = self.gaussian_options()
        for key in ("components", "betas", "extras"):
            options[key] = options[key][:1]
        options["pi"] = np.ones(1)
        checks = []

        def certify(*state):
            checks.append(state)
            return len(checks) >= 3

        def solver(fun, x, **kwargs):
            for iteration in range(1, 11):
                try:
                    kwargs["callback"](x)
                except StopIteration:
                    self.assertEqual(iteration, 10)
                    return SimpleNamespace(x=x.copy(), nit=iteration, status=99)
            self.fail("callback did not stop")

        with patch.object(observed_polish, "minimize", solver):
            _, info = polish_observed(**options, tolerance=1e-5, max_iter=20, certify=certify)
        self.assertEqual(info["certified"], 1.)
        self.assertEqual(info["iterations"], 10.)


    def test_joint_gradients_including_floor_offsets_masks_and_split_penalty(self):
        real = np.array([-1.8, -.3, .2, .7, 2., 1.1])
        positive, counts = np.exp(.4 * real), np.array([0, 0, 1, 3, 2, 8.])
        specs = [
            (GaussianFamily(), IdentityLink(), real, {"log_sigma2": .3}),
            (StudentTFamily(), IdentityLink(), real, {"log_sigma": .2, "log_nu_m2": 1.4}),
            (SkewNormalFamily(), IdentityLink(), real, {"log_scale": .1, "shape": -.7}),
            (LogNormalFamily(), IdentityLink(), positive, {"log_sigma": .2}),
            (GammaFamily(), LogLink(), positive, {"log_shape": .3}),
            (InverseGaussianFamily(), LogLink(), positive, {"log_lambda": .3}),
            (PoissonFamily(), LogLink(), counts, {}),
            (NegativeBinomial2Family(), LogLink(), counts, {"log_alpha": -.4}),
            (ZIPoissonFamily(), LogLink(), counts, {"logit_theta": -.8}),
            (ZINB2Family(), LogLink(), counts, {"log_alpha": -.4, "logit_theta": -.8}),
        ]
        X = np.column_stack([np.ones(6), np.linspace(-.8, .9, 6), real])
        penalties = [NoPenalty(), LassoPenalty(.3), WeightedLassoPenalty(.3, np.array([.5, 2.])),
                     RidgePenalty(.3), ElasticNetPenalty(.3, .4)]
        for family, link, y, extra in specs:
            for penalty in penalties:
                with self.subTest(family=family.name, penalty=type(penalty).__name__):
                    components = [ComponentSpec(family, link, penalty, coef_mask=np.array([1, 1, 0], bool)),
                                  ComponentSpec(family, link, NoPenalty())]
                    objective = ObservedObjective(y, X, components, [.4, .6],
                        [np.array([.2, .3, 0.]), np.array([-.1, .2, -.1])], [extra, extra],
                        np.linspace(-.1, .15, 6), .1)
                    x = objective.x0.copy()
                    for coordinates, _, _, _ in objective.blocks:
                        for _, pos, neg in coordinates:
                            if neg is not None:
                                x[pos] += .05
                                x[neg] += .05
                    value, gradient = objective.value_gradient(x)
                    self.assertTrue(np.isfinite(value))
                    expected = finite_diff_grad(lambda z: objective.value_gradient(z)[0], x)
                    np.testing.assert_allclose(gradient, expected, rtol=2e-5, atol=2e-7)
                    pi, beta, _, _ = objective.unpack(x)
                    self.assertEqual(beta[0][2], 0.)
                    self.assertTrue(np.all(pi >= .1))
                    self.assertAlmostEqual(sum(pi), 1.)

    def test_lasso_joint_fit_preserves_zero_mask_and_certifies_original_coordinates(self):
        rng = np.random.default_rng(826)
        X = np.column_stack([np.ones(100), rng.normal(size=(100, 3))])
        y = 1.2 + rng.normal(scale=.5, size=100)
        mask = np.array([True, True, True, False])
        comp = ComponentSpec(GaussianFamily(), IdentityLink(), LassoPenalty(100.), coef_mask=mask)
        result = fit_pem(y=y, X=X, components=[comp], max_iter=1, n_starts=1, seed=3,
                         stationarity_tol=1e-5, joint_polish=True, polish_after=1)
        self.assertTrue(result.converged)
        self.assertEqual(result.history["stationarity_passed"], [1.])
        np.testing.assert_array_equal(result.betas[0][1:], 0.)
        self.assertTrue(np.all(np.diff(result.history["obj"]) >= 0.))

    def test_joint_count_fit_has_complete_analytic_certificate_and_monotone_history(self):
        rng = np.random.default_rng(342)
        X = np.column_stack([np.ones(180), rng.normal(size=180)])
        z = rng.random(180) < .65
        y = np.where(z, rng.poisson(np.exp(1.5 + .3 * X[:, 1])),
                     rng.negative_binomial(.5, 1 / (1 + 2 * np.exp(-.2 - .4 * X[:, 1]))))
        components = [ComponentSpec(PoissonFamily(), LogLink()),
                      ComponentSpec(NegativeBinomial2Family(), LogLink())]
        result = fit_pem(y=y, X=X, components=components, max_iter=2, n_starts=1, seed=2,
                         init="random", stationarity_tol=1e-5, joint_polish=True, polish_after=2)
        self.assertTrue(result.converged)
        self.assertEqual(result.history["stationarity_complete"], [1.])
        self.assertTrue(np.all(np.diff(result.history["obj"]) >= 0.))


if __name__ == "__main__":
    unittest.main()
