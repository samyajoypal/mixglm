import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mixglm.model.mixture_glm import MixtureGLM
from mixglm.model.component import ComponentSpec
from mixglm.model.results import MixtureGLMResult
from mixglm.em import mstep, pem
from mixglm.em.init import InitState
from mixglm.em.stopping import StopState
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.poisson import PoissonFamily
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.optim.proximal import prox_grad
from mixglm.penalties.base import NoPenalty
from mixglm.penalties.elastic_net import ElasticNetPenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.ridge import RidgePenalty


class ProximalSafeguardTests(unittest.TestCase):
    def fit(self, **kwargs):
        options = dict(x0=np.array([1.0]), smooth_obj=lambda x: float(x @ x),
                       penalty_value=lambda x: 0.0, prox=lambda x, step: x,
                       grad=lambda x: 2 * x, max_iter=10, step0=1.0)
        options.update(kwargs)
        return prox_grad(**options)

    def test_exhausted_backtracking_retains_old_iterate(self):
        result = self.fit(grad=lambda x: -2 * x, backtrack_max=2)
        np.testing.assert_array_equal(result.x, [1.0])
        self.assertEqual(result.obj, 1.0)
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "line_search_failed")

    def test_nonfinite_trials_backtrack_to_finite_descent(self):
        result = self.fit(smooth_obj=lambda x: np.nan if x[0] < 0 else float(x @ x))
        self.assertTrue(result.converged)
        self.assertEqual(result.obj, 0.0)

    def test_all_nonfinite_trials_do_not_replace_state(self):
        result = self.fit(smooth_obj=lambda x: 1.0 if x[0] == 1.0 else np.nan,
                          backtrack_max=2)
        self.assertEqual(result.status, "line_search_failed")
        self.assertFalse(result.converged)
        np.testing.assert_array_equal(result.x, [1.0])

    def test_nonfinite_gradient_is_not_convergence(self):
        result = self.fit(grad=lambda x: np.full_like(x, np.inf))
        self.assertEqual(result.status, "nonfinite_gradient")
        self.assertFalse(result.converged)
        np.testing.assert_array_equal(result.x, [1.0])

    def test_invalid_initial_objective_is_reported(self):
        result = self.fit(smooth_obj=lambda x: np.nan)
        self.assertEqual(result.status, "invalid_initial_objective")
        self.assertEqual(result.n_iter, 0)
        self.assertFalse(result.converged)

    def test_equal_objective_overshoot_is_not_a_solution(self):
        result = self.fit()
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.x, [0.0])

    def test_rounded_away_step_is_not_stationarity(self):
        result = self.fit(step0=1e-300, backtrack_max=2)
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "line_search_failed")


class QuadraticNuisanceFamily:
    extra_param_names = ("q",)

    def transform_extra(self, extra):
        return dict(extra)

    def inverse_transform_extra(self, extra):
        return dict(extra)

    def bounds_extra(self):
        return {"q": (None, None)}

    def validate_extra(self, extra):
        if not np.isfinite(extra["q"]):
            raise ValueError("invalid q")

    def component_nll(self, *, y, mu, extra, weights):
        return (extra["q"] - 1.0) ** 2


class NuisanceSafeguardTests(unittest.TestCase):
    def fit(self, candidate, success=True):
        info = {}
        result = SimpleNamespace(x=np.array([candidate]), success=success, fun=-999)
        comp = ComponentSpec(QuadraticNuisanceFamily(), IdentityLink())
        with patch.object(mstep, "scipy_minimize_box", return_value=result):
            extra = mstep.optimize_extra(
                X=np.ones((3, 1)), y=np.zeros(3), tau_k=np.ones(3),
                comp=comp, beta_k=np.zeros(1), extra0={"q": 0.0}, diagnostics=info,
            )
        return extra, info

    def test_recomputes_objective_and_rejects_worse_valid_result(self):
        extra, info = self.fit(-1.0)
        self.assertEqual(extra, {"q": 0.0})
        self.assertTrue(info["rejected"])

    def test_rejects_nonfinite_parameters(self):
        extra, info = self.fit(np.nan)
        self.assertEqual(extra, {"q": 0.0})
        self.assertTrue(info["rejected"])

    def test_improvement_is_valid_gem_even_without_optimizer_success(self):
        extra, info = self.fit(0.5, success=False)
        self.assertEqual(extra, {"q": 0.5})
        self.assertFalse(info["rejected"])

    def test_unsuccessful_unchanged_result_is_stalled(self):
        extra, info = self.fit(0.0, success=False)
        self.assertEqual(extra, {"q": 0.0})
        self.assertTrue(info["rejected"])
        self.assertEqual(info["status"], "stalled")

    def test_successful_unchanged_result_is_accepted(self):
        _, info = self.fit(0.0)
        self.assertFalse(info["rejected"])


class StoppingSafeguardTests(unittest.TestCase):
    def test_small_decrease_cannot_converge(self):
        state = StopState(tol=1e-3, last_obj=10.0)
        self.assertTrue(state.update(10.0 - 1e-8))
        self.assertFalse(state.converged)
        self.assertEqual(state.last_obj, 10.0)
        self.assertEqual(state.reason, "rejected_decrease")

    def test_nonfinite_cannot_converge(self):
        state = StopState(last_obj=10.0)
        self.assertTrue(state.update(np.nan))
        self.assertFalse(state.converged)
        self.assertEqual(state.last_obj, 10.0)

    def test_failed_inner_step_is_stalled_not_converged(self):
        state = StopState(last_obj=10.0)
        self.assertTrue(state.update(10.0, allow_convergence=False))
        self.assertFalse(state.converged)
        self.assertEqual(state.reason, "stalled_mstep")


class MixingWeightSafeguardTests(unittest.TestCase):
    def test_binding_bound_is_not_renormalized_away(self):
        pi = pem._mixing_mstep(np.array([99.0, 1.0]), min_pi=0.2)
        np.testing.assert_allclose(pi, [0.8, 0.2], atol=1e-15)
        self.assertTrue(np.all(pi >= 0.2))
        self.assertAlmostEqual(pi.sum(), 1.0)

    def test_active_set_can_bind_another_coordinate_after_reallocation(self):
        pi = pem._mixing_mstep(np.array([1.0, 27.0, 72.0]), min_pi=0.25)
        np.testing.assert_allclose(pi, [0.25, 0.25, 0.5], atol=1e-15)

    def test_zero_effective_counts_and_zero_bound(self):
        for counts, bound, expected in [
            ([0, 2, 8], 0.1, [0.1, 0.18, 0.72]),
            ([0, 0, 5], 0.1, [0.1, 0.1, 0.8]),
            ([0, 2, 8], 0.0, [0.0, 0.2, 0.8]),
            ([5], 0.9, [1.0]),
        ]:
            with self.subTest(counts=counts, bound=bound):
                pi = pem._mixing_mstep(np.array(counts), min_pi=bound)
                np.testing.assert_allclose(pi, expected, atol=1e-15)
                self.assertTrue(np.all(pi >= bound))
                self.assertAlmostEqual(pi.sum(), 1.0)

    def test_scaling_and_input_immutability(self):
        for scale in (1e-300, 1.0, 1e308):
            counts = np.array([scale, scale, 0.0])
            old_counts = counts.copy()
            pi = pem._mixing_mstep(counts, min_pi=0.2)
            np.testing.assert_array_equal(counts, old_counts)
            np.testing.assert_allclose(pi, [0.4, 0.4, 0.2], atol=1e-15)

    def test_invalid_counts_are_rejected(self):
        for counts in ([], [[1, 2]], [-1, 2], [0, 0], [np.nan, 1], [np.inf, 1]):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "counts"):
                pem._mixing_mstep(np.array(counts), min_pi=0.1)

    def test_invalid_bounds_fail_before_initialization(self):
        components = [ComponentSpec(PoissonFamily(), LogLink()) for _ in range(2)]
        for bound in (-0.1, np.nan, np.inf, 0.5, 0.6):
            with self.subTest(bound=bound):
                with self.assertRaisesRegex(ValueError, "min_pi"):
                    pem._mixing_mstep(np.ones(2), min_pi=bound)
                with patch.object(pem, "init_parameters") as initialize:
                    with self.assertRaisesRegex(ValueError, "min_pi"):
                        pem.fit_pem(y=np.zeros(3), X=np.ones((3, 1)),
                                    components=components, min_pi=bound)
                    initialize.assert_not_called()

    def test_q_is_no_worse_than_feasible_old_weights_and_satisfies_kkt(self):
        rng = np.random.default_rng(123)
        for K in (2, 3, 10):
            for bound in (0.0, 0.1 / K, 0.8 / K):
                for _ in range(20):
                    counts = rng.uniform(0, 100, size=K)
                    counts[0] = 0.0
                    old = bound + (1.0 - K * bound) * rng.dirichlet(np.ones(K))
                    pi = pem._mixing_mstep(counts, bound)
                    positive = counts > 0
                    q_new = counts[positive] @ np.log(pi[positive])
                    q_old = counts[positive] @ np.log(old[positive])
                    self.assertGreaterEqual(q_new, q_old - 1e-12 * (1.0 + abs(q_old)))
                    self.assertTrue(np.all(pi >= bound))
                    self.assertAlmostEqual(pi.sum(), 1.0)
                    free = pi > bound
                    eta = counts[free] / pi[free]
                    np.testing.assert_allclose(eta, eta[0], rtol=1e-12)
                    self.assertTrue(np.all(counts[~free] <= eta[0] * bound + 1e-12))


class PEMSafeguardTests(unittest.TestCase):
    @staticmethod
    def initial(beta=(0.0, 0.0)):
        return InitState(pi=np.ones(1), betas=[np.array(beta)], extras=[{}],
                         tau=np.ones((3, 1)))

    def fit(self, objectives, *, states=None, step=None, penalty=None,
            mask=None, max_iter=1):
        if states is None:
            states = [self.initial()]
        if step is None:
            step = lambda **kw: (kw["beta_k"], kw["extra_k"])
        comp = ComponentSpec(PoissonFamily(), LogLink(),
                             NoPenalty() if penalty is None else penalty, coef_mask=mask)
        values = [(ll, obj, np.ones((3, 1))) for ll, obj in objectives]
        with patch.object(pem, "init_parameters", side_effect=states), \
             patch.object(pem, "mstep_component", side_effect=step), \
             patch.object(pem, "_penalized_objective", side_effect=values):
            return pem.fit_pem(y=np.zeros(3), X=np.ones((3, 2)), components=[comp],
                               n_starts=len(states), max_iter=max_iter)

    def test_selects_penalized_objective_not_raw_likelihood(self):
        result = self.fit([(10, 10), (10, 10), (12, 2), (12, 2)],
                          states=[self.initial(), self.initial((0.0, 10.0))],
                          penalty=LassoPenalty(lam=1.0))
        self.assertEqual(result.loglik, 10)
        self.assertEqual(result.history["selected_start"], [0.0])
        self.assertEqual(result.history["start_obj"], [10.0, 2.0])
        self.assertEqual(result.history["start_converged"], [1.0, 1.0])
        self.assertEqual(result.aic, -18.0)
        restored = MixtureGLMResult.from_dict(json.loads(json.dumps(result.to_dict())))
        self.assertEqual(restored.history, result.history)

    def test_converged_preference_is_explicit(self):
        result = self.fit([(0, 0), (0, 0), (2, 2), (3, 3)],
                          states=[self.initial(), self.initial()])
        self.assertTrue(result.converged)
        self.assertEqual(result.history["selected_start"], [0.0])
        self.assertEqual(result.history["start_converged"], [1.0, 0.0])

    def test_finite_nonconverged_fallback_uses_objective(self):
        result = self.fit([(0, 0), (1, 1), (2, 2), (3, 3)],
                          states=[self.initial(), self.initial()])
        self.assertFalse(result.converged)
        self.assertEqual(result.history["selected_start"], [1.0])

    def test_failed_initial_start_does_not_abort_other_starts(self):
        result = self.fit([(0, 0), (0, 0)],
                          states=[RuntimeError("bad start"), self.initial()])
        self.assertTrue(result.converged)
        self.assertEqual(result.history["start_admissible"], [0.0, 1.0])
        self.assertEqual(result.history["start_status_code"][0], pem.START_STATUS_CODES["start_error"])

    def test_all_invalid_initial_starts_raise(self):
        with self.assertRaisesRegex(RuntimeError, "no finite admissible start"):
            self.fit([(np.nan, np.nan)])

    def test_nonfinite_trial_is_rolled_back(self):
        result = self.fit([(0, 0), (np.nan, np.nan)])
        self.assertFalse(result.converged)
        self.assertEqual(result.loglik, 0.0)
        self.assertEqual(result.history["obj"], [0.0, 0.0])
        self.assertEqual(result.history["step_accepted"], [0.0])
        self.assertEqual(result.history["start_status_code"], [pem.START_STATUS_CODES["rejected_nonfinite"]])

    def test_inner_rejection_blocks_false_outer_convergence(self):
        def failed_step(**kw):
            kw["diagnostics"]["rejected"] = True
            return kw["beta_k"], kw["extra_k"]
        result = self.fit([(0, 0), (0, 0)], step=failed_step)
        self.assertFalse(result.converged)
        self.assertEqual(result.history["start_status_code"], [pem.START_STATUS_CODES["stalled_mstep"]])

    def test_initial_weights_are_feasible_before_first_objective(self):
        tau = np.tile([0.99, 0.01], (3, 1))
        state = InitState(pi=np.array([0.99, 0.01]), betas=[np.zeros(1), np.zeros(1)],
                          extras=[{}, {}], tau=tau)
        seen_pi = []
        def objective(y, X, components, pi, betas, extras, offset):
            seen_pi.append(pi.copy())
            return 0.0, 0.0, tau
        comps = [ComponentSpec(PoissonFamily(), LogLink()) for _ in range(2)]
        with patch.object(pem, "init_parameters", return_value=state), \
             patch.object(pem, "mstep_component", side_effect=lambda **kw: (kw["beta_k"], kw["extra_k"])), \
             patch.object(pem, "_penalized_objective", side_effect=objective):
            result = pem.fit_pem(y=np.zeros(3), X=np.ones((3, 1)), components=comps,
                                 min_pi=0.2, n_starts=1, max_iter=1)
        np.testing.assert_allclose(seen_pi, [[0.8, 0.2], [0.8, 0.2]], atol=1e-15)
        self.assertTrue(np.all(result.pi >= 0.2))
        np.testing.assert_array_equal(state.pi, [0.99, 0.01])

    def test_decrease_restores_all_state_even_with_inplace_trial_mutation(self):
        tau = np.tile([0.8, 0.2], (3, 1))
        state = InitState(pi=np.array([0.4, 0.6]), betas=[np.zeros(2), np.ones(2)],
                          extras=[{"q": 0.0}, {"q": 1.0}], tau=tau)
        def bad_step(**kw):
            kw["beta_k"][:] = 99.0
            kw["extra_k"]["q"] = 99.0
            return kw["beta_k"], kw["extra_k"]
        comps = [ComponentSpec(PoissonFamily(), LogLink()) for _ in range(2)]
        with patch.object(pem, "init_parameters", return_value=state), \
             patch.object(pem, "mstep_component", side_effect=bad_step), \
             patch.object(pem, "_penalized_objective", side_effect=[(-10, -10, tau), (-11, -11, tau)]):
            result = pem.fit_pem(y=np.zeros(3), X=np.ones((3, 2)), components=comps,
                                 n_starts=1, max_iter=2)
        self.assertFalse(result.converged)
        np.testing.assert_array_equal(result.pi, state.pi)
        np.testing.assert_array_equal(result.betas, [np.zeros(2), np.ones(2)])
        self.assertEqual(result.extras, [{"q": 0.0}, {"q": 1.0}])
        np.testing.assert_array_equal(result.responsibilities, tau)
        self.assertEqual(result.history["obj"], [-10, -10])
        self.assertEqual(result.history["start_status_code"], [pem.START_STATUS_CODES["rejected_decrease"]])

    def test_intercept_and_dense_penalty_parameter_counts(self):
        for penalty, mask, expected in [
            (LassoPenalty(lam=1), None, 1),
            (LassoPenalty(lam=0), None, 2),
            (RidgePenalty(lam=1), None, 2),
            (ElasticNetPenalty(lam=1, l1_ratio=0), None, 2),
            (NoPenalty(), (True, False), 1),
        ]:
            with self.subTest(penalty=penalty, mask=mask):
                result = self.fit([(0, 0), (0, 0)], penalty=penalty, mask=mask)
                self.assertEqual(result.aic, 2 * expected)
                self.assertAlmostEqual(result.bic, np.log(3) * expected)


class SmallRealFitTests(unittest.TestCase):
    def test_zero_effective_component_keeps_exact_mixing_bound(self):
        X = np.ones((8, 1))
        y = np.zeros(8)
        state = InitState(pi=np.array([0.5, 0.5]),
                          betas=[np.array([-3.0]), np.array([10.0])],
                          extras=[{}, {}], tau=np.full((8, 2), 0.5))
        comps = [ComponentSpec(PoissonFamily(), LogLink()) for _ in range(2)]
        with patch.object(pem, "init_parameters", return_value=state):
            result = pem.fit_pem(y=y, X=X, components=comps, n_starts=1,
                                 max_iter=2, min_pi=0.2)
        np.testing.assert_allclose(result.pi, [0.8, 0.2], atol=1e-15)
        np.testing.assert_array_equal(result.responsibilities[:, 1], np.zeros(8))
        self.assertTrue(np.all(np.isfinite(result.history["obj"])))
        self.assertTrue(np.all(np.diff(result.history["obj"]) >= 0))

    def test_component_blocks_do_not_worsen_fixed_responsibility_q(self):
        X = np.column_stack([np.ones(20), np.linspace(-1.0, 1.0, 20)])
        for family, link, y, extra in [
            (GaussianFamily(), IdentityLink(), 0.3 + 0.5 * X[:, 1], {"log_sigma2": 0.0}),
            (PoissonFamily(), LogLink(), np.tile([0, 1, 2, 3], 5), {}),
        ]:
            comp = ComponentSpec(family, link, LassoPenalty(lam=0.4))
            for weights in (np.linspace(0.1, 0.9, 20), np.zeros(20)):
                with self.subTest(family=family.name, zero_counts=not np.any(weights)):
                    beta = np.array([0.0, 1.0])
                    def negative_q(b, ex):
                        return (family.component_nll(y=y, mu=link.inverse(X @ b),
                                                     extra=ex, weights=weights)
                                + comp.penalty.value(b[1:]))
                    old_q = negative_q(beta, extra)
                    beta_new = mstep.optimize_beta(X=X, y=y, tau_k=weights, comp=comp,
                                                   beta0=beta, extra_k=extra)
                    beta_q = negative_q(beta_new, extra)
                    extra_new = mstep.optimize_extra(X=X, y=y, tau_k=weights, comp=comp,
                                                     beta_k=beta_new, extra0=extra)
                    extra_q = negative_q(beta_new, extra_new)
                    self.assertTrue(np.isfinite(beta_q) and np.isfinite(extra_q))
                    self.assertLessEqual(beta_q, old_q)
                    self.assertLessEqual(extra_q, beta_q)

    def test_gaussian_and_poisson_mixture_have_finite_monotone_histories(self):
        rng = np.random.default_rng(441)
        X = np.column_stack([np.ones(100), rng.normal(size=100)])
        cases = [
            ([ComponentSpec(GaussianFamily(), IdentityLink(), LassoPenalty(lam=0.4))],
             0.5 + X[:, 1] + rng.normal(scale=0.5, size=100)),
            ([ComponentSpec(PoissonFamily(), LogLink(), LassoPenalty(lam=0.4)) for _ in range(2)],
             rng.poisson(np.exp(0.4 + 0.3 * X[:, 1] + rng.choice([0.0, 1.0], size=100)))),
        ]
        for components, y in cases:
            with self.subTest(family=components[0].family.name):
                model = MixtureGLM(components).fit(y, X, seed=12, init="random", n_starts=2,
                                                  max_iter=40, tol=1e-4)
                result = model.result_
                self.assertTrue(np.isfinite(result.loglik))
                self.assertTrue(np.all(np.isfinite(result.history["obj"])))
                self.assertTrue(np.all(np.diff(result.history["obj"]) >= 0))
                self.assertEqual(len(result.history["start_obj"]), 2)
                self.assertEqual(len(result.history["obj"]), result.n_iter + 1)
                penalty = sum(c.penalty.value(b[1:]) for c, b in zip(components, result.betas))
                self.assertAlmostEqual(result.history["obj"][-1], result.loglik - penalty)
                np.testing.assert_allclose(result.responsibilities.sum(axis=1), 1.0)
                self.assertTrue(result.converged, result.history["start_status_code"])


if __name__ == "__main__":
    unittest.main()
