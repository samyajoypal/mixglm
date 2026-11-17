import copy
import unittest
from unittest import mock

import numpy as np

from mixglm.em.init import (
    _kmeans_1d,
    init_parameters,
    init_tau_kmeans_y,
    init_tau_kmeans_y_scaled,
    init_tau_quantile,
)
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.poisson import PoissonFamily
from mixglm.families.student_t import StudentTFamily
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.penalties.base import NoPenalty


class InitializationAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.y = np.r_[np.linspace(-5, -3, 12), np.linspace(.2, 1.8, 12), np.linspace(5, 9, 12)]
        self.X = np.column_stack((np.ones(len(self.y)), np.sin(np.arange(len(self.y)))))
        self.offset = np.linspace(-.2, .2, len(self.y))
        self.components = [ComponentSpec(family, IdentityLink(), NoPenalty())
                           for family in (GaussianFamily(), StudentTFamily(), GaussianFamily())]

    def initialize(self, method, **kwargs):
        return init_parameters(y=self.y, X=self.X, components=self.components, init=method,
                               rng=np.random.default_rng(17), offset=self.offset, **kwargs)

    def assert_state_equal(self, left, right):
        np.testing.assert_array_equal(left.tau, right.tau)
        np.testing.assert_array_equal(left.pi, right.pi)
        np.testing.assert_array_equal(left.betas, right.betas)
        self.assertEqual(left.extras, right.extras)

    def test_none_and_identity_preserve_all_existing_init_methods(self):
        for method in ("quantile", "random", "kmeans_y", "quantile_glm", "kmeans_glm"):
            with self.subTest(method=method):
                state = self.initialize(method)
                self.assert_state_equal(state, self.initialize(method, cluster_order=None))
                self.assert_state_equal(state, self.initialize(method, cluster_order=[0, 1, 2]))

    def test_assignment_precedes_wls_and_family_specific_extra_initialization(self):
        order = [2, 0, 1]
        for method in ("quantile", "random", "kmeans_y"):
            with self.subTest(method=method):
                original = self.initialize(method)
                assigned = self.initialize(method, cluster_order=order)
                np.testing.assert_array_equal(assigned.tau, original.tau[:, order])
                np.testing.assert_allclose(assigned.pi, original.pi[order])
                for k, comp in enumerate(self.components):
                    w = original.tau[:, order[k]]
                    expected = np.linalg.solve(
                        self.X.T @ (w[:, None] * self.X) + 1e-8 * np.eye(2),
                        self.X.T @ (w * (self.y - self.offset)))
                    np.testing.assert_allclose(assigned.betas[k], expected, atol=1e-12)
                    self.assertEqual(assigned.extras[k], comp.family.initialize_extra(self.y, w))
                self.assertIn("log_sigma2", assigned.extras[0])
                self.assertIn("log_nu_m2", assigned.extras[1])

    def test_assignment_precedes_component_glm_with_original_family_slots(self):
        order = np.array([2, 1, 0])
        for method, base in (("quantile_glm", "quantile"), ("kmeans_glm", "kmeans_y")):
            expected = (init_tau_quantile(self.y, 3) if base == "quantile" else
                        init_tau_kmeans_y_scaled(self.y, 3, np.random.default_rng(17), self.components))
            before = copy.deepcopy(order)

            def component_step(**kwargs):
                return kwargs["beta_k"], kwargs["extra_k"]

            with self.subTest(method=method), \
                    mock.patch("mixglm.em.mstep.mstep_component", side_effect=component_step) as fit:
                state = self.initialize(method, cluster_order=order)
            self.assertEqual(fit.call_count, 3)
            for k, call in enumerate(fit.call_args_list):
                self.assertIs(call.kwargs["comp"], self.components[k])
                np.testing.assert_array_equal(call.kwargs["tau_k"], expected[:, order[k]])
                np.testing.assert_array_equal(call.kwargs["offset"], self.offset)
            np.testing.assert_array_equal(state.tau, expected[:, order])
            np.testing.assert_array_equal(order, before)

    def test_invalid_assignments_fail_before_initialization_or_rng_consumption(self):
        invalid = ([], [0, 1], [0, 1, 1], [-1, 0, 1], [0, 1, 3], [0., 1., 2.],
                   [False, 1, 2], ["0", "1", "2"], [[0, 1, 2]], 0)
        for order in invalid:
            rng = np.random.default_rng(17)
            before = copy.deepcopy(rng.bit_generator.state)
            with self.subTest(order=order), mock.patch("mixglm.em.mstep.mstep_component") as fit, \
                    self.assertRaisesRegex(ValueError, "cluster_order"):
                init_parameters(y=self.y, X=self.X, components=self.components, init="random",
                                rng=rng, cluster_order=order)
            fit.assert_not_called()
            self.assertEqual(rng.bit_generator.state, before)

    def test_kmeans_centers_and_responsibilities_have_canonical_order(self):
        for seed in range(10):
            for K in (1, 2, 3):
                with self.subTest(seed=seed, K=K):
                    centers, labels = _kmeans_1d(self.y, K, np.random.default_rng(seed))
                    self.assertTrue(np.all(np.diff(centers) >= 0))
                    np.testing.assert_array_equal(labels, np.argmin((self.y[:, None] - centers) ** 2, axis=1))
                    for k in range(K):
                        if np.any(labels == k):
                            self.assertAlmostEqual(centers[k], self.y[labels == k].mean())
                    tau = init_tau_kmeans_y(self.y, K, np.random.default_rng(seed))
                    np.testing.assert_array_equal(tau.argmax(axis=1), labels)
                    np.testing.assert_allclose(tau.sum(axis=1), 1.)

    def test_scaled_kmeans_orders_the_transformed_response(self):
        y = np.exp(self.y)
        components = [ComponentSpec(PoissonFamily(), LogLink(), NoPenalty())] * 3
        for seed in range(6):
            tau = init_tau_kmeans_y_scaled(y, 3, np.random.default_rng(seed), components)
            labels = tau.argmax(axis=1)
            means = [np.log1p(y[labels == k]).mean() for k in range(3) if np.any(labels == k)]
            self.assertTrue(np.all(np.diff(means) >= 0))

    def test_quantile_assignments_keep_tied_rows_exchangeable(self):
        y = np.r_[np.zeros(90), np.arange(1, 11)]
        X = np.ones((len(y), 1))
        components = [ComponentSpec(PoissonFamily(), LogLink(), NoPenalty())] * 3
        kwargs = dict(components=components, init="quantile", cluster_order=[2, 1, 0])
        state = init_parameters(y=y, X=X, rng=np.random.default_rng(7), **kwargs)
        permutation = np.random.default_rng(23).permutation(len(y))
        changed = init_parameters(y=y[permutation], X=X[permutation], rng=np.random.default_rng(7), **kwargs)
        np.testing.assert_array_equal(changed.tau, state.tau[permutation])
        np.testing.assert_allclose(state.tau.sum(axis=0), len(y) / 3)
        np.testing.assert_allclose(state.tau[:90], np.tile(state.tau[0], (90, 1)))

    def test_count_assignment_preserves_masked_offset_intercept_score(self):
        y = np.r_[np.zeros(20), np.arange(1, 17)]
        X = np.column_stack((self.X, np.arange(len(y))))
        components = [ComponentSpec(PoissonFamily(), LogLink(), NoPenalty(),
                                    coef_mask=[True, True, False])] * 3
        state = init_parameters(y=y, X=X, components=components, init="quantile",
                                rng=np.random.default_rng(7), offset=self.offset, cluster_order=[2, 0, 1])
        for k, beta in enumerate(state.betas):
            self.assertEqual(beta[2], 0.)
            np.testing.assert_allclose(state.tau[:, k] @ np.exp(X @ beta + self.offset),
                                       state.tau[:, k] @ y, rtol=1e-12)

    def test_k2_quantile_assignments_are_distinct_only_when_response_clusters_differ(self):
        for y, distinct in ((self.y, True), (np.zeros_like(self.y), False)):
            states = [init_parameters(y=y, X=self.X, components=self.components[:2], init="quantile",
                                      rng=np.random.default_rng(19), cluster_order=order)
                      for order in ([0, 1], [1, 0])]
            self.assertEqual(not np.array_equal(states[0].tau, states[1].tau), distinct)
            self.assertEqual(not np.array_equal(states[0].betas, states[1].betas), distinct)
            if not distinct:
                self.assert_state_equal(*states)


if __name__ == "__main__":
    unittest.main()
