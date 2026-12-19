import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from mixglm.em import pem
from mixglm.em.init import InitState
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.poisson import PoissonFamily
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.model.results import MixtureGLMResult
from mixglm.penalties.base import NoPenalty


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.X = np.ones((6, 1))
        self.y = np.ones(6)
        self.components = [ComponentSpec(PoissonFamily(), LogLink())]
        self.state = dict(pi=np.ones(1), betas=[np.zeros(1)], extras=[{}])

    def fit(self, state=None, **kwargs):
        options = dict(y=self.y, X=self.X, components=self.components,
                       initial_state=self.state if state is None else state,
                       max_iter=3)
        options.update(kwargs)
        return pem.fit_pem(**options)

    def test_mapping_uses_exactly_one_start_without_initializer(self):
        with patch.object(pem, "init_parameters", side_effect=AssertionError("cold start")):
            result = self.fit(n_starts=9, init="not_a_cold_initializer")
        self.assertTrue(result.converged)
        self.assertEqual(result.n_iter, 0)
        self.assertEqual(result.history["selected_start"], [0.0])
        self.assertEqual(len(result.history["start_obj"]), 1)
        self.assertEqual(result.history["stationarity_required"], [1.0])

    def test_initstate_never_reads_even_malformed_nonfinite_tau(self):
        state = InitState(**self.state, tau=np.array([[np.nan, -9.0]]))
        result = self.fit(state)
        np.testing.assert_array_equal(result.responsibilities, np.ones((6, 1)))
        self.assertTrue(np.isnan(state.tau[0, 0]))
        restored = MixtureGLMResult.from_dict(json.loads(json.dumps(result.to_dict())))
        self.assertEqual(restored.history, result.history)

    def test_recomputes_objective_for_current_offset_and_penalty(self):
        offset = np.full(6, np.log(2.0))
        state = copy.deepcopy(self.state)
        state["betas"][0][0] = -np.log(2.0)
        state["tau"] = "not used"
        state["loglik"] = 1234567
        result = self.fit(state, offset=offset)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.history["obj"][0], -6.0)
        self.assertAlmostEqual(result.loglik, -6.0)

    def test_recomputed_responsibilities_enter_first_mixing_update(self):
        comps = self.components * 2
        state = dict(pi=np.array([0.4, 0.6]),
                     betas=[np.array([0.0]), np.array([1.0])], extras=[{}, {}],
                     tau=np.tile([1.0, 0.0], (6, 1)))
        ll, obj, tau = pem._penalized_objective(
            self.y, self.X, comps, state["pi"], state["betas"], state["extras"])
        with patch.object(pem, "mstep_component", side_effect=lambda **kw: (kw["beta_k"], kw["extra_k"])):
            result = self.fit(state, components=comps, max_iter=1)
        self.assertEqual(result.history["obj"][0], obj)
        np.testing.assert_allclose(result.pi, tau.mean(axis=0))
        _, _, final_tau = pem._penalized_objective(
            self.y, self.X, comps, result.pi, result.betas, result.extras)
        np.testing.assert_allclose(result.responsibilities, final_tau)

    def test_rejected_mutating_step_cannot_mutate_nested_input_or_retained_state(self):
        comps = [ComponentSpec(GaussianFamily(), IdentityLink())]
        extra = np.array(0.0)
        state = dict(pi=np.ones(1), betas=[np.zeros(1)], extras=[{"log_sigma2": extra}])

        def mutate(**kw):
            kw["beta_k"][:] = 999
            kw["extra_k"]["log_sigma2"][...] = 1.0
            return kw["beta_k"], kw["extra_k"]

        with patch.object(pem, "mstep_component", side_effect=mutate):
            result = self.fit(state, components=comps)
        self.assertFalse(result.converged)
        np.testing.assert_array_equal(state["betas"][0], [0.0])
        self.assertEqual(float(extra), 0.0)
        self.assertEqual(float(result.extras[0]["log_sigma2"]), 0.0)
        result.extras[0]["log_sigma2"][...] = 2.0
        self.assertEqual(float(extra), 0.0)

    def test_invalid_parameter_states_raise_without_fallback(self):
        invalid = [
            dict(pi=[0.9]), dict(pi=[np.nan]), dict(pi=[1.0, 0.0]), dict(pi=[-1.0]),
            dict(pi=[[1.0]]), dict(pi=[1.0 + 1e-8]), dict(pi=[1 + 2j]),
            dict(betas=[]), dict(betas=[[0.0, 0.0]]), dict(betas=[[[0.0]]]),
            dict(betas=[[np.inf]]), dict(extras=[]), dict(extras=[{"unexpected": 0.0}]),
        ]
        for change in invalid:
            with self.subTest(change=change), patch.object(pem, "init_parameters") as initialize:
                state = dict(self.state, **change)
                with self.assertRaises(ValueError):
                    self.fit(state)
                initialize.assert_not_called()
        for state in ({"pi": [1.0]}, object()):
            with self.subTest(state=state), self.assertRaises(ValueError):
                self.fit(state)

    def test_nuisance_keys_shapes_finiteness_and_transformed_bounds(self):
        comps = [ComponentSpec(GaussianFamily(), IdentityLink())]
        for extra in ({}, {"log_sigma2": [0.0]}, {"log_sigma2": np.nan},
                      {"log_sigma2": 30.0}, {"log_sigma2": -30.0},
                      {"log_sigma2": 0.0, "unknown": 0.0}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.fit(dict(self.state, extras=[extra]), components=comps)

    def test_masks_are_validated_not_silently_projected(self):
        for mask in ([True, False], [True, False, True]):
            comps = [ComponentSpec(PoissonFamily(), LogLink(), coef_mask=mask)]
            state = dict(self.state, betas=[np.ones(2)])
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "coef_mask"):
                self.fit(state, components=comps, X=np.ones((6, 2)))

    def test_min_pi_is_validated_not_repaired(self):
        state = dict(pi=[0.99, 0.01], betas=[[0.0], [0.0]], extras=[{}, {}])
        with self.assertRaisesRegex(ValueError, "min_pi"):
            self.fit(state, components=self.components * 2, min_pi=0.1)

    def test_nonfinite_objective_and_wrong_support_fail_as_input_errors(self):
        with self.assertRaisesRegex(ValueError, "initial_state"):
            self.fit(y=np.full(6, -1.0))
        with patch.object(pem, "_penalized_objective", return_value=(np.nan, np.nan, np.ones((6, 1)))):
            with self.assertRaisesRegex(ValueError, "initial_state"):
                self.fit()

    def test_invalid_data_and_tolerance_fail_early(self):
        for options in (dict(X=np.full((6, 1), np.nan)), dict(y=np.ones((6, 1))),
                        dict(offset=np.full(6, np.inf)), dict(stationarity_tol=0),
                        dict(stationarity_tol=np.nan)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.fit(**options)

    def test_masked_unpenalized_refit_starts_at_supplied_feasible_fit(self):
        rng = np.random.default_rng(13)
        X = np.column_stack([np.ones(60), rng.normal(size=(60, 2))])
        y = 0.3 + 0.7 * X[:, 1] + rng.normal(scale=0.5, size=60)
        components = [ComponentSpec(GaussianFamily(), IdentityLink(), NoPenalty(),
                                    coef_mask=[True, True, False])]
        state = dict(pi=[1.0], betas=[np.array([0.1, 0.3, 0.0])],
                     extras=[{"log_sigma2": 0.0}])
        _, baseline, _ = pem._penalized_objective(y, X, components, state["pi"], state["betas"], state["extras"])
        result = self.fit(state, y=y, X=X, components=components, max_iter=40)
        self.assertEqual(result.history["obj"][0], baseline)
        self.assertTrue(result.converged, result.history)
        self.assertEqual(result.betas[0][2], 0.0)
        self.assertTrue(np.all(np.diff(result.history["obj"]) >= 0))
        expected = np.linalg.lstsq(X[:, :2], y, rcond=None)[0]
        np.testing.assert_allclose(result.betas[0][:2], expected, atol=1e-5)
        self.assertLessEqual(result.history["stationarity_residual"][0], 1e-5)
        np.testing.assert_array_equal(state["betas"][0], [0.1, 0.3, 0.0])


if __name__ == "__main__":
    unittest.main()
