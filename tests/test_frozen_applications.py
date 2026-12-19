import unittest

import numpy as np
from scipy.special import softmax

from experiments.revision.local_pilots import application_diagnostics as diag
from experiments.revision.local_pilots import application_inference as inference
from experiments.revision.local_pilots import application_validation as v
from experiments.revision.local_pilots import count_runner, frozen_applications as f


class ApplicationTests(unittest.TestCase):
    def test_count_initialisation_swaps_means_not_types(self):
        state = dict(pi=np.array([.75, .25]), betas=[[0., 1.], [1., 0.]],
                     extras=[{}, {"log_alpha": 1.}])
        mask = np.array([[True], [False]])
        specs = f.c.components(f.PAIRS["rand"])
        target, initial = next(count_runner.count_exchange(specs, state, mask))
        np.testing.assert_array_equal(target, mask[::-1])
        np.testing.assert_allclose(initial["betas"], state["betas"][::-1])
        np.testing.assert_allclose(initial["pi"], state["pi"][::-1])
        self.assertEqual(initial["extras"][0], {})
        self.assertIn("log_alpha", initial["extras"][1])
        with self.assertRaises(ValueError):
            next(count_runner.count_exchange(specs[::-1], state, mask))

    def test_analytic_observation_scores_against_independent_densities(self):
        x = np.column_stack((np.ones(7), np.linspace(-1., 1., 7)))
        for name, pair in f.PAIRS.items():
            y = np.arange(7.) if name == "rand" else np.linspace(.7, 2., 7)
            extras = ([{}, dict(log_alpha=.5)] if name == "rand" else
                      [dict(log_sigma=-1.), dict(log_sigma=-.8)])
            comps = f.c.components(pair)
            state = dict(pi=softmax([.8, 0.]), betas=[[.1, .2], [.4, -.1]], extras=extras)
            idx = f.c.profile._build_index(comps, x.shape[1])
            point = inference.vectorized_louis(X=x, y=y, components=comps,
                                               information_only=True, **state)
            scores = inference.row_scores(x, y, comps, state, idx)
            step = 1e-5
            for col, delta in enumerate(step*np.eye(len(point.theta_hat))):
                a, b = [diag.log_terms(name, point.theta_hat+s, idx, x, y) for s in (delta, -delta)]
                np.testing.assert_allclose((a-b)/(2*step), scores[:, col], atol=1e-8)

    def test_group_sandwich_uses_sums_not_row_counts(self):
        x = np.array([[3., 1.], [-2., 3.], [-1., -4.]])
        np.testing.assert_allclose(inference.sandwich_se(x, [8, 8, 7]), [2., 8.])
        with self.assertRaises(ValueError):
            inference.sandwich_se(x, [7, 7, 7])

    def test_comparison_remains_paired_and_sample_weighted(self):
        a, b = f.PAIRS["nhanes"], f.COMPARATORS["nhanes"]
        rows = np.array([3., 1., 2.])
        scores = {a: (rows, rows, rows), b: (rows*0, rows, rows*0)}
        models, issues = {a: None, b: None}, {a: [], b: []}
        grouped = np.array([5, 6, 6])
        out = v.aggregate("nhanes", scores, models, grouped, None, issues)
        self.assertEqual(out["delta_log_score"], 2.)
        self.assertEqual(out["paired_parts"][1]["delta"], 1.5)
        del scores[b]
        self.assertIn("issue", v.aggregate("nhanes", scores, models, grouped, None, issues))
