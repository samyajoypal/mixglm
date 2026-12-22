import unittest

import numpy as np
from scipy.special import expit

from experiments.revision.inference_study.bootstrap_lr import (
    ANCHOR, C, NULL, QMAX, QMIN, experiment, generate, initial, library_params, objective,
    rank_bounds, simulate, vectorized_louis,
)
from experiments.revision.inference_study.bootstrap_validation import B, check_record
from experiments.revision.inference_study.bootstrap_report import summarise


class JointBootstrap(unittest.TestCase):
    def setUp(self):
        x, self.y, self.comps, sc, _ = generate("gaussian_t", 200, 0, 432445)
        self.x = x*sc.scale_ + sc.mean_

    def test_gradient_and_likelihood_in_library_coordinates(self):
        t = initial(self.x, self.y)
        for q in (QMIN, .0001, .02, .25, .6, .95, QMAX):
            t[13] = q
            _, params = library_params(t)
            r = vectorized_louis(X=self.x, y=self.y, components=self.comps,
                                 information_only=True, **params)
            value, g = objective(t, self.x, self.y)
            self.assertAlmostEqual(value, -r.loglik/len(self.y), places=9)
            # Compare the gradients after mapping q back to log(nu-2).
            g[13] *= -q*(1-q)
            np.testing.assert_allclose(g, -r.score/len(self.y), atol=1e-8)
            if .01 < q < .99:
                dt = np.zeros(14)
                dt[13] = 1e-5
                diff = (objective(t+dt, self.x, self.y)[0]-objective(t-dt, self.x, self.y)[0])/2e-5
                self.assertAlmostEqual(diff, objective(t, self.x, self.y)[1][13], places=6)

    def test_parent_uses_restricted_estimates_and_fixed_design(self):
        t = np.linspace(-1., 1., 14)
        t[2:4] = NULL + t[8:10]
        rng = np.random.default_rng(42)
        g = rng.random(len(self.x)) < expit(t[0])
        expected = np.empty(len(g))
        expected[g] = self.x[g] @ t[1:6] + np.exp(.5*t[6])*rng.normal(size=g.sum())
        expected[~g] = self.x[~g] @ t[7:12] + np.exp(t[12])*rng.standard_t(2+np.exp(t[13]), (~g).sum())
        np.testing.assert_allclose(simulate(self.x, t, np.random.default_rng(42)), expected)
        t[3] += .1
        with self.assertRaises(ValueError):
            simulate(self.x, t, rng)

    def test_reproducible_restriction_and_nested_likelihood(self):
        task = dict(n=200, h=8, seed=985131, boot_seed=56702)
        r = experiment(task, 3)
        self.assertEqual(r, experiment(task, 3))
        self.assertEqual(len(r["draws"]), 3)
        np.testing.assert_allclose(C @ r["restricted"]["theta"], NULL)
        self.assertAlmostEqual(r["lr"], 2*(r["unrestricted"]["ll"]-r["restricted"]["ll"]))
        self.assertGreaterEqual(r["lr"], 0)

    def test_ties_and_missing_draws(self):
        draws = [dict(lr=0.)]*(B-25) + [dict(lr=1.)]*24 + [dict(error="solver")]
        self.assertEqual(rank_bounds(1., draws), [.05, .052])
        self.assertEqual(rank_bounds(2., draws), [.002, .004])
        self.assertEqual(rank_bounds(0., draws), [.998, 1.])
        result = dict(lr=1., draws=draws, p_bounds=[.05, .052],
                      restricted=dict(ll=-1., theta=ANCHOR.tolist()), unrestricted=dict(ll=-.5))
        entry = dict(task={}, manifest="test", result=result)
        check_record(entry, {}, "test")
        with self.assertRaises(ValueError):
            check_record(entry, {}, "changed")
        entry["result"]["draws"] = draws[:-1]
        with self.assertRaises(ValueError):
            check_record(entry, {}, "test")

    def test_paired_analysis_retains_missing_decisions(self):
        samples = [dict(lr=7., p_bounds=[.05, .06], reversed=True, draws=[]),
                   dict(lr=8., p_bounds=[.04, .05], reversed=False, draws=[]),
                   dict(lr=9., p_bounds=[.06, .08], reversed=True, draws=[], restricted_df="upper"),
                   dict(error="score")]
        table = summarise(samples)
        self.assertEqual(table["outer"]["failed"], 1)
        self.assertEqual(table["bootstrap"]["missing_bounds"], [.25, .75])
        self.assertEqual(table["paired"]["lr"]["count"], 2)
        self.assertEqual(table["paired"]["lr_only"], 1)
        self.assertEqual(table["interior"]["unresolved"], 1)
        self.assertEqual(table["boundary"]["bootstrap"]["n"], 1)
