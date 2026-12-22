import unittest

import numpy as np

from experiments.revision.inference_study import balanced_design as bd
from experiments.revision.inference_study import paired_selection, selection_study, selection_summary
from experiments.revision.inference_study import profile_search as ps
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index


class ProfileSearch(unittest.TestCase):
    def test_stronger_full_mode_not_mistaken_for_bad_input(self):
        task = dict(n=500, scenario="original")
        full = "1"*38
        trial = dict(initial_ll={full: -100.}, exchanged_ll={full: -92.}, ll={full: -92.},
                     decisions={f"{step}_{rule}": full for step in ("initial", "exchange", "profile")
                                for rule in ps.RULES})
        time = dict(cpu=1., wall=1.)
        arms = dict(baseline=dict(time=time, decisions={}, issue="no full fit"),
                    profile=dict(time=time, full_time=time, full={}, full_ll=-100.,
                                 starts=dict(full=[-100.]*selection_summary.PRIMARY),
                                 decisions=trial["decisions"]))
        result = dict(arms=arms, trial=trial, decisions=trial["decisions"],
                      truth="1111"+"0"*19+"1111"+"0"*11)
        selection_summary.check(result, task, {})
        self.assertEqual(paired_selection.merged(trial["initial_ll"], trial["ll"])[full], -92.)
        trial["initial_ll"][full] = -98.
        with self.assertRaisesRegex(ValueError, "Different initial profile likelihood"):
            selection_summary.check(result, task, {})

    def test_entire_path_matches_constrained_minima(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(16, 10))
        h = x.T @ x
        b = rng.normal(size=10)
        losses = ps.path(b, np.linalg.inv(h))
        self.assertEqual(len(losses), 11)
        for key, q in losses.items():
            active = np.array(list(key)) == "1"
            u = np.zeros_like(b)
            u[active] = np.linalg.solve(h[np.ix_(active, active)], (h @ b)[active])
            self.assertAlmostEqual(q, (u-b) @ h @ (u-b))

    def test_profile_changes_match_free_optimisation_with_nuisance(self):
        rng = np.random.default_rng(290)
        ids = np.array([[1, 2, 3], [6, 7, 8]])
        for _ in range(25):
            x = rng.normal(size=(15, 11))
            h = x.T @ x
            free = rng.random(11) > .5
            free[[0, 4]] = True
            free[5] = False  # frozen nonzero nuisance value
            mask = free[ids]
            t, g = rng.normal(size=(2, 11))
            t[ids[~mask]] = 0.
            moves = ps.changes(t, g, h, free, ids, mask)
            self.assertEqual(len(moves), 9)

            def minimum(m):
                take = free.copy()
                take[ids] = m
                d = np.zeros_like(t)
                d[ids[~m]] = -t[ids[~m]]
                d[take] = np.linalg.solve(h[np.ix_(take, take)], (g-h@d)[take])
                return d @ h @ d - 2*g @ d

            for key, diff in moves.items():
                trial = (np.array(list(key)) == "1").reshape(mask.shape)
                self.assertAlmostEqual(diff, minimum(trial)-minimum(mask), places=8)

    def test_nonpositive_profile_is_not_used(self):
        ids = np.array([[1], [2]])
        self.assertFalse(ps.changes(np.zeros(3), np.ones(3), np.diag([1., 2., -1.]),
                                    np.array([True, True, False]), ids, np.array([[True], [False]])))

    def test_complete_minus_observed_is_missing_information(self):
        for name in bd.NAMES:
            beta = np.array(selection_study.design()[name]["beta"])
            x, y, comps, pi, extra = bd.draw(name, 1000, 1207, beta)
            state = dict(pi=pi, betas=list(beta), extras=extra)
            idx = _build_index(comps, x.shape[1])
            h = ps._conditional_info(x, y, comps, state, idx)
            full = vectorized_louis(X=x, y=y, components=comps, information_only=True, **state)
            missing = h-full.info
            self.assertGreater(np.trace(missing), 1)
            self.assertGreater(np.linalg.eigvalsh(missing).min(), -1e-8)
            np.testing.assert_array_equal(h[idx.beta_slices[0], idx.beta_slices[1]], 0.)

    def test_exchange_uses_new_family_with_matched_means_and_cv(self):
        comps, _, extras = bd.specification("gamma_lognormal")
        beta = np.array([[.2, .5], [.1, -.3]])
        state = dict(pi=np.array([.6, .4]), betas=beta, extras=extras)
        s = ps.exchange(comps, state)
        np.testing.assert_allclose(s["pi"], [.4, .6])
        twice = ps.exchange(comps, s)
        np.testing.assert_allclose(twice["betas"], beta)
        for k, key in enumerate(("log_shape", "log_sigma")):
            self.assertAlmostEqual(extras[k][key], twice["extras"][k][key])

    def test_design_and_intercept_only_control(self):
        d = selection_study.design()
        for name in bd.NAMES:
            self.assertLess(np.max(abs(np.array(d[name]["signal"])/bd.TARGET-1)), .05)
            for scenario in ("balanced", "null_second"):
                task = dict(dgm=name, scenario=scenario, n=500, seed=76)
                x, y, c, m = bd.sample(task, d)
                np.testing.assert_array_equal(x[:, 0], 1.)
                self.assertTrue(np.isfinite(y).all())
                self.assertEqual(m[0].sum(), 4)
                self.assertEqual((m[0] & m[1]).sum(), 2 if scenario == "balanced" else 0)
                self.assertEqual(m[1].sum(), 4 if scenario == "balanced" else 0)
                np.testing.assert_array_equal(y, bd.sample(task, d)[1])

    def test_extended_bic_and_tie_breaks(self):
        p = ps.costs(1000, 38, "ebic")
        self.assertEqual(p[0], 0.)
        self.assertAlmostEqual(p[1], np.log(1000)+2*np.log(38))
        self.assertAlmostEqual(p[-1], 38*np.log(1000))
        self.assertEqual(ps.choose({"01": -6., "10": -6.}, ps.costs(500, 2, "bic")), "01")
        with self.assertRaises(ValueError):
            ps.costs(100, 8, "wrong")
