import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.revision.applications import continuous as c, continuous_report as report


class SurveyTests(unittest.TestCase):
    def test_application_schedule_fits_only_the_required_models(self):
        from reproduction.applications import survey_tasks

        jobs = [job for _, batch in survey_tasks() for job in batch]
        self.assertEqual(len(jobs), 4 * 14)
        self.assertEqual({j["name"] for j in jobs}, {"nhanes"})
        self.assertEqual(len({j["id"] for j in jobs}), len(jobs))
        for job in jobs:
            if len(job["families"]) == 2:
                self.assertEqual(job["starts"], 32)

    def test_schedule_and_paired_seeds(self):
        primary = list(c.jobs(Path("."), 8))
        extra = list(c.jobs(Path("."), 8, expanded=True))
        self.assertEqual((len(primary), len(extra)), (20, 36))
        for i in range(4):
            tasks = [j for j in primary+extra if j["name"] == "nhanes" and j["fold"] == i]
            self.assertEqual(len({j["fit_seed"] for j in tasks}), 1)
            self.assertEqual(len({tuple(j["families"]) for j in tasks}), 14)

    def test_locked_rows_and_validation_excluded_from_scaling(self):
        x = pd.DataFrame({"a": [1., 3., np.nan, 3., 2., np.nan, 1e5],
                          "b": [0., 1., 2., 3., 4., 1e3, 5.]})
        split = np.array([1, 1, 1, 2, 2, 0, -1])
        values = np.arange(len(x))
        with patch.object(c.data, "source", return_value=(x, values, values, split)):
            _, y, held, scaler, _ = c.data.prepare(Path("."), "nhanes", 0)
        c.data.prepare.cache_clear()
        np.testing.assert_array_equal(y, values[:5])
        np.testing.assert_array_equal(held[1], [5])
        np.testing.assert_allclose(scaler.mean_, [0., 2.3, 2.])
        self.assertAlmostEqual(held[0][0, 1]*scaler.scale_[1]+scaler.mean_[1], 2.5)

    def test_exchange_of_log_moments(self):
        for pair in combinations(c.EXPANDED, 2):
            if pair == c.data.POSITIVE:
                continue  # original Gamma-lognormal exchange matches raw moments instead
            extras = [dict(log_shape=3.) if n == "gamma" else dict(log_sigma=-2.) for n in pair]
            state = dict(pi=[.3, .7], betas=[[1., .1], [2., .2]], extras=extras)
            mask = np.array([[True], [False]])
            new, other = next(c.exchanges(c.components(pair), state, mask))
            np.testing.assert_array_equal(new, mask[::-1])
            for k, name in enumerate(pair):
                before, v = c.log_moments(pair[1-k], extras[1-k])
                after, w = c.log_moments(name, other["extras"][k])
                self.assertAlmostEqual(before+state["betas"][1-k][0], after+other["betas"][k, 0])
                self.assertAlmostEqual(v, w)

    def test_single_and_identical_components_are_selected(self):
        rng = np.random.default_rng(108)
        x = np.column_stack([np.ones(600), rng.normal(size=(600, 3))])
        for k in (1, 2):
            y = x[:, 1]+rng.normal(size=len(x))*.4
            if k == 2:
                y += rng.choice([-3., 3.], size=len(x))
            comps = c.components(["gaussian"]*k)
            fit = c.app.pair.sel.best(c.app.starts(x, y, comps, 31, 4), comps)
            result = c.search(x, y, comps, c.app.pair.state(fit), 31)
            self.assertEqual(result["decisions"]["ebic"], "100"*k)

    def test_factor_levels_count_once_and_sign_changes_do_not_recur(self):
        def model(s):
            return dict(components=[dict(active=["a=1", "a=2", "b"],
                                         coefficients={"a=1": 1, "a=2": -1, "b": s}),
                                    dict(active=["c"], coefficients={"c": -1})])
        result = report.support([model(-1), model(1)])
        self.assertEqual(result["first_only"], ["a", "b"])
        self.assertEqual(list(result["repeated_with_sign"][0]), ["a"])
