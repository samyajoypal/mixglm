import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.revision.inference_study import fixed, run, report, selection
from experiments.revision.prepare_revision_inputs import encoded


class InferenceStudy(unittest.TestCase):
    def test_plans_have_disjoint_seeds_and_paired_budget_prefixes(self):
        used = set()
        for g, count, audit in (("focus", 9000, 450), ("extension", 18000, 900)):
            main = run.tasks(g)
            self.assertEqual(len(main), count)
            self.assertEqual(sum(r["audit"] for r in main), audit)
            for row in main + run.tasks(g, True):
                self.assertNotIn(row["seed"], used)
                used.add(row["seed"])

    def test_alternatives_and_component_order(self):
        for dgm in fixed.NAMES:
            for h in (0, 4, -4):
                x, y, comps, scaler, truth = fixed.generate(dgm, 200, h, 42)
                b = np.array(truth["beta_input_scale"])
                self.assertEqual(truth["families"], [c.family.name for c in comps])
                self.assertAlmostEqual((b[0]-b[1])[1:3].sum(), h/np.sqrt(200))
                self.assertTrue(np.all(x[:, 0] == 1))
                self.assertTrue(np.isfinite(y).all())
                if dgm == "gaussian_t" and h == 0:
                    np.testing.assert_allclose(b[:, 1:3], [[.575, -.625], [-.875, .825]])
                a, c = fixed.coordinates(comps, scaler)
                v = np.zeros(len(a))
                for block, raw in zip(fixed._build_index(comps, x.shape[1]).beta_slices, b):
                    v[block] = scaler.beta_to_fit_scale(raw)
                self.assertAlmostEqual(c.sum(axis=0) @ a @ v, h/np.sqrt(200))

    def test_likelihood_ratio_restricted_coordinates(self):
        seed = run.seed_for("smoke", "gaussian_t", 500)
        task = dict(dgm="gaussian_t", seed=seed, n=500, h=4, audit=False)
        data = fixed.generate("gaussian_t", 500, 4, seed)
        result = fixed.fixed(task)["primary"]
        a, c = fixed.coordinates(data[2], data[3])
        self.assertAlmostEqual(c.sum(axis=0) @ a @ result["null"]["theta"], 0.)
        self.assertLessEqual(result["null"]["ll"], result["loglik"]+1e-6)
        self.assertTrue(0 <= result["lr"] <= 1)
        self.assertTrue(0 <= result["wald"] <= 1)
        encoded(result)

    def test_mask_and_penalty_scale(self):
        x, y, comps, _, truth = fixed.generate("gaussian_t", 500, 0, 121, support=True)
        active = np.array(truth["slope_support"])
        self.assertEqual(active.shape, (2, 19))
        self.assertFalse((active[0] & active[1]).any())
        self.assertEqual(int(active.sum()), 8)
        exact = selection.metrics(np.column_stack((np.ones(2), active)), active)
        self.assertTrue(exact["exact"])
        empty = selection.metrics(np.zeros((2, 20)), active)
        self.assertEqual((empty["tp"], empty["fp"], empty["fdp"]), (0, 0, 0.))
        full = selection.best(fixed.fit_starts(x, y, comps, 121, 2), comps)
        nullcomps = selection.restricted_components(comps, [[True]+[False]*19]*2)
        null = selection.best(fixed.fit_starts(x, y, nullcomps, 121, 2), nullcomps)
        weights, g, moments = selection.freeze_scores(x, y, comps, full, null)
        np.testing.assert_allclose(weights, np.maximum(1e-8, np.sqrt(moments)))
        self.assertEqual(weights.shape, active.shape)
        ref = np.max(abs(g)/weights)
        self.assertTrue((abs(g) <= ref*weights+1e-10).all())
        self.assertTrue((abs(g) > .99*ref*weights).any())

    def test_withheld_and_paired_denominators(self):
        valid = dict(issues=[], loglik=-20., wald=.02, lr=.08, joint_truth=.4,
                     delta=1., se=.5, covered=False, reversed_distance=False)
        withheld = dict(issues=["boundary"], loglik=-1.)
        rows = [dict(primary=valid, extended=valid), dict(primary=withheld)]
        s = report.summarise_tests(rows, 200, 0)
        self.assertEqual(s["tests"]["wald"]["missing_bounds"], [.5, 1.])
        self.assertEqual(s["eligible"], 1)
        self.assertEqual(s["wald_vs_lr"]["mean"], 1.)
        self.assertEqual(s["audit"]["wald"]["decisions_changed"], 0)
        self.assertIsNone(report.rate([], 10)["rate"])
        encoded(s)

    def test_checkpoint_reuse_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"focus"
            dest.mkdir()
            plan = run.manifest("focus")
            plan.update(tasks=plan["tasks"][:3], shards=1)
            (dest/"manifest.json").write_bytes(encoded(plan))
            with (patch.object(run, "manifest", return_value=plan),
                  patch.object(report, "manifest", return_value=plan),
                  patch.object(run, "fixed", return_value={"primary": {"issues": ["boundary"]}}) as fit):
                with patch("builtins.print"):
                    run.process(dest, "focus", 0)
                    run.process(dest, "focus", 0)
                self.assertEqual(fit.call_count, len(plan["tasks"]))
                self.assertEqual(report.report(Path(d), "focus")["records"], len(plan["tasks"]))
                file = next(dest.glob("part*/*.json"))
                r = json.loads(file.read_text())
                r["manifest"] = "wrong"
                file.write_bytes(encoded(r))
                with self.assertRaises(ValueError):
                    run.process(dest, "focus", 0)
