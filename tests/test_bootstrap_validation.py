from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.revision.inference_study import bootstrap_validation as study
from experiments.revision.inference_study.bootstrap_report import decision
from experiments.revision.inference_study.joint_profile import ANCHOR


def example():
    return dict(restricted=dict(ll=-5., theta=ANCHOR.tolist()), unrestricted=dict(ll=-1.),
                lr=8., wald=9., reversed=False, draws=[dict(lr=8.)]*24+[dict(lr=0.)]*475,
                p_bounds=[.05, .05])


class Validation(unittest.TestCase):
    def test_cells_disjoint_and_balanced(self):
        frozen = study.plan()
        samples = frozen["tasks"]
        self.assertEqual(len(samples), 9000)
        self.assertEqual(len({t["id"] for t in samples}), 9000)
        self.assertEqual(frozen["draws"], 499)
        expected = {(n, h): 500 if h else 1000 for n in (200, 500, 1000)
                    for h in (0, -8, -4, 4, 8)}
        self.assertEqual(Counter((s["n"], s["h"]) for s in samples), expected)
        for i in range(study.SHARDS):
            part = samples[i::study.SHARDS]
            self.assertEqual(Counter(t["n"] for t in part), {200: 25, 500: 25, 1000: 25})

    def test_missing_and_tied_statistics(self):
        fit = example()
        row = dict(task={}, manifest="frozen", result=fit)
        study.check_record(row, {}, "frozen")
        self.assertTrue(decision(fit))
        fit["draws"][-1] = dict(error="score")
        fit["p_bounds"] = [.05, .052]
        study.check_record(row, {}, "frozen")
        self.assertIsNone(decision(fit))
        fit["draws"].pop()
        with self.assertRaises(ValueError):
            study.check_record(row, {}, "frozen")

    def test_resume_and_report(self):
        samples = [dict(id="smoke", n=200, h=0)]
        with TemporaryDirectory() as tmp, patch.object(study, "verify", return_value=(
                dict(tasks=samples, runtime={}), "abc")), patch.object(
                    study, "experiment", return_value=example()) as run:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                study.report(root)
            study.worker(root, 0)
            study.worker(root, 0)
            run.assert_called_once_with(samples[0], 499)
            outcome = study.report(root)["cells"][0]
            self.assertEqual(outcome["bootstrap"]["count"], 1)
            self.assertEqual(outcome["inner"]["total"], 499)
            with patch.object(study, "verify", return_value=(dict(tasks=samples), "changed")):
                with self.assertRaises(ValueError):
                    study.worker(root, 0)
