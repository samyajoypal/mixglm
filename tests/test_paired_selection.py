import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.revision.inference_study import paired_selection as paired
from experiments.revision.inference_study import selection_study as study
from experiments.revision.inference_study import selection_summary as summary


class PairedSelection(unittest.TestCase):
    def test_stratified_orders_and_seeds(self):
        tasks = study.tasks()
        self.assertEqual(len(tasks), 7500)
        self.assertEqual(len({t["id"] for t in tasks}), len(tasks))
        counts = Counter((t["shard"], t["scenario"], t["dgm"], t["n"], tuple(t["order"]))
                         for t in tasks)
        self.assertEqual(len(counts), 7500)
        self.assertEqual({t["shard"] for t in tasks}, set(range(250)))
        self.assertEqual({tuple(t["order"]) for t in tasks},
                         {("baseline", "profile"), ("profile", "baseline")})
        study.check_streams()

    def test_baseline_failure_does_not_gate_profile(self):
        task = study.tasks(True)[0]
        design = study.design()
        def fake(name, *args):
            record = dict(starts={}, time=dict(cpu=1., wall=2.), decisions={})
            if name == "baseline":
                return dict(record, issue="incomplete path or refit")
            record["decisions"] = dict(profile_bic="1"*38, profile_ebic="1"*38)
            return dict(record, trial=dict(decisions=record["decisions"]))
        with patch.object(paired, "run_arm", side_effect=fake):
            result = paired.experiment(task, design)
        scores = summary.check(result, task, design)
        self.assertEqual(set(scores), {"profile_bic", "profile_ebic"})
        cell = summary.cell([dict(task=task, result=result)], [scores])
        self.assertEqual(cell["timings"]["pool"]["wall"]["both"]["n"], 0)
        self.assertEqual(cell["methods"]["profile_bic"]["available"], 1)
        self.assertEqual(cell["methods"]["pool_bic"]["available"], 0)

    def test_timing_pairs_not_ratios_of_marginal_means(self):
        rows = []
        for first, a, b in [("profile", 8., 1.), ("baseline", 12., 6.)]:
            arms = dict(baseline=dict(pool_time=dict(wall=a)), profile=dict(time=dict(wall=b)))
            rows.append(dict(task=dict(order=[first]),
                             result=dict(decisions=dict(pool_bic="", profile_bic=""), arms=arms)))
        result = summary.timing(rows, "pool", "wall")
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["speedup"]["median"], 5.)
        self.assertAlmostEqual(result["geometric_speedup"], 4.)
        self.assertEqual(summary.timing(rows, "pool", "wall", "baseline")["speedup"]["median"], 2.)

    def test_resume_and_reject_corrupt_checkpoint(self):
        task = study.tasks(True)[0]
        cfg = dict(tasks=[task], threads={}, shards=1)
        with TemporaryDirectory() as tmp, patch.object(study, "experiment", return_value={}) as fit:
            root = Path(tmp)
            with patch.object(summary, "check"):
                study.worker(root, cfg, "test", 0)
                study.worker(root, cfg, "test", 0)
                self.assertEqual(fit.call_count, 1)
                with self.assertRaises(ValueError):
                    study.worker(root, cfg, "changed", 0)
                path = study.checkpoint(root, task)
                path.write_bytes(path.read_bytes().replace(b'"result": {}', b'"result": {"extra": 1}'))
                with self.assertRaises(ValueError):
                    study.worker(root, cfg, "test", 0)
                self.assertEqual(fit.call_count, 1)
