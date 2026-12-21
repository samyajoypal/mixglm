"""A cross-program ratio is only legitimate for an accepted, co-located pair."""
import unittest
from unittest.mock import patch
from pathlib import Path

from reproduction.paired_cpu import audit, run, tables


class PairedTests(unittest.TestCase):
    def test_slurm_allocation_wins_over_node_wide_affinity(self):
        cpu = min(run.os.sched_getaffinity(0))
        # A nonzero allocated ID must win even if all CPUs are visible.
        if cpu==0 and 1 in run.os.sched_getaffinity(0):
            cpu = 1
        host = run.socket.gethostname().split(".")[0]
        topology = "\n".join(f"{i},{i},0" for i in range(cpu+1))
        assignment = f"Nodes={host} CPU_IDs={cpu} Mem=6144"
        with patch.dict(run.os.environ,SLURM_JOB_ID="123"), \
                patch.object(run.subprocess,"check_output",side_effect=[assignment,topology]), \
                patch.object(run.os,"sched_getaffinity",side_effect=[set(range(cpu+1)),{cpu}]), \
                patch.object(run.os,"sched_setaffinity") as bind, \
                patch.object(run,"threadpool_info",return_value=[]):
            recorded = run.pin()
            bind.assert_called_once_with(0,{cpu})
            self.assertEqual(recorded["allocated_cpu"],cpu)

    def test_refuse_multiple_slurm_cores(self):
        with patch.dict(run.os.environ,SLURM_JOB_ID="123"), \
                patch.object(run.subprocess,"check_output",return_value="Nodes=n CPU_IDs=0-31"):
            with self.assertRaisesRegex(RuntimeError,"single local CPU"):
                run.pin()

    def test_require_the_scheduler_core_in_both_processes(self):
        meta = dict(node="n", job="1", allocated_cpu=2, cpu=2, pools=[dict(num_threads=1)])
        r = dict(node="n", cpu="2")
        with patch.object(audit.report,"read",side_effect=[meta,r]):
            self.assertEqual(audit.check_binding(Path(".")),meta)
        for py,other in [(meta,dict(r,cpu="1")), (meta,dict(r,node="other")),
                         (dict(meta,allocated_cpu=1),r), (dict(meta,pools=[dict(num_threads=2)]),r)]:
            with patch.object(audit.report,"read",side_effect=[py,other]):
                with self.assertRaises(ValueError):
                    audit.check_binding(Path("."))

    def test_pairs_not_ratios_of_marginal_medians(self):
        rows = [dict(mixglm=dict(cpu=a,passed=True,ll=1.,log_score=-1.),
                     flex=dict(cpu=b,passed=b is not None,ll=1.,log_score=-1.))
                for a,b in [(1,10),(2,4),(10,20),(1,None)]]
        summary = audit.pair(rows,"flex")
        self.assertEqual(summary["paired"],3)
        self.assertEqual(summary["seconds"],[2,10])
        self.assertEqual(summary["median_ratio"],2)
        self.assertEqual(summary["ratio_tied"],2)

    def test_count_only_denominator(self):
        rows = [dict(name="poisson_nb2",start_error="no start"),dict(name="gaussian_t")]
        summary = audit.pair(rows,"count")
        self.assertEqual((summary["planned"],summary["paired"]),(1,0))


class ArchivedComparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = tables.comparisons()

    def test_matched_simulations(self):
        for key, n in {"main": 10, "fixed": 45, "selection": 16, "count": 21}.items():
            lines = self.results[key].splitlines()
            self.assertEqual(sum(" & " in line for line in lines), n)
        expected = {"gamlss": (549, 8.94), "gamlss2": (565, 12.23),
                    "flex": (536, 8.36), "count": (209, 4.48)}
        for key, (pairs, speedup) in expected.items():
            result = self.results["overall"][key]
            self.assertEqual(result["paired"], pairs)
            self.assertEqual(result["faster"], pairs)
            self.assertEqual(result["higher"] + result["equal"] + result["lower"], pairs)
            self.assertAlmostEqual(result["median_ratio"], speedup, places=2)
            self.assertGreater(result["ratio_tied"], 1)
            self.assertGreater(self.results["regular"][key]["median_ratio"], 1)
        self.assertEqual(self.results["inference"]["mixglm"], 545)

    def test_rand_requires_five_accepted_folds(self):
        rand = self.results["rand"]
        self.assertEqual(rand["paired"]["flex"]["paired"], 0)
        self.assertEqual(set(rand["validation"]), {"mixglm", "gamlss", "gamlss2", "count"})
        for key, stats in rand["validation"].items():
            self.assertAlmostEqual(stats["log_score"], -0.667961, places=6)
            if key != "mixglm":
                self.assertEqual(rand["paired"][key]["paired"], 5)
                self.assertGreater(rand["paired"][key]["ratio"], 1)

    def test_denominators_and_prediction_differences(self):
        diag = self.results["diagnostics"]
        self.assertEqual(sum(diag["start_errors"].values()), 10)
        self.assertEqual(diag["retried"], 103)
        for key, counts in diag["programs"].items():
            failures = sum(counts["errors"].values()) + counts["nonconverged"] + counts["nonstationary"]
            self.assertEqual(counts["attempted"], counts["accepted"] + failures)
            self.assertEqual(counts["accepted"] - counts["withheld"], self.results["inference"][key])
        self.assertEqual(diag["programs"]["mixglm"]["multiple_warnings"], 9)
        comparison = self.results["by_family"]["C"]["count"]
        self.assertAlmostEqual(comparison["delta"], 0.00076608, places=8)
        self.assertAlmostEqual(comparison["mcse"], 0.00158468, places=8)
        self.assertEqual(self.results["external"]["matched"], 125)
        self.assertEqual(self.results["prediction"]["C"]["positive"], 8)
        for result in self.results["prediction"].values():
            self.assertEqual(result["brms_passed"], 1)
