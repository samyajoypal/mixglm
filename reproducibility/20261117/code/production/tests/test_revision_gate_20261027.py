"""Frozen v3 gate contracts; synthetic evidence only, no fitting or HPC calls."""
import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.revision import run_experiment_suite as suite


def manifest(*extra):
    return suite.build_manifest(suite.parser().parse_args([
        "freeze", "--root", "/tmp/revision-gate-unwritten", "--experiments", "support", "coverage",
        "--search-reps", "1", "--coverage-reps", "1", "--replication-justification", "unit fixture", *extra]))


def passing_evidence(m, task):
    quality = []
    certificate = {"status": "passed", "complete": True, "passed": True,
                   "residual": 1e-6, "tolerance": m["protocol"]["stationarity_tol"]}
    for budget, scheme, families, lam in sorted(suite.planned_candidates(m, task)):
        valid = 2 if task["experiment"] == "coverage" else 1
        quality.append({"budget": budget, "scheme": scheme, "families": list(families), "lambda": lam,
            "eligible": True, "status": "complete", "fit_attempted": budget,
            "fit_valid": valid, "candidate_complete": True,
            "fit_stationarity": dict(certificate), "selection_stationarity": dict(certificate),
            "fit_initialization_diversity": {"attempted": budget, "certified_attempts": valid,
                                           "distinct_certified_parameters": valid},
            "refit_cold_attempted": budget if lam else 0, "refit_cold_valid": 0,
            "refit_warm_attempted": int(lam > 0), "refit_warm_valid": int(lam > 0),
            "refit_attempted": budget + 1 if lam else 0, "refit_valid": int(lam > 0),
            "refit_start_kind": "warm" if lam else None,
            "selection_bic": 123., "selected_task": "selected-certified-start"})
    schemes = ["absolute"] if task["unpenalized_only"] else m["protocol"]["schemes"]
    rows = [{"budget": budget, "scheme": scheme, "valid_selection": True, "valid_information": True,
             "strict_family_recovery": False, "support_exact": False,
             "coverage": [{"parameter": "beta[0,0]", "valid": True, "covered": False}]
                         if task["experiment"] == "coverage" else None}
            for budget in m["protocol"]["pilot_budgets"] for scheme in schemes]
    return {"task_id": task["id"], "status": "complete", "complete": True,
            "manifest_fingerprint": suite.audit.digest(m), "has_certified_selection": True,
            "candidate_quality": quality, "rows": rows, "seconds": 2.,
            "runner_task_counts": {"new_by_phase": {"unpenalized": 10},
                                   "by_phase": {"unpenalized": 10, "refit": 10, "warm_refit": 1}},
            "start_status_counts": {"ok": 2, "timeout": 8},
            "start_stationarity_status_counts": {"passed": 2, "missing": 8}}


class ReleaseProtocolTests(unittest.TestCase):
    def test_suite_bounds_match_runner_planner_for_every_cell(self):
        m = manifest("--experiments", *suite.EXPERIMENTS, "--splits", "1")
        seen = set()
        for stage, tasks in m["tasks"].items():
            for task in tasks:
                cell = (stage, task["experiment"], task["dgm"], task["n_train"])
                if cell in seen:
                    continue
                seen.add(cell)
                args = suite.runner_args(m, task, Path("input.npz"), Path("audit"), 0, True)
                runner = suite.audit.make_manifest({}, suite.audit.settings_from_args(args), {})
                plan = suite.audit.plan(runner)
                self.assertEqual(task["start_upper_bound"], plan["single_start_task_upper_bound"])
                if stage == "pilot":
                    self.assertEqual(plan["calibration_only_task_budget"], 0)

    def test_fresh_pilot_namespace_and_unchanged_production_seeds(self):
        m = manifest()
        self.assertNotEqual(suite.VERSION, "revision-suite-1")
        for stage, tasks in m["tasks"].items():
            for task in tasks:
                old_data = suite.inputs.seed_for("revision-suite-1", m["seed"], stage,
                    task["experiment"], task["dgm"], task["n_train"], task["replication"])
                old_fit = suite.inputs.seed_for("revision-suite-1", m["seed"], stage, "fit",
                    task["experiment"], task["dgm"], task["n_train"], task["replication"])
                for key, old in (("data_seed", old_data), ("fit_seed", old_fit)):
                    if stage == "production":
                        self.assertEqual(task[key], old)
                    else:
                        self.assertNotEqual(task[key], old)
        self.assertIn("experiments/revision/run_experiment_suite.py", m["code"])
        self.assertIn("tests/test_revision_gate_20261027.py", m["code"])

    def test_pilot_budget_grid_and_runtime_defaults(self):
        m = manifest()
        p = m["protocol"]
        self.assertEqual(p["pilot_budgets"], [10])
        self.assertEqual(p["pilot_lambdas"], [0., .1, 1., 5., 20.])
        self.assertTrue(set(p["pilot_lambdas"]) <= set(p["lambdas"]))
        self.assertEqual(p["budgets"], [2, 10, 25, 50])
        self.assertEqual(p["stationarity_tol"], 1e-5)
        self.assertEqual(p["pilot_coverage_min_valid_ranking_starts"], 2)
        self.assertEqual(p["pilot_coverage_min_distinct_certified_parameters"], 2)
        self.assertIn("not independence", p["pilot_coverage_diversity"])
        self.assertNotIn("pilot_min_start_valid_fraction", p)
        self.assertEqual((p["start_timeout_seconds"], p["chunk_starts"], p["job_hours"]), (600., 256, 72))
        self.assertEqual(p["chunk_runtime_bound_seconds"] / 3600, 53.5)
        for task in m["tasks"]["pilot"]:
            args = suite.runner_args(m, task, Path("input.npz"), Path("audit"), 0, True)
            self.assertEqual(args.budgets, ["10"])
            self.assertEqual(args.pilot_starts, 3)
            self.assertEqual(args.schemes, ["absolute", "score_scaled"])
            self.assertEqual(args.lambdas, ["0.0"] if task["unpenalized_only"] else ["0.0,0.1,1.0,5.0,20.0"])
            self.assertFalse(args.min_active1)
        explicit = manifest("--start-timeout-seconds", "300", "--chunk-starts", "100", "--job-hours", "12")
        self.assertEqual(explicit["protocol"]["chunk_runtime_bound_seconds"], 38100.)


class PilotGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.m = manifest()
        tasks = self.m["tasks"]["pilot"]
        self.m["tasks"]["pilot"] = [next(t for t in tasks if t["experiment"] == name)
                                      for name in ("support", "coverage")]
        self.results = {t["id"]: passing_evidence(self.m, t) for t in self.m["tasks"]["pilot"]}
        self.histories = {key: [{"attempt": "001", "status": "complete", "seconds": 2., "new_starts": 10}]
                          for key in self.results}
        self.preflight = {"passed": True, "manifest_fingerprint": suite.audit.digest(self.m)}
        suite.write(self.root / "preflight.json", self.preflight)
        self.addCleanup(patch.stopall)
        patch.object(suite, "load_manifest", return_value=self.m).start()
        patch.object(suite, "latest_attempt", side_effect=lambda root, stage, task: self.results[task["id"]]).start()
        patch.object(suite, "runtime_history", side_effect=lambda root, stage, task, fingerprint: self.histories[task["id"]]).start()

    def support(self):
        return self.results[self.m["tasks"]["pilot"][0]["id"]]

    def coverage(self):
        return self.results[self.m["tasks"]["pilot"][1]["id"]]

    def test_one_of_ten_fit_starts_and_warm_only_refit_can_release(self):
        before = copy.deepcopy(self.results)
        result = suite.gate(self.root)
        self.assertTrue(result["passed"])
        self.assertTrue(all(c["comparison_complete"] for c in result["pilot_comparisons"].values()))
        self.assertEqual(self.results, before)
        suite.require_gate(self.root, self.m)

    def test_cold_only_refit_can_release_despite_failed_warm_start(self):
        for row in self.support()["candidate_quality"]:
            if row["lambda"]:
                row.update(refit_cold_valid=1, refit_warm_valid=0, refit_start_kind="cold")
        self.assertTrue(suite.gate(self.root)["passed"])

    def test_missing_duplicate_or_unexpected_comparator_fails_closed(self):
        original = copy.deepcopy(self.support()["candidate_quality"])
        variants = [original[:-1], original + [original[0]],
                    original[:-1] + [dict(original[-1], **{"lambda": 99.})], []]
        for rows in variants:
            with self.subTest(rows=len(rows)):
                self.support()["candidate_quality"] = rows
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)
        self.assertFalse((self.root / "gate.json").exists())

    def test_failed_or_uncertified_candidate_is_never_promoted(self):
        quality = self.support()["candidate_quality"]
        index = next(i for i, r in enumerate(quality) if r["lambda"] > 0)
        original = quality[index]
        changes = [{"eligible": False}, {"status": "inferior_refit"}, {"fit_valid": 0},
                   {"refit_warm_valid": 0, "refit_valid": 0},
                   {"fit_attempted": 9}, {"refit_warm_attempted": 0},
                   {"refit_cold_valid": None}, {"refit_valid": 10}]
        for change in changes:
            with self.subTest(change=change):
                quality[index] = dict(original, **change)
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)

    def test_canonical_candidate_flag_and_certificates_fail_closed(self):
        quality = self.support()["candidate_quality"]
        original = copy.deepcopy(quality[0])
        certificate = original["selection_stationarity"]
        certificates = [None, {}, [], True, dict(certificate, residual=1e-4),
                        dict(certificate, status="failed"), dict(certificate, passed=False),
                        dict(certificate, complete=False), dict(certificate, tolerance=1e-3),
                        dict(certificate, tolerance=1e-6), dict(certificate, residual=float("nan")),
                        dict(certificate, residual=float("inf")), dict(certificate, residual=-1.),
                        dict(certificate, residual=False), dict(certificate, tolerance=True),
                        dict(certificate, passed=1), dict(certificate, complete=1)]
        changes = [{"candidate_complete": flag} for flag in (None, False, 1, "true")]
        changes += [{field: value} for field in ("fit_stationarity", "selection_stationarity") for value in certificates]
        for change in changes:
            with self.subTest(change=change):
                quality[0] = dict(original, **change)
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)
        self.assertFalse((self.root / "gate.json").exists())

    def test_certificate_at_frozen_threshold_is_eligible(self):
        for result in self.results.values():
            for row in result["candidate_quality"]:
                for field in ("fit_stationarity", "selection_stationarity"):
                    row[field]["residual"] = self.m["protocol"]["stationarity_tol"]
        self.assertTrue(suite.gate(self.root)["passed"])

    def test_coverage_needs_two_ranking_starts_not_calibration_successes(self):
        for row in self.coverage()["candidate_quality"]:
            row["fit_valid"] = 1
        self.coverage()["calibration_valid"] = 3
        with self.assertRaisesRegex(ValueError, "gate closed"):
            suite.gate(self.root)

    def test_coverage_requires_distinct_certified_initial_parameters(self):
        quality = self.coverage()["candidate_quality"]
        original = copy.deepcopy(quality[0])
        diversity = original["fit_initialization_diversity"]
        variants = [None, {}, dict(diversity, distinct_certified_parameters=1),
                    dict(diversity, distinct_certified_parameters=2.0),
                    dict(diversity, distinct_certified_parameters=True),
                    dict(diversity, distinct_certified_parameters=3),
                    dict(diversity, certified_attempts=1), dict(diversity, attempted=9)]
        for value in variants:
            with self.subTest(diversity=value):
                quality[0] = dict(original, fit_initialization_diversity=value)
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)

    def test_diversity_is_not_an_extra_gate_for_noncoverage_candidates(self):
        for row in self.support()["candidate_quality"]:
            row["fit_initialization_diversity"] = None
        self.assertTrue(suite.gate(self.root)["passed"])

    def test_coverage_requires_selected_information_at_ranking_budget(self):
        original = copy.deepcopy(self.coverage()["rows"])
        variants = [[], [dict(original[0], valid_information=False)],
                    [dict(original[0], valid_selection=False)], [dict(original[0], budget=2)],
                    original + original]
        for rows in variants:
            with self.subTest(rows=rows):
                self.coverage()["rows"] = rows
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)

    def test_gate_ignores_winner_support_and_interval_inclusion(self):
        for result in self.results.values():
            for row in result["rows"]:
                row.update(strict_family_recovery=False, support_exact=False,
                           selected_families=["unexpected_scientific_winner"], selected_lambda=20,
                           support_counts={"true_positive": 0, "false_positive": 100})
        self.assertTrue(suite.gate(self.root)["passed"])

    def test_incomplete_task_or_wrong_manifest_blocks_release(self):
        for change in ({"complete": False}, {"manifest_fingerprint": "old-version"},
                       {"has_certified_selection": False}):
            original = copy.deepcopy(self.support())
            with self.subTest(change=change):
                self.support().update(change)
                with self.assertRaisesRegex(ValueError, "gate closed"):
                    suite.gate(self.root)
            self.results[self.m["tasks"]["pilot"][0]["id"]] = original

    def test_gate_keeps_preflight_and_evidence_binding(self):
        suite.gate(self.root)
        self.support()["candidate_quality"][0]["fit_valid"] += 1
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            suite.require_gate(self.root, self.m)
        (self.root / "preflight.json").write_text('{"passed": false}')
        with self.assertRaisesRegex(ValueError, "Preflight"):
            suite.gate(self.root)

    def test_runtime_gate_checks_earlier_chunks_not_only_last_wave(self):
        self.histories[self.m["tasks"]["pilot"][0]["id"]] = [
            {"attempt": "001", "new_starts": 1, "seconds": 100000.},
            {"attempt": "002", "new_starts": 10, "seconds": 1.}]
        self.support()["runtime_samples"] = []
        with self.assertRaisesRegex(ValueError, "Measured pilot runtime"):
            suite.gate(self.root)


class ComparisonSummaryTests(unittest.TestCase):
    def test_runner_disqualified_rows_cannot_be_reselected_or_pass_gate(self):
        m = manifest()
        task = m["tasks"]["pilot"][0]
        m["tasks"]["pilot"] = [task]
        for forged_flag in (False, True):
            with self.subTest(forged_flag=forged_flag), tempfile.TemporaryDirectory() as tmp:
                rows = passing_evidence(m, task)["candidate_quality"]
                for row in rows:
                    row["selection_stationarity"]["residual"] = .1
                table = suite.audit.ranked(rows, False)
                self.assertEqual(table["eligible_candidate_count"], 0)
                if forged_flag:
                    for row in rows:
                        row["candidate_complete"] = True
                root = Path(tmp)
                data = root / "input.npz"
                suite.write(data.with_suffix(".json"), {"evaluation_role": "test"})
                report = {"complete": True, "budgets": {"10": table}, "task_counts": {}, "records": []}
                result = suite.summarize_task(task, report, root, data, m)
                self.assertFalse(result["has_certified_selection"])
                self.assertFalse(result["comparison_complete"])
                self.assertFalse(any(row["valid_selection"] for row in result["rows"]))
                self.assertEqual(result["candidate_quality"][0]["selection_stationarity"]["residual"], .1)
                result.update(manifest_fingerprint=suite.audit.digest(m))
                suite.write(root / "preflight.json", {"passed": True, "manifest_fingerprint": suite.audit.digest(m)})
                with patch.object(suite, "load_manifest", return_value=m), patch.object(suite, "latest_attempt", return_value=result):
                    with self.assertRaisesRegex(ValueError, "gate closed"):
                        suite.gate(root)

    def test_task_summary_preserves_cold_warm_and_labels_survivors(self):
        m = manifest()
        task = m["tasks"]["pilot"][0]
        evidence = passing_evidence(m, task)
        rows = copy.deepcopy(evidence["candidate_quality"])
        rows[0].update(eligible=False, status="no_valid_fit", fit_valid=0)
        report = {"complete": True, "budgets": {"10": {"complete": True, "rows": rows}},
                  "task_counts": {"new_by_phase": {"warm_refit": 2}},
                  "records": [{"status": "timeout"}, {"status": "ok", "stationarity": {"status": "failed"}}]}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "input.npz"
            suite.write(data.with_suffix(".json"), {"evaluation_role": "test"})
            result = suite.summarize_task(task, report, Path(tmp), data, m)
        self.assertTrue(result["operational_complete"])
        self.assertFalse(result["comparison_complete"])
        self.assertEqual(result["ineligible_or_missing_candidates"], 1)
        selected = next(row for row in result["rows"] if row["scheme"] == "absolute")
        self.assertTrue(selected["valid_selection"])
        self.assertEqual(selected["selection_scope"], "eligible_survivors_only")
        positive = next(row for row in result["candidate_quality"] if row["lambda"] > 0)
        self.assertEqual((positive["refit_cold_valid"], positive["refit_cold_attempted"]), (0, 10))
        self.assertEqual((positive["refit_warm_valid"], positive["refit_warm_attempted"]), (1, 1))
        self.assertEqual((positive["refit_valid"], positive["refit_attempted"]), (1, 11))
        self.assertEqual(positive["selection_stationarity"]["tolerance"], m["protocol"]["stationarity_tol"])
        self.assertTrue(positive["candidate_complete"])
        self.assertEqual(positive["fit_initialization_diversity"]["distinct_certified_parameters"], 1)
        self.assertEqual(result["start_status_counts"], {"timeout": 1, "ok": 1})
        self.assertEqual(result["start_stationarity_status_counts"], {"missing": 1, "failed": 1})

    def test_aggregate_separates_terminal_and_comparison_complete(self):
        m = manifest()
        m["tasks"]["pilot"] = m["tasks"]["pilot"][:1]
        task = m["tasks"]["pilot"][0]
        result = passing_evidence(m, task)
        result["candidate_quality"].pop(0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "load_manifest", return_value=m), \
                patch.object(suite, "latest_attempt", return_value=result):
            output = suite.aggregate(tmp, "pilot")
            summary = suite.read(output["path"])
        row = next(c for c in summary["cells"] if c["scheme"] == "absolute")
        self.assertEqual(row["budget"], 10)
        self.assertEqual(row["operational_complete_replications"], 1)
        self.assertEqual(row["comparison_complete_replications"], 0)
        self.assertEqual(row["valid_selections_with_incomplete_comparisons"], 1)
        self.assertEqual(row["candidate_comparison_counts"]["missing_candidates"], 1)
        self.assertEqual(summary["unique_start_status_counts"]["timeout"], 8)
        self.assertEqual(summary["unique_start_counts_by_phase"]["refit"], 10)
        self.assertEqual(summary["unique_start_counts_by_phase"]["warm_refit"], 1)


class RuntimeHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.m = manifest()
        self.m["tasks"]["pilot"] = self.m["tasks"]["pilot"][:1]
        self.task = self.m["tasks"]["pilot"][0]
        self.fingerprint = suite.audit.digest(self.m)
        self.directory = self.root / "pilot" / self.task["id"]
        suite.write(self.root / "preflight.json", {"passed": True, "manifest_fingerprint": self.fingerprint})
        self.loader = patch.object(suite, "load_manifest", return_value=self.m)
        self.loader.start()
        self.addCleanup(self.loader.stop)

    def save(self, attempt, *, complete=False, seconds=2., new_starts=10, embedded=None):
        record = passing_evidence(self.m, self.task)
        record.update(attempt=attempt, stage="pilot", complete=complete,
                      status="complete" if complete else "incomplete", seconds=seconds,
                      runner_task_counts={"new_by_phase": {"unpenalized": new_starts}},
                      runtime_samples=embedded or [])
        record["sha256"] = suite.audit.digest(record)
        path = self.directory / "attempts" / f"{attempt}.json"
        suite.write(path, record)
        return path

    def interrupt(self, attempt):
        path = self.directory / "invocations" / f"{attempt}.json"
        suite.write(path, {"attempt": attempt, "task_id": self.task["id"], "stage": "pilot",
                           "manifest_fingerprint": self.fingerprint})
        return path

    def history(self):
        return suite.runtime_history(self.root, "pilot", self.task, self.fingerprint)

    def test_resume_preserves_prior_measurements_and_original_interrupted_id(self):
        old = self.save("001", seconds=100000., new_starts=1)
        killed = self.interrupt("002")
        old_bytes, killed_bytes = old.read_bytes(), killed.read_bytes()
        self.assertEqual(suite.latest_attempt(self.root, "pilot", self.task)["status"], "running_or_interrupted")
        with patch.object(suite.inputs, "prepare", return_value=self.directory / "input.npz"), \
                patch.object(suite.audit, "run_audit", return_value={"complete": True}) as runner, \
                patch.object(suite, "summarize_task", return_value=passing_evidence(self.m, self.task)):
            result = suite.execute(self.root, "pilot", 0)
            cached = suite.execute(self.root, "pilot", 0)
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(cached["attempt"], result["attempt"])
        samples = result["runtime_samples"]
        self.assertEqual([s["attempt"] for s in samples], ["001", "002", result["attempt"]])
        self.assertEqual(samples[0]["seconds"], 100000.)
        self.assertEqual(samples[1], {"attempt": "002", "status": "running_or_interrupted", "seconds": None, "new_starts": None})
        self.assertEqual(samples, self.history())
        self.assertEqual(old.read_bytes(), old_bytes)
        self.assertEqual(killed.read_bytes(), killed_bytes)
        with self.assertRaisesRegex(ValueError, "Measured pilot runtime"):
            suite.gate(self.root)

    def test_gate_derives_runtime_from_attempts_not_forged_latest_snapshot(self):
        self.save("001", seconds=100000., new_starts=1)
        self.save("002", complete=True, embedded=[])
        with self.assertRaisesRegex(ValueError, "Measured pilot runtime"):
            suite.gate(self.root)

    def test_summary_failure_keeps_known_runner_counts(self):
        report = {"complete": True, "task_counts": {"new_by_phase": {"unpenalized": 5}}}
        with patch.object(suite.inputs, "prepare", return_value=self.directory / "input.npz"), \
                patch.object(suite.audit, "run_audit", return_value=report), \
                patch.object(suite, "summarize_task", side_effect=ValueError("summary failed")):
            result = suite.execute(self.root, "pilot", 0)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.history()[0]["new_starts"], 5)
        self.assertEqual(self.history()[0]["attempt"], result["attempt"])

    def test_embedded_history_is_never_double_counted_or_trusted(self):
        self.save("001", seconds=3., embedded=[{"attempt": "invented", "seconds": 999999.}])
        self.save("002", complete=True, embedded=[{"attempt": "001", "seconds": 999999.}])
        self.assertEqual([(s["attempt"], s["seconds"]) for s in self.history()], [("001", 3.), ("002", 2.)])
        self.assertTrue(suite.gate(self.root)["passed"])

    def test_gate_keeps_unknown_interrupted_ids_and_binds_full_runtime_history(self):
        old = self.save("001")
        self.interrupt("002")
        self.save("003", complete=True)
        gate = suite.gate(self.root)
        self.assertEqual(gate["pilot_runtime_unknown_attempts"][self.task["id"]], ["002"])
        suite.require_gate(self.root, self.m)
        old.unlink()
        with self.assertRaisesRegex(ValueError, "runtime evidence changed"):
            suite.require_gate(self.root, self.m)

    def test_prior_attempt_checksum_is_verified_even_when_latest_is_complete(self):
        old = self.save("001")
        self.save("002", complete=True)
        value = suite.read(old)
        value["seconds"] = 0.
        old.write_text(suite.json.dumps(value))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            suite.gate(self.root)

    def test_runtime_records_cannot_change_attempt_identity_or_manifest(self):
        old = self.save("001")
        original = suite.read(old)
        for key, replacement in (("attempt", "other"), ("manifest_fingerprint", "other"), ("stage", "production")):
            with self.subTest(key=key):
                value = dict(original)
                value.pop("sha256")
                value[key] = replacement
                value["sha256"] = suite.audit.digest(value)
                old.write_text(suite.json.dumps(value))
                with self.assertRaises(ValueError):
                    self.history()


class PilotWaveTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, dict.fromkeys(suite.THREAD_ENV, "1")).start()

    def test_each_pilot_wave_keeps_preflight_and_each_production_wave_keeps_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite.freeze(suite.parser().parse_args(["freeze", "--root", str(root), "--experiments", "application",
                "--splits", "1", "--replication-justification", "unit fixture"]))
            completed = subprocess.run(["bash", str(ROOT / "experiments/revision/submit_revision_suite.sh"),
                "--root", str(root), "--python", sys.executable, "--array-size", "1"], text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        commands = [shlex.split(line) for line in completed.stdout.splitlines() if line.startswith("sbatch ")]
        previous = {"pilot": [], "production": []}
        preflight = gate = None
        for i, command in enumerate(commands, 1):
            job = f"DRYRUN_{i}"
            action = command[command.index("--worker") + 1]
            dep = next((arg.split("=", 1)[1] for arg in command if arg.startswith("--dependency=")), "")
            if action == "preflight":
                preflight = job
            elif action == "gate":
                gate = job
                self.assertIn("afterany:" + ":".join(previous["pilot"][-2:]), dep)
            elif action in previous:
                self.assertIn(f"afterok:{preflight if action == 'pilot' else gate}", dep)
                # Two one-element arrays per wave; each waits for both previous arrays.
                seen = previous[action]
                wave_start = len(seen) // 2 * 2
                if wave_start:
                    self.assertIn("afterany:" + ":".join(seen[wave_start - 2:wave_start]), dep)
                seen.append(job)
        self.assertGreater(len(previous["pilot"]), 2)
        self.assertIsNotNone(gate)


if __name__ == "__main__":
    unittest.main()
