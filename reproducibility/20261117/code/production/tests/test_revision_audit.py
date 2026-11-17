import copy
import hashlib
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from experiments.revision import run_revision_audit as audit


class RevisionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data_path = self.root / "prepared.npz"
        self.arrays = {
            "X_train": np.column_stack((np.ones(6), [-2, -1, 0, 1, 2, 3], [-1, 1, -1, 1, -1, 1])),
            "y_train": np.array([0, 1, 1, 2, 3, 4]),
            "X_test": np.array([[1, 80, 0], [1, 100, 0]], dtype=float),
            "y_test": np.array([8, 10]),
            "feature_names": np.array(["intercept", "signal", "auxiliary"]),
            "offset_train": np.linspace(0, .2, 6),
            "offset_test": np.array([.3, .4]),
        }
        self.save_data()

    def save_data(self):
        np.savez(self.data_path, **self.arrays)

    def args(self, *extra, output="output"):
        return audit.parser().parse_args([
            "--data", str(self.data_path), "--output-root", str(self.root / output),
            "--families", "poisson", "--lambdas", "0,1,2", "--budgets", "1,2",
            "--pilot-starts", "2", "--maxiter", "2", "--min-active1", *extra])

    def fake_start(self, request, data, *, progress=None):
        """Deterministic fake optimizer: raw likelihood and penalized optima differ."""
        index, k = request["start"]["index"], len(request["families"])
        p, n = data["X_train_std"].shape[1], len(data["y_train"])
        betas = np.zeros((k, p))
        if request["lam"] == 2:
            betas[:, 1] = .25
        if request["mask"] is not None:
            betas[np.asarray(request["mask"]) & (np.arange(p)[None, :] > 0)] = .1
        if request["phase"] == "penalized":
            ll, objective = -10.0 - index, -30.0 + index
        elif request["phase"] == "refit":
            ll = objective = -5.0 - index
        elif request["phase"] == "warm_refit":
            ll = objective = -5.5
        else:
            ll = objective = -20.0 + index
        extras = [{"log_alpha": -.5} if name == "nb2" else {} for name in request["families"]]
        model = {"pi": [1 / k] * k, "betas": betas.tolist(), "extras": extras,
                 "responsibilities": np.full((n, k), 1 / k).tolist(),
                 "history": {"loglik": [ll - 1, ll], "obj": [objective - 1, objective]},
                 "converged": True, "n_iter": 1, "aic": -9999 + index,
                 "bic": -9999 + index, "loglik": ll, "icl": None}
        return {"status": "ok", "converged": True, "training_finite": True,
                "stationarity": {"available": True, "status": "passed", "complete": True, "passed": True,
                                 "residual": 0.0, "tolerance": 1e-5},
                "objective": objective, "loglik": ll, "model": model, "seconds": .001,
                "support": audit.support_of(betas, request["support_threshold"]),
                "initialization": {"parameter_fingerprint": "same-initial-parameters"},
                "evaluations": {"test": {"rmse": "Infinity", "mae": "Infinity",
                                           "loglik": "-Infinity", "prediction_finite": False}}}

    def run_fake(self, args):
        with mock.patch.object(audit, "execute_single_start", side_effect=self.fake_start):
            return audit.run_audit(args)

    def test_seed_bank_is_nested_with_assignment_prefix_and_random_remainder(self):
        small, large = audit.start_bank(19, 2), audit.start_bank(19, 50)
        self.assertEqual(small, large[:2])
        self.assertEqual([s["init"] for s in large[:10]],
                         ["quantile_glm"] * 6 + ["kmeans_glm", "random"] * 2)
        self.assertEqual(sum(s["init"] == "quantile_glm" for s in large), 6)
        self.assertEqual(len({s["seed"] for s in large}), 50)
        self.assertNotEqual(large, audit.start_bank(20, 50))
        for K in (1, 2, 3, 4):
            orders = [audit.start_cluster_order(start, K) for start in large]
            self.assertEqual(orders[:2], [list(range(K)), list(reversed(range(K)))])
            self.assertTrue(all(sorted(order) == list(range(K)) for order in orders))
            self.assertEqual(orders[:2], [audit.start_cluster_order(start, K) for start in small])
            if K in (2, 3):
                self.assertEqual(len({tuple(order) for order in orders[:6]}), 2 if K == 2 else 6)
                for slot in range(K):
                    np.testing.assert_array_equal(np.bincount(np.array(orders[:6])[:, slot]),
                                                  np.full(K, 6 // K))

    def test_assignment_requests_are_family_independent_and_hash_bound(self):
        data, provenance = audit.load_data(self.data_path)
        settings = audit.settings_from_args(self.args("--families", "gaussian+student_t",
                                                     "gaussian+gaussian+student_t", "--budgets", "2,10"))
        manifest = audit.make_manifest(provenance, settings, audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "assignment-hashes", manifest, data)
        self.assertEqual(manifest["version"], "revision-audit-5")
        self.assertEqual(manifest["start_bank_protocol"], audit.START_BANK_PROTOCOL)
        for names in (["gaussian", "student_t"], ["student_t", "gaussian"], ["gaussian"] * 2,
                      ["student_t"] * 2, ["gaussian", "gaussian", "student_t"], ["gaussian"] * 3):
            for start in manifest["start_bank"]:
                request = runner.request(names, start)
                expected = manifest["cluster_orders_by_k"][str(len(names))][start["index"]]
                self.assertEqual(request["cluster_order"], expected)
                resolved = manifest["resolved_start_banks_by_k"][str(len(names))][start["index"]]
                self.assertEqual(request["start"], resolved)
                self.assertEqual(request["start"]["seed"], start["seed"])
                self.assertEqual(request["start_bank_protocol"], audit.START_BANK_PROTOCOL)
                self.assertNotEqual(audit.digest(request), audit.digest(dict(request, cluster_order=None)))
                penalized = runner.request(names, start, lam=1, scheme="score_scaled",
                                           weights=[[1, 2]] * len(names))
                refit = runner.request(names, start, mask=[[True, False, True]] * len(names))
                for other in (penalized, refit):
                    self.assertEqual(other["cluster_order"], expected)
                    self.assertEqual(other["start"], resolved)
        self.assertIsNone(audit.start_cluster_order({"index": -1, "init": "warm", "seed": None}, 3))

    def test_k_specific_methods_remove_repeated_k2_quantiles_keep_seeds_and_nesting(self):
        self.assertEqual(audit.START_BANK_PROTOCOL, "assignment-balanced-20261027-v2")
        expected = {
            1: ["quantile_glm", "kmeans_glm", "random", "kmeans_glm", "random",
                "kmeans_glm", "random", "kmeans_glm", "random", "kmeans_glm"],
            2: ["quantile_glm"] * 2 + ["kmeans_glm"] * 2 + ["random"] * 2
               + ["kmeans_glm"] * 2 + ["random"] * 2,
            3: ["quantile_glm"] * 6 + ["kmeans_glm", "random"] * 2,
        }
        template = audit.start_bank(42, 50)
        for K in (1, 2, 3):
            bank = audit.start_bank(42, 50, K=K)
            self.assertEqual([s["init"] for s in bank[:10]], expected[K])
            self.assertEqual([s["seed"] for s in bank], [s["seed"] for s in template])
            for size in (1, 2, 3, 4, 6, 10):
                self.assertEqual(audit.start_bank(42, size, K=K), bank[:size])
            self.assertEqual(bank, [audit.resolve_start(s, K) for s in template])
            self.assertEqual(bank, [audit.resolve_start(s, K) for s in bank])
        for left, right in zip(audit.start_bank(42, 50, K=2)[::2], audit.start_bank(42, 50, K=2)[1::2]):
            self.assertEqual(left["init"], right["init"])
            self.assertEqual(audit.start_cluster_order(left, 2), [0, 1])
            self.assertEqual(audit.start_cluster_order(right, 2), [1, 0])
        changed = audit.start_bank(42, 50, K=2)
        changed[0]["init"] = "random"
        self.assertEqual(template[0]["init"], "quantile_glm")

    def test_diversity_counts_duplicates_and_missing_fingerprints_without_independence_claim(self):
        runner, request, _, _ = self.bounded_adapter_fixture()
        repeated = self.fake_start(request, runner.data)
        repeated["initialization"] = {"parameter_fingerprint": "same", "fingerprint": "same-state"}
        missing = self.fake_start(request, runner.data)
        missing["initialization"] = None
        failed = copy.deepcopy(repeated)
        failed["converged"] = False
        failed["initialization"] = {"parameter_fingerprint": "other", "fingerprint": "other-state"}
        diversity = audit.initialization_diversity([
            {"record": repeated}, {"record": repeated}, {"record": missing}, {"record": failed}, None])
        self.assertEqual(diversity["attempted"], 4)
        self.assertEqual(diversity["certified_attempts"], 3)
        for label in ("parameters", "states"):
            self.assertEqual(diversity[f"distinct_{label}"], 2)
            self.assertEqual(diversity[f"distinct_certified_{label}"], 1)
            self.assertEqual(diversity[f"missing_{label}_fingerprints"], 1)
        self.assertIn("not independent", diversity["qualification"])
        self.assertEqual(audit.initialization_diversity([None])["distinct_parameters"], 0)

    def test_duplicate_certified_starts_remain_eligible_but_diversity_is_visible(self):
        result = self.run_fake(self.args("--lambdas", "0", "--schemes", "absolute", "--budgets", "2"))
        row = result["budgets"]["2"]["rows"][0]
        diversity = row["fit_initialization_diversity"]
        self.assertTrue(row["eligible"])
        self.assertEqual(diversity["certified_attempts"], 2)
        self.assertEqual(diversity["distinct_certified_parameters"], 1)
        self.assertEqual(diversity["missing_states_fingerprints"], 2)
        self.assertEqual(diversity, result["pilots"]["poisson"]["initialization_diversity"])

    def test_cli_defaults_and_comma_separated_options(self):
        args = audit.parser().parse_args(["--data", str(self.data_path), "--families", "poisson", "nb2+nb2",
                                         "--output-root", str(self.root / "out")])
        settings = audit.settings_from_args(args)
        self.assertEqual(settings["lambdas"], list(audit.DEFAULT_LAMBDAS))
        self.assertEqual(settings["budgets"], list(audit.DEFAULT_BUDGETS))
        self.assertEqual(settings["schemes"], ["absolute", "score_scaled"])
        self.assertEqual(settings["budgets"], [2])
        self.assertEqual(args.max_tasks, 32)
        self.assertEqual(settings["start_timeout_seconds"], 120.0)
        self.assertEqual(settings["solver"]["stationarity_tol"], 1e-5)
        self.assertIs(settings["solver"]["joint_polish"], True)
        self.assertEqual(settings["solver"]["polish_after"], 25)
        self.assertEqual(settings["solver"]["polish_max_iter"], 3000)
        self.assertEqual(audit.settings_from_args(self.args("--schemes", "absolute,score_scaled"))["schemes"],
                         settings["schemes"])
        for flags in (("--lambdas", "nan"), ("--budgets", "0"), ("--schemes", "unknown"),
                      ("--max-tasks", "-1"), ("--tol", "inf"), ("--pilot-starts", "0"),
                      ("--lambdas", "21"), ("--stationarity-tol", "0"),
                      ("--start-timeout-seconds", "0"), ("--start-timeout-seconds", "-1"),
                      ("--start-timeout-seconds", "inf"), ("--start-timeout-seconds", "nan")):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                audit.settings_from_args(self.args(*flags))

    def test_dry_run_does_not_fit_or_write(self):
        args = self.args("--dry-run", "--families", "poisson", "nb2", "poisson+nb2", "nb2+nb2")
        with mock.patch.object(audit, "execute_single_start") as fitting:
            result = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["pilot_tasks"], 8)
        self.assertEqual(result["cold_task_upper_bound"], 88)
        self.assertEqual(result["warm_refit_task_upper_bound"], 32)
        self.assertEqual(result["single_start_task_upper_bound"], 120)
        self.assertFalse(args.output_root.exists())

    def test_calibration_work_outside_ranking_prefix_is_counted_but_not_ranked(self):
        args = self.args("--lambdas", "0", "--schemes", "absolute", "--budgets", "2", "--pilot-starts", "3")
        result = self.run_fake(args)
        self.assertEqual(result["plan"]["calibration_task_budget"], 3)
        self.assertEqual(result["plan"]["calibration_shared_with_lambda_zero_budget"], 2)
        self.assertEqual(result["plan"]["calibration_only_task_budget"], 1)
        self.assertEqual(result["task_counts"]["unique_total"], 3)
        self.assertEqual(result["task_counts"]["calibration"], {
            "planned": 3, "attempted": 3, "new": 3, "cached": 0,
            "shared_with_lambda_zero": 2, "calibration_only": 1})
        row = result["budgets"]["2"]["rows"][0]
        self.assertEqual(row["fit_start"], 1)
        self.assertNotIn(result["pilots"]["poisson"]["selected_task"], row["fit_tasks"])
        with mock.patch.object(audit, "execute_single_start") as fit:
            resumed = audit.run_audit(args)
        fit.assert_not_called()
        self.assertEqual(resumed["task_counts"]["calibration"], dict(
            result["task_counts"]["calibration"], new=0, cached=3))
        self.assertEqual(resumed["budgets"], result["budgets"])

    def test_calibration_without_lambda_zero_is_not_hidden_in_ranking_work(self):
        result = self.run_fake(self.args("--lambdas", "1", "--schemes", "absolute",
                                         "--budgets", "1", "--pilot-starts", "2"))
        counts = result["task_counts"]["calibration"]
        self.assertEqual(counts["attempted"], 2)
        self.assertEqual(counts["shared_with_lambda_zero"], 0)
        self.assertEqual(counts["calibration_only"], 2)
        self.assertEqual(result["plan"]["calibration_only_task_budget"], 2)

    def test_candidate_completeness_is_distinct_from_terminal_failed_attempts(self):
        def partially_certified(request, data, *, progress=None):
            record = self.fake_start(request, data)
            if request["families"] == ["nb2"]:
                record["stationarity"]["passed"] = False
                record["stationarity"]["status"] = "failed"
                record["stationarity"]["residual"] = .1
            return record

        args = self.args("--families", "poisson", "nb2", "poisson+zip",
                         "--lambdas", "0", "--schemes", "absolute", "--budgets", "2")
        with mock.patch.object(audit, "execute_single_start", side_effect=partially_certified):
            result = audit.run_audit(args)
        self.assertTrue(result["complete"])
        self.assertTrue(result["attempts_terminal"])
        self.assertFalse(result["candidate_comparison_complete"])
        table = result["budgets"]["2"]
        self.assertEqual(table["candidate_count"], 2)
        self.assertEqual(table["eligible_candidate_count"], 1)
        self.assertEqual(table["excluded_candidate_count"], 1)
        self.assertEqual(table["ranking_scope"], "eligible_survivors_only")
        for row in table["rows"]:
            self.assertTrue(row["attempts_terminal"])
            self.assertFalse(row["candidate_comparison_complete"])
            self.assertEqual(row["candidate_complete"], row["families"] == ["poisson"])
            self.assertEqual(row["rank_unconstrained"], 1 if row["candidate_complete"] else None)

    def test_ranking_rechecks_selected_certificate_even_with_eligible_flag(self):
        for certificate in (None, {}, {"status": "passed", "complete": True, "passed": True,
                                      "residual": .1, "tolerance": 1e-5}):
            row = {"status": "complete", "eligible": True, "selection_stationarity": certificate}
            table = audit.ranked([row], False)
            self.assertTrue(table["attempts_terminal"])
            self.assertFalse(table["candidate_comparison_complete"])
            self.assertFalse(row["candidate_complete"])
            self.assertIsNone(row["rank_unconstrained"])

    def test_prepared_data_validates_intercepts_shapes_and_offsets(self):
        cases = [dict(X_train=np.ones((6, 2))), dict(y_train=np.ones((6, 1))),
                 dict(X_train=np.zeros((6, 3))), dict(y_test=np.array([np.nan, 1])),
                 dict(offset_train=np.ones(5)), dict(feature_names=np.array(["only_one"])),
                 dict(offsets_train=np.zeros(6))]
        original = self.arrays.copy()
        for changes in cases:
            with self.subTest(changes=tuple(changes)):
                self.arrays = dict(original, **changes)
                self.save_data()
                with self.assertRaises(ValueError):
                    audit.load_data(self.data_path)
        self.arrays = original.copy()
        self.arrays.pop("offset_test")
        self.save_data()
        with self.assertRaises(ValueError):
            audit.load_data(self.data_path)

    def test_train_only_standardization_and_truth_provenance(self):
        truth = {"families": ["zinb", "zip"], "target_score": 1000}
        self.data_path.with_suffix(".json").write_text(json.dumps(truth))
        data, provenance = audit.load_data(self.data_path)
        self.assertEqual(provenance["truth"], truth)
        self.assertEqual(data["feature_names"], ["intercept", "signal", "auxiliary"])
        self.assertAlmostEqual(data["scaler"].mean_[1], .5)
        self.assertGreater(data["X_test_std"][:, 1].mean(), 40)
        np.testing.assert_allclose(data["X_train_std"][:, 1].mean(), 0, atol=1e-15)
        np.testing.assert_array_equal(data["offset_train"], self.arrays["offset_train"])

    def test_basis_is_train_only_preserves_raw_inputs_and_never_relabels_truth(self):
        self.arrays["X_train"][:, 2] = 3 + 2 * self.arrays["X_train"][:, 1]
        self.save_data()
        truth = {"generating_beta_input_scale": [[1, 0, 4]], "active_features": [["auxiliary"]]}
        self.data_path.with_suffix(".json").write_text(json.dumps(truth))
        data, provenance = audit.load_data(self.data_path)
        self.assertEqual(data["retained_input_indices"], [0, 1])
        self.assertEqual(provenance["truth"], truth)
        self.assertEqual(provenance["truth_sha256"], audit.digest(truth))
        self.assertEqual(provenance["original_support_recovery"], "unavailable_rank_deficient_input")
        np.testing.assert_array_equal(data["X_train_input"], self.arrays["X_train"])
        np.testing.assert_array_equal(data["X_test_input"], self.arrays["X_test"])
        np.testing.assert_array_equal(data["X_test"], self.arrays["X_test"][:, [0, 1]])
        self.arrays["X_test"][:, 2] = [-100000, 100000]
        self.arrays["y_test"][:] = 999999
        self.save_data()
        self.data_path.with_suffix(".json").write_text('{"different_truth": true}')
        changed, changed_provenance = audit.load_data(self.data_path)
        self.assertEqual(changed_provenance["design_basis"], provenance["design_basis"])
        np.testing.assert_array_equal(changed["X_train_std"], data["X_train_std"])
        np.testing.assert_array_equal(changed["X_test_std"], data["X_test_std"])

    def test_broader_library_requires_explicit_unranked_scope(self):
        for family in ("exponential", "geometric"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "not a full-library comparison"):
                audit.settings_from_args(self.args("--families", "poisson", family))
        args = self.args("--families", "poisson", "exponential", "geometric", "--lambdas", "0", "--budgets", "1",
                         "--comparison-scope", "diagnostic_only", "--schemes", "absolute")
        result = self.run_fake(args)
        scope = result["plan"]["comparison_scope"]
        self.assertFalse(scope["full_library_comparison"])
        self.assertFalse(scope["ranking_enabled"])
        self.assertEqual(scope["unsupported_requested_families"], ["exponential", "geometric"])
        for row in result["budgets"]["1"]["rows"]:
            self.assertFalse(row["eligible"])
            self.assertIsNone(row["rank_unconstrained"])
            self.assertEqual(row["status"], "diagnostic_only_complete")

    def test_guarded_ten_family_scope_accepts_only_audited_default_links(self):
        expected = {"gaussian": "identity", "student_t": "identity", "skew_normal": "identity",
                    "lognormal": "identity", "poisson": "log", "nb2": "log", "zip": "log",
                    "zinb": "log", "gamma": "log", "inverse_gaussian": "log"}
        self.assertEqual(set(audit.AUDITED_STATIONARITY_FAMILIES), set(expected))
        args = self.args("--families", *expected, "--dry-run")
        with mock.patch.object(audit, "execute_single_start") as fit:
            report = audit.run_audit(args)
        fit.assert_not_called()
        self.assertFalse(args.output_root.exists())
        self.assertEqual(report["comparison_scope"]["unsupported_requested_families"], [])
        self.assertTrue(report["comparison_scope"]["ranking_enabled"])
        self.assertFalse(report["comparison_scope"]["full_library_comparison"])
        for family, link in expected.items():
            with self.subTest(family=family):
                component = audit.components_for({"families": [family], "lam": 0, "mask": None})[0]
                self.assertEqual(component.link.name, link)
        self.assertIn("domain/boundary guards required for every fit", report["production_eligibility"])

    def test_newly_audited_family_still_requires_per_fit_domain_certificate(self):
        def guarded_failure(request, data, *, progress=None):
            record = self.fake_start(request, data)
            record["stationarity"] = audit.stationarity_diagnostics({
                "stationarity_residual": [float("inf")], "stationarity_complete": [0.0],
                "stationarity_passed": [0.0], "stationarity_tolerance": [1e-5],
                "stationarity_beta_status_code": [3.0]})
            return record

        args = self.args("--families", "zip", "--lambdas", "0", "--schemes", "absolute")
        with mock.patch.object(audit, "execute_single_start", side_effect=guarded_failure):
            report = audit.run_audit(args)
        for table in report["budgets"].values():
            for row in table["rows"]:
                self.assertFalse(row["eligible"])
                self.assertEqual(row["status"], "no_valid_fit")
                self.assertEqual(row["stationarity_status"], "incomplete")
                self.assertIsNone(row["rank_unconstrained"])
        manifest = audit.read_json(args.output_root / "manifest.json")
        self.assertIn("required for every fit", manifest["policies"]["domain_boundary_guard"])

    def test_scaled_residual_metrics_remain_finite_without_clipping(self):
        metrics = audit.residual_metrics(np.zeros(3), np.array([1e304, 1e304, 1e304]))
        self.assertEqual(metrics, {"rmse": 1e304, "mae": 1e304})
        metrics = audit.residual_metrics(np.array([1.6e308, 0, 0, 0]),
                                         np.array([-1.6e308, 0, 0, 0]))
        self.assertEqual(metrics["rmse"], 1.6e308)
        self.assertEqual(metrics["mae"], 8e307)
        metrics = audit.residual_metrics(np.array([1.0, 4.0]), np.array([2.0, 2.0]))
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertEqual(metrics["mae"], 1.5)
        self.assertTrue(np.isnan(audit.residual_metrics([1], [np.inf])["rmse"]))

    def test_evaluation_reports_existing_loglink_clips_and_finite_metrics(self):
        request = {"families": ["poisson"], "lam": 0, "mask": None}
        data = {"X_test_std": np.array([[1, -701], [1, 701]]),
                "y_test": np.array([0, 1]), "offset_test": np.zeros(2)}
        result = SimpleNamespace(pi=np.ones(1), betas=[np.array([0, 1])], extras=[{}])
        evaluated = audit.evaluate(audit.components_for(request), result, data, "test")
        self.assertEqual(evaluated["loglink_clip_counts"], [{"component": 0, "lower": 1, "upper": 1}])
        self.assertEqual(evaluated["loglink_clip_total"], 2)
        self.assertTrue(evaluated["prediction_finite"])
        self.assertTrue(evaluated["metrics_finite"])
        np.testing.assert_array_equal(evaluated["mean"], np.exp(np.array([-700., 700.])))
        self.assertAlmostEqual(evaluated["rmse"] / np.exp(700), 1 / np.sqrt(2))

    def test_missing_certificate_is_not_a_zero_residual_or_a_pass(self):
        missing = audit.stationarity_diagnostics({"loglik": [0], "obj": [0]})
        self.assertEqual(missing["status"], "missing")
        self.assertIsNone(missing["residual"])
        self.assertIsNone(missing["complete"])
        self.assertIsNone(missing["passed"])
        incomplete = audit.stationarity_diagnostics({"stationarity_residual": [float("inf")],
                    "stationarity_complete": [0], "stationarity_passed": [0],
                    "stationarity_beta_status_code": [2]})
        self.assertEqual(incomplete["status"], "incomplete")
        self.assertEqual(incomplete["residual"], "Infinity")
        self.assertFalse(incomplete["complete"])
        self.assertEqual(incomplete["history"]["stationarity_beta_status_code"], [2])
        self.assertEqual(incomplete["status_codes"]["unsupported_derivative"], 2)
        def no_certificate(request, data, *, progress=None):
            record = self.fake_start(request, data)
            record["stationarity"] = missing
            return record
        with mock.patch.object(audit, "execute_single_start", side_effect=no_certificate):
            result = audit.run_audit(self.args("--lambdas", "0", "--schemes", "absolute"))
        row = result["budgets"]["2"]["rows"][0]
        self.assertFalse(row["eligible"])
        self.assertEqual(row["stationarity_status"], "missing")
        self.assertIsNone(row["stationarity_complete"])
        self.assertTrue(all(c["stationarity_status"] == "missing" for c in row["fit_certificates"]))
        def no_complete_certificate(request, data, *, progress=None):
            record = self.fake_start(request, data)
            record.update(converged=False, stationarity=incomplete)
            return record
        with mock.patch.object(audit, "execute_single_start", side_effect=no_complete_certificate):
            result = audit.run_audit(self.args("--lambdas", "0", "--schemes", "absolute", output="incomplete"))
        row = result["budgets"]["2"]["rows"][0]
        self.assertEqual(row["stationarity_status"], "incomplete")
        self.assertFalse(row["stationarity_complete"])
        self.assertFalse(row["stationarity_passed"])
        self.assertEqual(row["stationarity_residual"], "Infinity")
        self.assertFalse(row["eligible"])

    def test_resumption_cap_and_immutable_nested_rankings(self):
        args = self.args("--max-tasks", "1")
        first = self.run_fake(args)
        self.assertFalse(first["complete"])
        self.assertEqual(first["new_tasks"], 1)
        self.assertEqual(first["pilots"]["poisson"]["status"], "pending")
        self.assertFalse(list(args.output_root.glob("leaderboard-*.json")))
        manifest = args.output_root / "manifest.json"
        before = (manifest.read_bytes(), manifest.stat().st_mtime_ns)
        args.max_tasks = 3
        second = self.run_fake(args)
        self.assertLessEqual(second["new_tasks"], 3)
        args.max_tasks = None
        with mock.patch.object(audit, "execute_single_start", side_effect=self.fake_start) as fitting:
            final = audit.run_audit(args)
        self.assertEqual(fitting.call_count, final["new_tasks"])
        self.assertTrue(final["complete"])
        self.assertTrue(final["attempts_terminal"])
        self.assertTrue(final["candidate_comparison_complete"])
        self.assertEqual(before, (manifest.read_bytes(), manifest.stat().st_mtime_ns))
        table = args.output_root / "leaderboard-budget-1.json"
        before_table = (table.read_bytes(), table.stat().st_mtime_ns)
        args.max_tasks = 0
        with mock.patch.object(audit, "execute_single_start") as fitting:
            resumed = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(resumed["budgets"], final["budgets"])
        self.assertEqual(before_table, (table.read_bytes(), table.stat().st_mtime_ns))
        fresh = self.run_fake(self.args(output="fresh"))
        self.assertEqual(fresh["budgets"], final["budgets"])
        self.assertEqual({r["task_id"] for r in fresh["records"]}, {r["task_id"] for r in final["records"]})
        self.assertTrue(any(r["duplicate_initialization_of"] for r in final["records"]))

    def test_penalized_objective_selection_refit_ll_and_matched_seeds(self):
        result = self.run_fake(self.args())
        rows = result["budgets"]["2"]["rows"]
        for row in rows:
            if row["lambda"]:
                self.assertEqual(row["fit_start"], 1)  # index 0 has better raw ll and fake BIC
                self.assertEqual(row["refit_start"], 0)
                self.assertEqual(row["refit_budget"], 2)
                self.assertEqual(row["refit_attempted"], 3)
                self.assertEqual(row["refit_cold_attempted"], 2)
                self.assertEqual(row["refit_warm_attempted"], 1)
                self.assertEqual(row["refit_total_budget"], 3)
                self.assertEqual(len(row["refit_cold_certificates"]), 2)
                self.assertEqual(len(row["refit_warm_certificates"]), 1)
                self.assertEqual(row["refit_certificates"],
                                 row["refit_cold_certificates"] + row["refit_warm_certificates"])
            else:
                self.assertEqual(row["refit_budget"], 0)
                self.assertNotIn("refit_task", row)
                self.assertTrue(row["eligible"])
                self.assertEqual(row["parameter_count"], 3)  # all free, even numerically zero
        records = [audit.read_json(self.root / "output" / r["path"]) for r in result["records"]]
        for envelope in records:
            request = envelope["request"]
            if request["phase"] != "warm_refit":
                self.assertEqual(request["start"], audit.start_bank(42, 2, K=len(request["families"]))[
                    request["start"]["index"]])
            else:
                self.assertEqual(request["start"], {"index": -1, "init": "warm", "seed": None})
                self.assertEqual(request["warm_parent"]["mask_fingerprint"], audit.digest(request["mask"]))
                self.assertEqual(request["warm_parent"]["initial_state_fingerprint"], audit.digest(request["initial_state"]))
            self.assertEqual(request["solver"]["n_starts"], 1)
            self.assertTrue(request["solver"]["joint_polish"])
            self.assertEqual(request["solver"]["polish_after"], 25)
            self.assertEqual(request["solver"]["polish_max_iter"], 3000)
            if request["phase"] in {"refit", "warm_refit"}:
                self.assertEqual(request["lam"], 0)
                self.assertTrue(all(mask[0] for mask in request["mask"]))
        for scheme in ("absolute", "score_scaled"):
            small = next(r for r in result["budgets"]["1"]["rows"] if r["scheme"] == scheme and r["lambda"] == 1)
            big = next(r for r in rows if r["scheme"] == scheme and r["lambda"] == 1)
            self.assertEqual(small["fit_tasks"], big["fit_tasks"][:1])
            self.assertEqual(small["refit_tasks"], big["refit_tasks"][:1])
            self.assertNotEqual(small["refit_warm_task"], big["refit_warm_task"])

    def test_warm_task_is_separately_capped_and_checkpoint_waits_for_it(self):
        args = self.args("--lambdas", "1", "--schemes", "absolute", "--budgets", "1",
                         "--pilot-starts", "1", "--max-tasks", "3")
        first = self.run_fake(args)
        row = first["budgets"]["1"]["rows"][0]
        self.assertFalse(first["complete"])
        self.assertEqual(first["new_tasks"], 3)
        self.assertEqual(row["refit_cold_attempted"], 1)
        self.assertEqual(row["refit_warm_attempted"], 0)
        self.assertIsNone(row["refit_warm_task"])
        self.assertFalse(list(args.output_root.glob("leaderboard-*")))
        args.max_tasks = 1
        with mock.patch.object(audit, "execute_single_start", side_effect=self.fake_start) as fitting:
            complete = audit.run_audit(args)
        self.assertTrue(complete["complete"])
        self.assertEqual(fitting.call_count, 1)
        self.assertEqual(fitting.call_args.args[0]["phase"], "warm_refit")
        self.assertEqual(complete["task_counts"]["new_by_phase"], {"warm_refit": 1})
        self.assertEqual(complete["task_counts"]["cached"], 3)
        self.assertEqual(complete["task_counts"]["unique_total"], 4)
        self.assertEqual(complete["plan"]["single_start_task_upper_bound"], 4)
        table = args.output_root / "leaderboard-budget-1.json"
        before = (table.read_bytes(), table.stat().st_mtime_ns)
        args.max_tasks = 0
        with mock.patch.object(audit, "execute_single_start") as fitting:
            resumed = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(resumed["task_counts"]["cached"], 4)
        self.assertEqual(before, (table.read_bytes(), table.stat().st_mtime_ns))

    def test_warm_success_can_rescue_inferior_cold_refit_but_not_nonconvergence(self):
        for converged in (True, False):
            def outcome(request, data, *, progress=None):
                record = self.fake_start(request, data)
                if request["phase"] in {"refit", "warm_refit"}:
                    warm = request["phase"] == "warm_refit"
                    record["converged"] = converged if warm else True
                    record["loglik"] = record["objective"] = -5 if warm else -100
                return record
            args = self.args("--lambdas", "1", "--schemes", "absolute", "--budgets", "1",
                             "--pilot-starts", "1", output=str(converged))
            with self.subTest(converged=converged), \
                    mock.patch.object(audit, "execute_single_start", side_effect=outcome):
                result = audit.run_audit(args)
            row = result["budgets"]["1"]["rows"][0]
            self.assertEqual(row["refit_warm_attempted"], 1)
            self.assertEqual(row["refit_warm_valid"], int(converged))
            if converged:
                self.assertTrue(row["eligible"])
                self.assertEqual(row["refit_start_kind"], "warm")
                self.assertEqual(row["refit_task"], row["refit_warm_task"])
            else:
                self.assertFalse(row["eligible"])
                self.assertEqual(row["status"], "inferior_refit")
                self.assertIsNone(row["rank_unconstrained"])

    def test_failed_warm_attempt_is_counted_cached_and_not_retried(self):
        def fail_warm(request, data, *, progress=None):
            if request["phase"] == "warm_refit":
                return {"status": "failed", "converged": False, "training_finite": False,
                        "initialization": None, "error": "deliberate warm failure", "seconds": .01}
            return self.fake_start(request, data)
        args = self.args("--lambdas", "1", "--schemes", "absolute", "--budgets", "1",
                         "--pilot-starts", "1")
        with mock.patch.object(audit, "execute_single_start", side_effect=fail_warm):
            result = audit.run_audit(args)
        row = result["budgets"]["1"]["rows"][0]
        self.assertTrue(result["complete"])
        self.assertEqual(result["new_tasks"], 4)
        self.assertEqual(row["refit_attempted"], 2)
        self.assertEqual(row["refit_warm_valid"], 0)
        self.assertEqual(row["refit_start_kind"], "cold")
        self.assertTrue(row["eligible"])
        with mock.patch.object(audit, "execute_single_start") as fitting:
            resumed = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(resumed["new_tasks"], 0)
        self.assertEqual(resumed["budgets"], result["budgets"])

    def test_warm_cache_key_binds_parent_record_baseline_mask_and_initial_state(self):
        data, provenance = audit.load_data(self.data_path)
        manifest = audit.make_manifest(provenance, audit.settings_from_args(self.args()), audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "hashes", manifest, data)
        request = runner.request(["poisson"], manifest["start_bank"][0], lam=1)
        record = self.fake_start(request, data)
        record["model"]["betas"] = [[.3, .1, .7]]
        selected = {"task_id": "parent", "record_fingerprint": audit.digest(record),
                    "request": request, "record": record}
        mask = [[True, True, False]]
        hashes = set()
        variants = [selected, dict(selected, task_id="different-parent"),
                    dict(selected, record_fingerprint="different-record")]
        altered = copy.deepcopy(selected)
        altered["record"]["model"]["betas"][0][1] = .2
        variants.append(altered)
        for parent in variants:
            baseline = audit.masked_baseline(parent, data, mask)
            request = runner.request(["poisson"], {"index": -1, "init": "warm", "seed": None},
                                     mask=mask, baseline=baseline)
            hashes.add(audit.digest(request))
            self.assertEqual(request["warm_parent"]["baseline_fingerprint"], baseline["fingerprint"])
            self.assertEqual(request["warm_parent"]["initial_state_fingerprint"],
                             audit.digest(request["initial_state"]))
            self.assertEqual(request["initial_state"]["betas"][0][2], 0)
        self.assertEqual(len(hashes), len(variants))
        baseline = audit.masked_baseline(selected, data, mask)
        with self.assertRaisesRegex(ValueError, "matching feasible baseline"):
            runner.request(["poisson"], {"index": -1}, mask=[[True, False, False]], baseline=baseline)

    def test_primary_keeps_intercept_only_and_ignores_test_outcomes(self):
        result = self.run_fake(self.args())
        for row in result["budgets"]["2"]["rows"]:
            self.assertTrue(row["eligible"])
            self.assertIsNotNone(row["rank_unconstrained"])
            self.assertFalse(row["test_metrics"]["prediction_finite"])
            if row["lambda"] == 1:
                self.assertEqual(row["support"]["active_counts"], [0])
                self.assertIsNone(row["rank_min_active1"])
                self.assertEqual(row["parameter_count"], 1)
            elif row["lambda"] == 2:
                self.assertIsNotNone(row["rank_min_active1"])
        capped = self.run_fake(self.args("--refit-budget-cap", "1", output="capped"))
        self.assertTrue(all(r["refit_budget"] <= 1 for r in capped["budgets"]["2"]["rows"]))

    def test_invalid_and_nonconverged_starts_cannot_win(self):
        request = {"start": {"index": 0}}
        good = {"status": "ok", "converged": True, "training_finite": True, "objective": -20, "loglik": -10,
                "stationarity": {"status": "passed", "complete": True, "passed": True, "residual": 0, "tolerance": 1e-5}}
        variants = [dict(good, converged=False, objective=999), dict(good, training_finite=False),
                    dict(good, objective=float("nan")), dict(good, status="failed"),
                    dict(good, stationarity={}), dict(good, stationarity={"complete": False, "passed": True}),
                    dict(good, stationarity={"complete": True, "passed": False}),
                    dict(good, stationarity={"complete": True, "passed": True, "residual": "Infinity", "tolerance": 1e-5}),
                    dict(good, stationarity={"complete": True, "passed": True, "residual": None, "tolerance": 1e-5})]
        envelopes = [{"request": request, "record": v} for v in variants]
        chosen = {"request": {"start": {"index": 2}}, "record": good}
        self.assertIs(audit.best_start(envelopes + [chosen, None], "objective"), chosen)
        self.assertIsNone(audit.best_start(envelopes, "loglik"))

    def test_masked_baseline_zeroes_omitted_slopes_without_mutating_selected_fit(self):
        from mixglm.families.poisson import PoissonFamily

        data, provenance = audit.load_data(self.data_path)
        manifest = audit.make_manifest(provenance, audit.settings_from_args(self.args()), audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "baseline", manifest, data)
        request = runner.request(["poisson"], manifest["start_bank"][0], lam=1)
        record = self.fake_start(request, data)
        record["model"]["betas"] = [[.3, 1e-6, .7]]
        selected = {"task_id": "chosen", "request": request, "record": record}
        before = copy.deepcopy(selected)
        baseline = audit.masked_baseline(selected, data, [[True, False, True]])
        self.assertEqual(baseline["betas_fit_scale"], [[.3, 0, .7]])
        self.assertEqual(selected, before)
        expected = PoissonFamily().loglik_component(
            data["y_train"], np.exp(data["X_train_std"] @ np.array([.3, 0, .7]) + data["offset_train"]), {}).sum()
        self.assertAlmostEqual(baseline["loglik"], expected)

    def test_refit_guard_excludes_inferior_fits_but_allows_numerical_tolerance(self):
        from mixglm.families.poisson import PoissonFamily

        baseline_ll = PoissonFamily().loglik_component(
            self.arrays["y_train"], np.exp(self.arrays["offset_train"]), {}).sum()
        allowed_loss = 1e-8 * (1 + abs(baseline_ll))
        for label, loss in (("inferior", 1.0), ("roundoff", allowed_loss / 2)):
            def refit_result(request, data, *, progress=None):
                record = self.fake_start(request, data)
                if request["phase"] in {"refit", "warm_refit"}:
                    value = float(baseline_ll - loss - max(0, request["start"]["index"]))
                    record.update(loglik=value, objective=value)
                    record["model"].update(loglik=value, history={"obj": [value], "loglik": [value]})
                return record

            args = self.args("--lambdas", "1", "--schemes", "absolute", "--budgets", "2", output=label)
            with self.subTest(label=label), mock.patch.object(audit, "execute_single_start", side_effect=refit_result):
                result = audit.run_audit(args)
                row = result["budgets"]["2"]["rows"][0]
                self.assertAlmostEqual(row["refit_baseline_loglik"], baseline_ll)
                self.assertAlmostEqual(row["refit_loglik_gap"], -loss)
                self.assertEqual(row["refit_baseline"]["source_task"], row["fit_task"])
                self.assertEqual(row["refit_attempted"], 3)
                if label == "inferior":
                    self.assertEqual(row["status"], "inferior_refit")
                    self.assertFalse(row["eligible"])
                    self.assertIsNone(row["rank_unconstrained"])
                else:
                    self.assertEqual(row["status"], "complete")
                    self.assertTrue(row["eligible"])
                    self.assertEqual(row["rank_unconstrained"], 1)

    def test_distinct_pilot_weights_keep_component_indices_across_lambdas(self):
        args = self.args("--families", "nb2+poisson", "--schemes", "score_scaled",
                         "--lambdas", "1,2", "--budgets", "1", "--pilot-starts", "1")
        result = self.run_fake(args)
        pilot = result["pilots"]["nb2+poisson"]
        self.assertNotEqual(pilot["weights"][0], pilot["weights"][1])
        for entry in result["records"]:
            request = entry["request"]
            if request["phase"] == "penalized":
                components = audit.components_for(request)
                self.assertEqual([c.family.name for c in components], ["nb2", "poisson"])
                for index, component in enumerate(components):
                    self.assertEqual(component.penalty.weights, tuple(pilot["weights"][index]))
                    self.assertEqual(pilot["components"][index]["component"], index)

    def test_frozen_train_scores_logged_once_and_reused_after_resume(self):
        args = self.args("--score-floor", "10")
        with mock.patch.object(audit, "execute_single_start", side_effect=self.fake_start), \
                mock.patch.object(audit, "pilot_scores", wraps=audit.pilot_scores) as scoring:
            result = audit.run_audit(args)
            resumed = audit.run_audit(args)
        self.assertEqual(scoring.call_count, 1)
        pilot = result["pilots"]["poisson"]
        self.assertEqual(pilot, resumed["pilots"]["poisson"])
        self.assertEqual(pilot["status"], "ready")
        component = pilot["components"][0]
        self.assertEqual(component["effective_size"], 6)
        self.assertEqual(component["weights"][1], args.score_floor)
        self.assertTrue(component["floored"][1])
        self.assertEqual(np.asarray(component["raw_scores"]).shape, (6, 2))
        np.testing.assert_allclose(component["raw_second_moments"],
                                   np.mean(np.asarray(component["raw_scores"])**2, axis=0))
        for item in result["records"]:
            request = item["request"]
            if request["scheme"] == "score_scaled":
                self.assertEqual(request["weights"], pilot["weights"])
        data, _ = audit.load_data(self.data_path)
        selected = audit.read_json(args.output_root / "starts" / f"{pilot['selected_task']}.json")
        data["y_test"][:] = 99999
        data["X_test_std"][:] = -99999
        unchanged = audit.pilot_scores(selected, data, args.score_floor)
        self.assertEqual(unchanged["weights"], pilot["weights"])
        np.testing.assert_allclose(component["score_eta"], self.arrays["y_train"] - np.exp(self.arrays["offset_train"]))

    def test_rank_deficient_design_is_reduced_before_fit_and_lambda_zero_df(self):
        self.arrays["X_train"][:, 2] = .0137
        self.save_data()
        args = self.args("--lambdas", "0")
        result = self.run_fake(args)
        self.assertTrue(result["complete"])
        for row in result["budgets"]["2"]["rows"]:
            self.assertTrue(row["eligible"])
            self.assertEqual(row["parameter_count"], 2)
            self.assertEqual(row["basis_dimension"], 2)
        args.dry_run = True
        report = audit.run_audit(args)
        self.assertEqual(report["input_design_check"]["status"], "blocked_design")
        self.assertEqual(report["design_check"]["status"], "design_pass_only")
        self.assertEqual(report["retained_input_indices"], [0, 1])

    def test_pilot_error_blocks_only_positive_scaled_candidates(self):
        with mock.patch.object(audit, "execute_single_start", side_effect=self.fake_start), \
                mock.patch.object(audit, "pilot_scores", side_effect=NotImplementedError("no analytic block")):
            result = audit.run_audit(self.args())
        self.assertTrue(result["complete"])
        self.assertEqual(result["pilots"]["poisson"]["status"], "score_error")
        for row in result["budgets"]["2"]["rows"]:
            if row["scheme"] == "score_scaled" and row["lambda"] > 0:
                self.assertEqual(row["status"], "blocked_pilot")
            else:
                self.assertTrue(row["eligible"])

    def test_failures_are_cached_retained_and_not_retried(self):
        failed = {"status": "failed", "training_finite": False, "converged": False,
                  "model": None, "initialization": None, "error": "deliberate failure", "seconds": .01}
        args = self.args("--schemes", "absolute", "--lambdas", "0")
        with mock.patch.object(audit, "execute_single_start", return_value=failed) as fitting:
            result = audit.run_audit(args)
            self.assertEqual(fitting.call_count, 2)
        with mock.patch.object(audit, "execute_single_start") as fitting:
            resumed = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertTrue(resumed["complete"])
        self.assertTrue(all(r["status"] == "no_valid_fit" for r in result["budgets"]["2"]["rows"]))
        envelope = audit.read_json(args.output_root / result["records"][0]["path"])
        self.assertEqual(envelope["record"]["error"], "deliberate failure")

    def test_known_nonidentifiable_candidates_are_rejected_without_tasks(self):
        args = self.args("--families", "poisson+zip", "nb2+zinb", "zip+zinb")
        with mock.patch.object(audit, "execute_single_start") as fitting:
            result = audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(result["new_tasks"], 0)
        self.assertTrue(all(r["status"] == "rejected_identifiability" for r in result["budgets"]["2"]["rows"]))

    def test_cache_fingerprint_mismatch_fails_closed(self):
        args = self.args("--max-tasks", "1")
        result = self.run_fake(args)
        path = args.output_root / result["records"][0]["path"]
        damaged = audit.read_json(path)
        damaged["record"]["loglik"] = 9000
        path.write_bytes(audit.encoded(damaged))
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Cache fingerprint"), \
                mock.patch.object(audit, "execute_single_start") as fitting:
            audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(before, path.read_bytes())

    def test_pilot_fingerprint_mismatch_fails_closed(self):
        args = self.args("--max-tasks", "2")
        self.run_fake(args)
        path = next((args.output_root / "pilots").glob("*.json"))
        damaged = audit.read_json(path)
        damaged["weights"][0][0] = 9999
        path.write_bytes(audit.encoded(damaged))
        with self.assertRaisesRegex(ValueError, "Pilot fingerprint"):
            self.run_fake(args)

    def test_manifest_rejects_changed_settings_data_metadata_and_code(self):
        args = self.args("--max-tasks", "0")
        self.run_fake(args)
        for change in (dict(tol=.01), dict(seed=9), dict(budgets=["1", "3"]),
                       dict(start_timeout_seconds=30.0)):
            altered = copy.copy(args)
            for key, value in change.items():
                setattr(altered, key, value)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
                self.run_fake(altered)
        changed_code = dict(audit.code_snapshot(), **{"synthetic-change.py": "changed"})
        with mock.patch.object(audit, "code_snapshot", return_value=changed_code), \
                self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
            self.run_fake(args)
        self.data_path.with_suffix(".json").write_text('{"truth": "changed"}')
        with self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
            self.run_fake(args)
        self.data_path.with_suffix(".json").unlink()
        self.arrays["y_test"][0] += 1
        self.save_data()
        with self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
            self.run_fake(args)

    def test_old_version_cache_is_immutable_and_requires_new_root(self):
        args = self.args("--max-tasks", "0")
        args.output_root.mkdir()
        manifest = args.output_root / "manifest.json"
        old = audit.encoded({"version": "revision-audit-2", "historical": "do not overwrite"})
        manifest.write_bytes(old)
        before = manifest.stat().st_mtime_ns
        with mock.patch.object(audit, "execute_single_start") as fitting, \
                self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
            audit.run_audit(args)
        fitting.assert_not_called()
        self.assertEqual(manifest.read_bytes(), old)
        self.assertEqual(manifest.stat().st_mtime_ns, before)
        self.assertFalse((args.output_root / "starts").exists())

    def test_atomic_write_failure_preserves_old_file_and_cleans_temporary(self):
        path = self.root / "progress.json"
        path.write_bytes(b"old")
        with mock.patch.object(audit.os, "replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            audit.atomic_bytes(path, b"new")
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual(list(self.root.glob(".pending-*")), [])

    def test_strict_json_preserves_nonfinite_failures_and_rejects_ambiguous_metadata(self):
        value = audit.encoded({"bad": np.array([np.nan, np.inf, -np.inf])})
        self.assertEqual(json.loads(value)["bad"], ["NaN", "Infinity", "-Infinity"])
        path = self.root / "invalid.json"
        for content in ('{"x":NaN}', '{"x":1,"x":2}'):
            path.write_text(content)
            with self.assertRaises(ValueError):
                audit.read_json(path)

    def test_real_single_start_adapter_with_mock_optimizer(self):
        from mixglm.em.init import InitState
        from mixglm.families.poisson import PoissonFamily
        from mixglm.model.results import MixtureGLMResult

        data, provenance = audit.load_data(self.data_path)
        settings = audit.settings_from_args(self.args())
        manifest = audit.make_manifest(provenance, settings, audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "adapter", manifest, data)
        request = runner.request(["poisson"], manifest["start_bank"][1], lam=2,
                                 scheme="score_scaled", weights=[[1.5, 2]])
        beta = np.array([.2, .1, 0])
        ll = float(PoissonFamily().loglik_component(data["y_train"],
                   np.exp(data["X_train_std"] @ beta + data["offset_train"]), {}).sum())
        initial = InitState(np.array([1.0]), [beta], [{}], np.ones((6, 1)))
        result = MixtureGLMResult(True, 1, ll, 0, 0, None, np.array([1.0]), [beta], [{}],
                                 np.ones((6, 1)), {"obj": [ll - 1, ll - .3], "loglik": [ll - 1, ll],
                                                  "stationarity_residual": [1e-7],
                                                  "stationarity_complete": [1.0],
                                                  "stationarity_passed": [1.0],
                                                  "stationarity_tolerance": [1e-5]})
        with mock.patch("mixglm.em.init.init_parameters", return_value=initial) as init, \
                mock.patch("mixglm.em.pem.fit_pem", return_value=result) as fit:
            record = audit.execute_single_start(request, data)
        self.assertTrue(audit.valid(record))
        self.assertEqual(record["model"]["betas"], [beta.tolist()])
        self.assertEqual(record["model"]["history"], result.history)
        self.assertEqual(record["support"]["active_counts"], [1])
        self.assertIsNotNone(record["initialization"]["fingerprint"])
        self.assertEqual(fit.call_args.kwargs["seed"], request["start"]["seed"])
        self.assertEqual(fit.call_args.kwargs["cluster_order"], request["cluster_order"])
        self.assertEqual(init.call_args.kwargs["cluster_order"], request["cluster_order"])
        self.assertEqual(record["initialization"]["cluster_order"], request["cluster_order"])
        self.assertEqual(fit.call_args.kwargs["n_starts"], 1)
        self.assertTrue(fit.call_args.kwargs["joint_polish"])
        self.assertEqual(fit.call_args.kwargs["polish_after"], 25)
        self.assertEqual(fit.call_args.kwargs["polish_max_iter"], 3000)
        np.testing.assert_array_equal(fit.call_args.kwargs["X"], data["X_train_std"])
        np.testing.assert_array_equal(init.call_args.kwargs["offset"], data["offset_train"])
        self.assertEqual(fit.call_args.kwargs["components"][0].penalty.weights, (1.5, 2.0))
        np.testing.assert_allclose(record["evaluations"]["test"]["mean"],
                                   np.exp(data["X_test_std"] @ beta + data["offset_test"]))
        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=RuntimeError("fit broke")):
            failed = audit.execute_single_start(request, data)
        self.assertFalse(audit.valid(failed))
        self.assertIn("fit broke", failed["error"])
        self.assertIsNotNone(failed["initialization"])

    def test_warm_adapter_uses_feasible_state_without_replaying_initializer(self):
        from mixglm.model.results import MixtureGLMResult

        data, provenance = audit.load_data(self.data_path)
        manifest = audit.make_manifest(provenance, audit.settings_from_args(self.args()), audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "warm-adapter", manifest, data)
        parent_request = runner.request(["poisson"], manifest["start_bank"][0], lam=1)
        parent = {"task_id": "parent", "request": parent_request,
                  "record": self.fake_start(parent_request, data)}
        parent["record"]["model"]["betas"] = [[.2, .1, 1e-6]]
        mask = [[True, True, False]]
        baseline = audit.masked_baseline(parent, data, mask)
        request = runner.request(["poisson"], {"index": -1, "init": "warm", "seed": None},
                                 mask=mask, baseline=baseline)
        state = baseline["initial_state"]
        ll = baseline["loglik"]
        result = MixtureGLMResult(True, 0, ll, 0, 0, None, np.array(state["pi"]),
                                 [np.array(b) for b in state["betas"]], state["extras"], np.array(state["tau"]),
                                 {"obj": [ll], "loglik": [ll], "stationarity_residual": [0.0],
                                  "stationarity_complete": [1.0], "stationarity_passed": [1.0],
                                  "stationarity_tolerance": [1e-5], "stationarity_required": [1]})
        before = copy.deepcopy(request)
        with mock.patch("mixglm.em.init.init_parameters") as init, \
                mock.patch("mixglm.em.pem.fit_pem", return_value=result) as fit:
            record = audit.execute_single_start(request, data)
        init.assert_not_called()
        self.assertEqual(request, before)
        self.assertTrue(audit.valid(record))
        self.assertNotIn("init", fit.call_args.kwargs)
        self.assertNotIn("seed", fit.call_args.kwargs)
        self.assertNotIn("cluster_order", fit.call_args.kwargs)
        self.assertIsNone(request["cluster_order"])
        self.assertEqual(fit.call_args.kwargs["n_starts"], 1)
        self.assertEqual(fit.call_args.kwargs["stationarity_tol"], 1e-5)
        supplied = fit.call_args.kwargs["initial_state"]
        np.testing.assert_array_equal(supplied.betas, [[.2, .1, 0]])
        np.testing.assert_array_equal(supplied.tau, state["tau"])
        self.assertEqual(record["initialization"]["fingerprint"], baseline["initial_state_fingerprint"])
        self.assertEqual(record["stationarity"]["status"], "passed")
        self.assertEqual(record["stationarity"]["residual"], 0)
        self.assertEqual(record["coefficient_coordinates"]["retained_input_indices"], [0, 1, 2])
        self.assertEqual(record["coefficient_coordinates"]["input_dimension"], 3)
        result.converged = False
        with mock.patch("mixglm.em.init.init_parameters") as init, \
                mock.patch("mixglm.em.pem.fit_pem", return_value=result):
            nonconverged = audit.execute_single_start(request, data)
        init.assert_not_called()
        self.assertFalse(audit.valid(nonconverged))
        self.assertFalse(nonconverged["converged"])

    def test_real_solver_replays_reversed_assignment_with_frozen_polish(self):
        from dataclasses import asdict
        from mixglm.em.init import init_parameters

        runner, _, _, _ = self.bounded_adapter_fixture(seconds=10)
        request = runner.request(["poisson", "nb2"], runner.manifest["start_bank"][1])
        initialized = []

        def capture_initialization(**kwargs):
            state = init_parameters(**kwargs)
            initialized.append(audit.plain(asdict(state)))
            return state

        with mock.patch("mixglm.em.pem.init_parameters", side_effect=capture_initialization) as initialize:
            record = audit.execute_single_start(request, runner.data)
        self.assertEqual(record["status"], "ok", record.get("error"))
        self.assertEqual(initialize.call_count, 1)
        self.assertEqual(initialize.call_args.kwargs["cluster_order"], [1, 0])
        self.assertEqual(record["initialization"]["state"], initialized[0])
        self.assertEqual(record["initialization"]["fingerprint"], audit.digest(initialized[0]))
        self.assertEqual(request["solver"]["stationarity_tol"], 1e-5)
        self.assertTrue(request["solver"]["joint_polish"])
        self.assertEqual(request["solver"]["polish_after"], 25)
        self.assertEqual(request["solver"]["polish_max_iter"], 3000)

    def bounded_adapter_fixture(self, seconds=.15):
        from mixglm.em.init import InitState
        from mixglm.model.results import MixtureGLMResult

        data, provenance = audit.load_data(self.data_path)
        settings = audit.settings_from_args(self.args("--start-timeout-seconds", str(seconds)))
        manifest = audit.make_manifest(provenance, settings, audit.code_snapshot())
        runner = audit.AuditRunner(self.root / "bounded", manifest, data)
        request = runner.request(["poisson"], manifest["start_bank"][0])
        beta, tau = np.zeros(3), np.ones((6, 1))
        initial = InitState(np.ones(1), [beta], [{}], tau)
        result = MixtureGLMResult(True, 1, -20., 0, 0, None, np.ones(1), [beta], [{}], tau,
                                 {"obj": [-21., -20.], "loglik": [-21., -20.],
                                  "stationarity_residual": [0.0], "stationarity_complete": [1.0],
                                  "stationarity_passed": [1.0], "stationarity_tolerance": [1e-5]})
        return runner, request, initial, result

    def assert_alarm_idle(self, handler):
        self.assertIs(signal.getsignal(signal.SIGALRM), handler)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0., 0.))
        self.assertNotIn(signal.SIGALRM, signal.sigpending())

    def test_bounded_seed_namespace_survives_protocol_version_bumps(self):
        before = audit.start_bank(42, 50)
        expected = [int.from_bytes(hashlib.sha256(f"revision-audit-3:start:42:{i}".encode()).digest()[:8],
                                   "big") for i in range(50)]
        self.assertEqual([s["seed"] for s in before], expected)
        with mock.patch.object(audit, "VERSION", "future-cache-protocol"):
            self.assertEqual(audit.start_bank(42, 50), before)
            self.assertEqual(audit.start_bank(42, 2), before[:2])

    def test_bounded_code_snapshot_supports_relative_cprofile_file(self):
        before = audit.code_snapshot()
        relative = os.path.relpath(audit.__file__)
        self.assertFalse(Path(relative).is_absolute())
        with mock.patch.object(audit, "__file__", relative):
            self.assertEqual(audit.code_snapshot(), before)

    def test_bounded_initialization_timeout_prevents_solver_and_restores_alarm(self):
        runner, request, initial, _ = self.bounded_adapter_fixture(.05)
        handler = signal.getsignal(signal.SIGALRM)

        def slow_init(**kwargs):
            time.sleep(2)
            return initial

        started = time.monotonic()
        with mock.patch("mixglm.em.init.init_parameters", side_effect=slow_init), \
                mock.patch("mixglm.em.pem.fit_pem") as fit:
            record = audit.execute_single_start(request, runner.data)
        self.assertLess(time.monotonic() - started, 1.5)
        fit.assert_not_called()
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["timeout_stage"], "initializing")
        self.assertTrue(record["timed_out"])
        self.assertGreaterEqual(record["initialization_seconds"], .04)
        self.assertFalse(audit.valid(record))
        self.assert_alarm_idle(handler)

    def test_bounded_fit_uses_remaining_initialization_budget_and_escapes_fallback(self):
        runner, request, initial, _ = self.bounded_adapter_fixture(.2)
        handler = signal.getsignal(signal.SIGALRM)
        remaining, swallowed = [], []

        def slow_init(**kwargs):
            time.sleep(.08)
            return initial

        def slow_fit(**kwargs):
            remaining.append(signal.getitimer(signal.ITIMER_REAL)[0])
            try:
                time.sleep(2)
            except Exception:
                swallowed.append(True)

        started = time.monotonic()
        with mock.patch("mixglm.em.init.init_parameters", side_effect=slow_init), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=slow_fit):
            record = audit.execute_single_start(request, runner.data)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(swallowed, [])
        self.assertEqual(len(remaining), 1)
        self.assertGreater(remaining[0], 0)
        self.assertLess(remaining[0], .15)
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["timeout_stage"], "fitting")
        self.assertIsNotNone(record["initialization"])
        self.assertFalse(record["converged"])
        self.assertFalse(record["training_finite"])
        self.assert_alarm_idle(handler)

    def test_bounded_deadline_restores_custom_handler_and_mask_on_all_exits(self):
        original = signal.getsignal(signal.SIGALRM)
        handler = lambda signum, frame: None
        signal.signal(signal.SIGALRM, handler)
        self.addCleanup(signal.signal, signal.SIGALRM, original)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        for failure in (None, RuntimeError("mock solver"), KeyboardInterrupt()):
            with self.subTest(failure=failure):
                try:
                    with audit.StartDeadline(.5):
                        if failure is not None:
                            raise failure
                except BaseException as exc:
                    self.assertIs(exc, failure)
                self.assert_alarm_idle(handler)
                self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), mask)
        runner, request, initial, _ = self.bounded_adapter_fixture()
        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=RuntimeError("solver exploded")):
            record = audit.execute_single_start(request, runner.data)
        self.assertEqual(record["status"], "failed")
        self.assertIn("solver exploded", record["error"])
        self.assert_alarm_idle(handler)

    def test_bounded_deadline_restores_alarm_if_enter_unblocking_raises(self):
        handler = signal.getsignal(signal.SIGALRM)
        original = signal.pthread_sigmask
        raised = False

        def unblock_and_raise(how, mask):
            nonlocal raised
            result = original(how, mask)
            if how == signal.SIG_SETMASK and not raised:
                raised = True
                raise audit.StartTimeout("expiry during enter")
            return result

        with mock.patch.object(signal, "pthread_sigmask", side_effect=unblock_and_raise), \
                self.assertRaises(audit.StartTimeout):
            with audit.StartDeadline(.5):
                self.fail("entry should have expired")
        self.assert_alarm_idle(handler)

    def test_bounded_deadline_drains_own_pending_alarm_before_restoring_handler(self):
        handler = signal.getsignal(signal.SIGALRM)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        with audit.StartDeadline(1):
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
            # ITIMER_REAL is process-directed and may be delivered through a
            # BLAS thread even while this thread blocks SIGALRM. Queue the
            # signal to this thread specifically to exercise the drain branch.
            signal.pthread_kill(threading.get_ident(), signal.SIGALRM)
            self.assertIn(signal.SIGALRM, signal.sigpending())
        self.assert_alarm_idle(handler)
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), mask)

    def test_bounded_process_alarm_with_worker_restores_both_thread_masks(self):
        handler = signal.getsignal(signal.SIGALRM)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        ready, stop = threading.Event(), threading.Event()
        worker_masks = []

        def worker():
            worker_masks.append(signal.pthread_sigmask(signal.SIG_BLOCK, set()))
            ready.set()
            stop.wait(2)
            worker_masks.append(signal.pthread_sigmask(signal.SIG_BLOCK, set()))

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(ready.wait(1))
            with self.assertRaises(audit.StartTimeout):
                with audit.StartDeadline(.02) as deadline:
                    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                    # Python may deliver the timeout here via another thread,
                    # or check() raises it if the OS left our signal pending.
                    time.sleep(.04)
                    deadline.check()
            self.assert_alarm_idle(handler)
            self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), mask)
        finally:
            stop.set()
            thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(worker_masks), 2)
        self.assertEqual(worker_masks[0], worker_masks[1])

    def test_bounded_late_python_alarm_cannot_interrupt_timer_cleanup(self):
        handler = signal.getsignal(signal.SIGALRM)
        original = signal.setitimer
        delivered = []

        def disarm_with_late_delivery(which, seconds, *args):
            if seconds == 0:
                delivered.append(True)
                deadline._alarm(signal.SIGALRM, None)
            return original(which, seconds, *args)

        with mock.patch.object(signal, "setitimer", side_effect=disarm_with_late_delivery):
            with audit.StartDeadline(.5) as deadline:
                pass
        self.assertEqual(delivered, [True])
        self.assert_alarm_idle(handler)

    def test_bounded_existing_real_timer_is_refused_without_modification(self):
        runner, request, _, _ = self.bounded_adapter_fixture()
        handler = signal.getsignal(signal.SIGALRM)
        signal.setitimer(signal.ITIMER_REAL, 10., .75)
        try:
            with mock.patch("mixglm.em.init.init_parameters") as init, \
                    mock.patch("mixglm.em.pem.fit_pem") as fit:
                record = audit.execute_single_start(request, runner.data)
            self.assertEqual(record["status"], "deadline_unavailable")
            self.assertIn("already active", record["error"])
            init.assert_not_called()
            fit.assert_not_called()
            remaining, interval = signal.getitimer(signal.ITIMER_REAL)
            self.assertGreater(remaining, 9.)
            self.assertEqual(interval, .75)
            self.assertIs(signal.getsignal(signal.SIGALRM), handler)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def test_bounded_worker_thread_refuses_without_touching_process_timer(self):
        runner, request, _, _ = self.bounded_adapter_fixture()
        handler = signal.getsignal(signal.SIGALRM)
        records = []
        with mock.patch("mixglm.em.init.init_parameters") as init, \
                mock.patch("mixglm.em.pem.fit_pem") as fit:
            thread = threading.Thread(target=lambda: records.append(audit.execute_single_start(request, runner.data)))
            thread.start()
            thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        init.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(records[0]["status"], "deadline_unavailable")
        self.assertIn("main thread", records[0]["error"])
        self.assert_alarm_idle(handler)

    def test_bounded_blocked_or_pending_alarm_is_not_consumed(self):
        handler = signal.getsignal(signal.SIGALRM)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            for pending in (False, True):
                if pending:
                    signal.raise_signal(signal.SIGALRM)
                with self.subTest(pending=pending), self.assertRaises(audit.DeadlineUnavailable):
                    with audit.StartDeadline(.05):
                        self.fail("blocked/pending alarm must be refused")
                self.assertEqual(signal.SIGALRM in signal.sigpending(), pending)
                self.assertIs(signal.getsignal(signal.SIGALRM), handler)
                self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0., 0.))
        finally:
            if signal.SIGALRM in signal.sigpending():
                signal.sigwait({signal.SIGALRM})
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    def test_bounded_prediction_timeouts_and_errors_never_change_train_eligibility(self):
        runner, request, initial, result = self.bounded_adapter_fixture(.08)
        for split in ("train", "test"):
            for timeout in (True, False):
                def evaluate(components, fitted, data, current):
                    if current == split:
                        if timeout:
                            time.sleep(2)
                        raise ValueError("prediction only")
                    return {"prediction_finite": False, "rmse": float("inf")}

                with self.subTest(split=split, timeout=timeout), \
                        mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                        mock.patch("mixglm.em.pem.fit_pem", return_value=result), \
                        mock.patch.object(audit, "evaluate", side_effect=evaluate):
                    record = audit.execute_single_start(request, runner.data)
                self.assertTrue(audit.valid(record))
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["evaluation_status"], "timeout" if timeout else "failed")
                self.assertEqual(record["timed_out"], timeout)
                self.assertTrue(record["evaluation_errors"])
                if timeout:
                    self.assertEqual(record["timeout_stage"], f"evaluating_{split}")

    def test_bounded_progress_visible_during_fit_and_timeout_cache_is_immutable(self):
        _, _, initial, _ = self.bounded_adapter_fixture()
        args = self.args("--start-timeout-seconds", ".08", "--max-tasks", "1",
                         "--lambdas", "0", "--schemes", "absolute", "--budgets", "2")
        snapshots = []

        def slow_fit(**kwargs):
            snapshot = audit.read_json(args.output_root / "progress.json")
            snapshots.append(snapshot)
            current = snapshot["current_task"]
            self.assertEqual(snapshot["status"], "running")
            self.assertFalse(snapshot["complete"])
            self.assertEqual(current["stage"], "fitting")
            self.assertEqual(current["phase"], "unpenalized")
            self.assertEqual(current["start_timeout_seconds"], .08)
            self.assertEqual(current["start"]["index"], len(snapshots) - 1)
            self.assertGreater(current["started_at_unix"], 0)
            self.assertFalse((args.output_root / current["path"]).exists())
            self.assertEqual(len(list((args.output_root / "starts").glob("*.json"))), len(snapshots) - 1)
            time.sleep(2)

        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=slow_fit):
            first = audit.run_audit(args)
            self.assertFalse(first["complete"])
            self.assertFalse(list(args.output_root.glob("leaderboard-*")))
            second = audit.run_audit(args)
        self.assertEqual(len(snapshots), 2)
        self.assertTrue(second["complete"])
        self.assertEqual(second["new_tasks"], 1)
        self.assertEqual(second["task_counts"]["cached"], 1)
        self.assertEqual(snapshots[1]["records"][0]["status"], "timeout")
        manifest = audit.read_json(args.output_root / "manifest.json")
        self.assertEqual(manifest["settings"]["start_timeout_seconds"], .08)
        self.assertEqual(manifest["start_seed_namespace"], "revision-audit-3")
        for entry in second["records"]:
            envelope = audit.read_json(args.output_root / entry["path"])
            self.assertEqual(envelope["record_fingerprint"], audit.digest(envelope["record"]))
            self.assertEqual(envelope["request"]["start_timeout_seconds"], .08)
            self.assertEqual(entry["status"], "timeout")
            self.assertEqual(entry["timeout_stage"], "fitting")
            self.assertFalse(audit.valid(envelope["record"]))
        snapshot = audit.read_json(args.output_root / "progress.json")
        self.assertIsNone(snapshot["current_task"])
        self.assertEqual(snapshot["last_task"]["status"], "timeout")
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns)
                  for p in args.output_root.rglob("*") if p.is_file() and p.name not in {"progress.json", ".audit.lock"}}
        args.max_tasks = 0
        with mock.patch("mixglm.em.init.init_parameters") as init, mock.patch("mixglm.em.pem.fit_pem") as fit:
            resumed = audit.run_audit(args)
        init.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(resumed["new_tasks"], 0)
        self.assertEqual(resumed["budgets"], second["budgets"])
        for path, value in before.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), value)

    def test_bounded_interruption_checkpoints_before_propagating_and_resumes(self):
        _, _, initial, _ = self.bounded_adapter_fixture()
        args = self.args("--pilot-starts", "1", "--budgets", "1", "--lambdas", "0", "--schemes", "absolute")
        handler = signal.getsignal(signal.SIGALRM)
        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            audit.run_audit(args)
        self.assert_alarm_idle(handler)
        progress = audit.read_json(args.output_root / "progress.json")
        self.assertEqual(progress["status"], "interrupted")
        self.assertIsNone(progress["current_task"])
        self.assertEqual(progress["last_task"]["stage"], "fitting")
        path = next((args.output_root / "starts").glob("*.json"))
        self.assertEqual(audit.read_json(path)["record"]["status"], "interrupted")
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        args.max_tasks = 0
        with mock.patch.object(audit, "execute_single_start") as fit:
            resumed = audit.run_audit(args)
        fit.assert_not_called()
        self.assertTrue(resumed["complete"])
        self.assertFalse(resumed["budgets"]["1"]["rows"][0]["eligible"])
        self.assertEqual(before, (path.read_bytes(), path.stat().st_mtime_ns))

    def test_bounded_missing_or_unknown_statuses_cannot_pass_or_rank(self):
        runner, request, _, _ = self.bounded_adapter_fixture()
        good = self.fake_start(request, runner.data)
        for status in (None, "", "unknown", "timeout", "interrupted"):
            for field in ("record", "stationarity"):
                record = copy.deepcopy(good)
                target = record if field == "record" else record["stationarity"]
                if status is None:
                    target.pop("status")
                else:
                    target["status"] = status
                with self.subTest(status=status, field=field):
                    self.assertFalse(audit.valid(record))
            row = {"eligible": True, "status": status, "selection_bic": 0}
            table = audit.ranked([row], False)
            self.assertFalse(table["complete"])
            self.assertIsNone(row["rank_unconstrained"])
        missing = copy.deepcopy(good)
        missing["stationarity"].pop("status")
        self.assertEqual(audit.certificate_fields(missing)["stationarity_status"], "missing")

    def test_bounded_immutable_checkpoint_creation_never_replaces_racing_file(self):
        path = self.root / "immutable.json"

        def racing_writer(source, destination):
            Path(destination).write_bytes(b"other immutable checkpoint")
            raise FileExistsError

        with mock.patch.object(audit.os, "link", side_effect=racing_writer), \
                self.assertRaisesRegex(ValueError, "Immutable artifact mismatch"):
            audit.atomic_bytes(path, b"new", immutable=True)
        self.assertEqual(path.read_bytes(), b"other immutable checkpoint")
        self.assertEqual(list(self.root.glob(".pending-*")), [])

    def test_bounded_warm_refit_timeout_never_replays_initialization(self):
        from dataclasses import asdict

        runner, request, initial, _ = self.bounded_adapter_fixture(.04)
        request.update(phase="warm_refit", start={"index": -1, "init": "warm", "seed": None},
                       mask=[[True, False, False]], initial_state=audit.plain(asdict(initial)))
        before = copy.deepcopy(request)

        def slow_fit(**kwargs):
            self.assertIn("initial_state", kwargs)
            time.sleep(2)

        with mock.patch("mixglm.em.init.init_parameters") as init, \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=slow_fit):
            record = audit.execute_single_start(request, runner.data)
        init.assert_not_called()
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["timeout_stage"], "fitting")
        self.assertEqual(request, before)
        self.assertEqual(record["initialization"]["fingerprint"], audit.digest(request["initial_state"]))

    def test_bounded_elapsed_check_rejects_result_after_delayed_signal_delivery(self):
        runner, request, initial, result = self.bounded_adapter_fixture(.02)

        def slow_fit(**kwargs):
            time.sleep(.04)
            return result

        # Simulate a native routine returning after the deadline without an
        # interrupting Python handler; elapsed-time validation still rejects it.
        with mock.patch.object(audit.StartDeadline, "_alarm", return_value=None), \
                mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", side_effect=slow_fit), \
                mock.patch.object(audit, "evaluate") as evaluate:
            record = audit.execute_single_start(request, runner.data)
        evaluate.assert_not_called()
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["timeout_stage"], "fitting")
        self.assertFalse(audit.valid(record))

    def test_bounded_train_validation_timeout_is_not_a_prediction_timeout(self):
        runner, request, initial, result = self.bounded_adapter_fixture(.04)

        def slow_validation(history):
            time.sleep(2)

        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", return_value=result), \
                mock.patch.object(audit, "stationarity_diagnostics", side_effect=slow_validation), \
                mock.patch.object(audit, "evaluate") as evaluate:
            record = audit.execute_single_start(request, runner.data)
        evaluate.assert_not_called()
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["timeout_stage"], "validating_train")
        self.assertFalse(record["training_finite"])
        self.assertFalse(audit.valid(record))

    def test_bounded_unknown_cached_status_is_retained_but_never_selected(self):
        args = self.args("--pilot-starts", "1", "--budgets", "1", "--lambdas", "0", "--schemes", "absolute")

        def missing_status(request, data, *, progress=None):
            record = self.fake_start(request, data)
            record.pop("status")
            return record

        with mock.patch.object(audit, "execute_single_start", side_effect=missing_status):
            first = audit.run_audit(args)
        self.assertFalse(first["budgets"]["1"]["rows"][0]["eligible"])
        self.assertEqual(first["records"][0]["status"], "missing")
        with mock.patch.object(audit, "execute_single_start") as fit:
            second = audit.run_audit(args)
        fit.assert_not_called()
        self.assertEqual(first["budgets"], second["budgets"])

    def test_bounded_live_progress_has_all_stages_and_clears_current_task(self):
        _, _, initial, result = self.bounded_adapter_fixture()
        args = self.args("--pilot-starts", "1", "--budgets", "1", "--lambdas", "0", "--schemes", "absolute")
        stages = []
        original = audit.atomic_bytes

        def observe(path, content, **kwargs):
            original(path, content, **kwargs)
            if Path(path).name == "progress.json":
                snapshot = audit.read_json(path)
                if snapshot.get("current_task"):
                    stages.append(snapshot["current_task"]["stage"])
                elif snapshot.get("last_task"):
                    self.assertTrue((args.output_root / snapshot["last_task"]["path"]).exists())

        with mock.patch("mixglm.em.init.init_parameters", return_value=initial), \
                mock.patch("mixglm.em.pem.fit_pem", return_value=result), \
                mock.patch.object(audit, "atomic_bytes", side_effect=observe):
            report = audit.run_audit(args)
        self.assertEqual(stages, ["starting", "initializing", "fitting", "validating_train",
                                  "evaluating_train", "evaluating_test"])
        self.assertIsNone(report["current_task"])
        self.assertEqual(report["last_task"]["status"], "ok")

    def test_large_warm_state_stays_in_checkpoint_not_catalog_or_live_progress(self):
        runner, parent_request, _, _ = self.bounded_adapter_fixture()
        parent = {"task_id": "parent", "request": parent_request,
                  "record": self.fake_start(parent_request, runner.data)}
        baseline = audit.masked_baseline(parent, runner.data, [[True, True, True]])
        # Oversized replay payload for an I/O-only test; no solver consumes it.
        baseline["initial_state"]["tau"] = [[1.0] for _ in range(20000)]
        baseline["initial_state_fingerprint"] = audit.digest(baseline["initial_state"])
        baseline.pop("fingerprint")
        baseline["fingerprint"] = audit.digest(baseline)
        request = runner.request(["poisson"], {"index": -1, "init": "warm", "seed": None},
                                 mask=baseline["mask"], baseline=baseline)
        before = copy.deepcopy(request)
        snapshots = []
        original_write = audit.atomic_bytes

        def observe(path, content, **kwargs):
            original_write(path, content, **kwargs)
            if Path(path).name == "progress.json":
                snapshots.append(audit.read_json(path))

        def mocked_fit(request, data, *, progress=None):
            progress("fitting")
            record = self.fake_start(request, data)
            if request["initial_state"] is not None:
                state = request["initial_state"]
                record["initialization"].update(state=state, fingerprint=audit.digest(state))
            return record

        with mock.patch.object(audit, "atomic_bytes", side_effect=observe), \
                mock.patch.object(audit, "execute_single_start", side_effect=mocked_fit):
            envelope = runner.get(request)
            runner.get(runner.request(["poisson"], runner.manifest["start_bank"][1]))
        task_id = audit.digest(request)
        entry = runner.records[task_id]
        self.assertEqual(request, before)
        self.assertEqual(entry["request_fingerprint"], task_id)
        self.assertEqual(entry["initialization_fingerprint"], baseline["initial_state_fingerprint"])
        self.assertEqual(entry["request"], {
            **{key: value for key, value in request.items() if key != "initial_state"},
            "initial_state_fingerprint": audit.digest(request["initial_state"]), "initial_state_omitted": True})
        self.assertEqual(entry["request"]["warm_parent"], request["warm_parent"])
        self.assertNotIn("model", entry)
        path = runner.root / entry["path"]
        saved = audit.read_json(path)
        self.assertEqual(saved, envelope)
        self.assertEqual(saved["request"], before)
        self.assertEqual(saved["record"]["initialization"]["state"], request["initial_state"])
        self.assertEqual(saved["record_fingerprint"], audit.digest(saved["record"]))
        immutable = (path.read_bytes(), path.stat().st_mtime_ns)

        resumed = audit.AuditRunner(runner.root, runner.manifest, runner.data, max_tasks=0)
        with mock.patch.object(audit, "execute_single_start") as fit, \
                mock.patch.object(audit, "atomic_bytes", side_effect=observe):
            self.assertEqual(resumed.get(request), saved)
            resumed.write_progress(status="between_tasks")
        fit.assert_not_called()
        self.assertEqual(resumed.records[task_id], entry)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), immutable)
        self.assertTrue(any(s["current_task"] and s["records"] for s in snapshots))
        for snapshot in snapshots:
            serialized = audit.encoded(snapshot)
            self.assertLess(len(serialized), 15000)
            for key in ("initial_state", "tau", "responsibilities", "model", "request", "stationarity"):
                self.assertNotIn(f'"{key}":'.encode(), serialized)
            for item in snapshot["records"]:
                if item["task_id"] == task_id:
                    self.assertEqual(item["warm_parent"], request["warm_parent"])
                    self.assertEqual(item["initial_state_fingerprint"], baseline["initial_state_fingerprint"])

    def test_row_baseline_omits_only_replay_state_on_every_refit_return(self):
        original_baseline = audit.masked_baseline
        for outcome in ("pending", "no_valid_refit", "inferior_refit", "complete"):
            full_baselines = []

            def capture_baseline(*args, **kwargs):
                baseline = original_baseline(*args, **kwargs)
                full_baselines.append(baseline)
                return baseline

            def fitting(request, data, *, progress=None):
                record = self.fake_start(request, data)
                if request["phase"] in {"refit", "warm_refit"}:
                    if outcome == "no_valid_refit":
                        record.update(status="failed", training_finite=False)
                    elif outcome == "inferior_refit":
                        record.update(loglik=-1e6, objective=-1e6)
                return record

            args = self.args("--pilot-starts", "1", "--budgets", "1", "--lambdas", "1",
                             "--schemes", "absolute", "--max-tasks", "3" if outcome == "pending" else "4",
                             output=outcome)
            with self.subTest(outcome=outcome), \
                    mock.patch.object(audit, "masked_baseline", side_effect=capture_baseline), \
                    mock.patch.object(audit, "execute_single_start", side_effect=fitting):
                report = audit.run_audit(args)
            row = report["budgets"]["1"]["rows"][0]
            self.assertEqual(row["status"], outcome)
            self.assertEqual(len(full_baselines), 1)
            full = full_baselines[0]
            self.assertIn("initial_state", full)  # masked_baseline API is unchanged.
            self.assertEqual(full["fingerprint"], audit.digest({k: v for k, v in full.items() if k != "fingerprint"}))
            self.assertEqual(row["refit_baseline"], {
                **{key: value for key, value in full.items() if key != "initial_state"},
                "initial_state_omitted": True})
            progress = audit.read_json(args.output_root / "progress.json")
            self.assertEqual(progress["budgets"]["1"]["rows"][0]["refit_baseline"], row["refit_baseline"])
            if outcome != "pending":
                path = args.output_root / "starts" / f'{row["refit_warm_task"]}.json'
                warm = audit.read_json(path)["request"]
                self.assertEqual(warm["initial_state"], full["initial_state"])
                self.assertEqual(warm["warm_parent"]["baseline_fingerprint"], full["fingerprint"])

    def test_four_budget_tables_and_resumed_catalog_keep_only_warm_state_fingerprints(self):
        args = self.args("--pilot-starts", "1", "--budgets", "1,2,3,4", "--lambdas", "1", "--schemes", "absolute")
        report = self.run_fake(args)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["budgets"]), 4)
        for budget, table in report["budgets"].items():
            path = args.output_root / f"leaderboard-budget-{budget}.json"
            self.assertEqual(audit.read_json(path), table)
            self.assertNotIn(b'"initial_state":', path.read_bytes())
            baseline = table["rows"][0]["refit_baseline"]
            self.assertTrue(baseline["initial_state_omitted"])
            self.assertIn("initial_state_fingerprint", baseline)
            csv_path = args.output_root / f"leaderboard-budget-{budget}.csv"
            self.assertNotIn(b'""initial_state"":', csv_path.read_bytes())
        for entry in report["records"]:
            self.assertNotIn("initial_state", entry["request"])
            full_request = audit.read_json(args.output_root / entry["path"])["request"]
            self.assertEqual(entry["request_fingerprint"], audit.digest(full_request))
            if entry["request"]["phase"] == "warm_refit":
                self.assertTrue(entry["request"]["initial_state_omitted"])
                self.assertEqual(entry["request"]["warm_parent"], full_request["warm_parent"])
                self.assertEqual(entry["request"]["initial_state_fingerprint"], audit.digest(full_request["initial_state"]))
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns)
                  for p in args.output_root.glob("leaderboard-*")}
        args.max_tasks = 0
        with mock.patch.object(audit, "execute_single_start") as fit:
            resumed = audit.run_audit(args)
        fit.assert_not_called()
        self.assertEqual(resumed["records"], report["records"])
        self.assertEqual(resumed["budgets"], report["budgets"])
        for path, original in before.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original)


if __name__ == "__main__":
    unittest.main()
