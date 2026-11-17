#!/usr/bin/env python3
"""Frozen revision protocol and independently resumable replication tasks.

Run on an immutable source copy, NOT the historical ~/mixglm checkout:
  python experiments/revision/run_experiment_suite.py freeze --root ../runs/v1 \
    --rand-raw ../inputs/randhealth.csv --parkinsons-raw ../inputs/parkinsons_updrs.data
  python experiments/revision/run_experiment_suite.py describe --root ../runs/v1

Stages are preflight -> pilot array -> gate -> production array -> aggregate.
HPC preflight runs the explicitly frozen portable core/revision test scope:
only test_gamma_inference_audit.py is excluded because it needs the historical
Git db0c6cd tree and archived checkpoints. This is NOT the full local suite.
Natural optional-fixture skips are reported individually, not called passes.
Freeze records the entire grid before simulation. Unsupported audited families,
missing raw inputs, changed source/runtime, incomplete pilots and failed tests
block the gate. No diagnostic_only fallback, no active-component gate, no
bootstrap and no assertion of global identification or global optimization.

Default scope: controlled K=1,2, application K=1,2,3; three nonredundant synthetic
DGMs, n=500/1000/1500 for search and fixed-model coverage, disjoint support p=20
at n=1000, moderate application-inspired heterogeneous/homogeneous controls at
n=500/1000/1500, five empirical splits and separate full fits. Search/support/inspired
use 100 replications per cell; fixed-model coverage uses 500, not 500 bootstrap
draws. At rate .95, binomial MCSE is .0218 for 100 and .00975 for 500 (worst
case .05 and .02236). Pilot has one fresh independent replication per cell at
ranking budget 10 and lambda {0,.1,1,5,20}, on both penalty scales. Production
budgets {2,10,25,50} use one shared nested bank;
absolute and frozen score_scaled lasso use the historical lambda maximum 20.
Family/K search is UNPENALIZED; support recovery fixes the true family tuple.
The fixed-model coverage arm is unpenalized with truth families fixed, not
post-selection inference. Counts may be changed only before freeze with a
nonempty precision/runtime justification. No result-dependent stopping.

Each task owns one runner root. Reinvocation resumes verified start records;
timeouts/failures already recorded by the runner are NOT silently retried.
Every invocation writes a new immutable attempt, including failures. Missing
array elements and incomplete prefixes remain in planned denominators. A
task-level lock prevents concurrent writers. Different array elements never
share mutable fit state. aggregate writes a uniquely named immutable snapshot.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.revision import prepare_revision_inputs as inputs
from experiments.revision import run_revision_audit as audit

VERSION = "revision-suite-20261027-v3"
PRODUCTION_SEED_VERSION = "revision-suite-1"
BUDGETS = [2, 10, 25, 50]
LAMBDAS = [0., .1, .25, .5, 1., 2., 5., 10., 20.]
PILOT_BUDGETS = [10]
PILOT_LAMBDAS = [0., .1, 1., 5., 20.]
CALIBRATION_STARTS = 3
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
EXPERIMENTS = ["search", "support", "coverage", "inspired", "application", "fullfit"]
LIBRARIES = {"gaussian_t": ["gaussian", "student_t", "skew_normal"],
             "gamma_lognormal": ["gamma", "lognormal", "inverse_gaussian"],
             "counts": ["poisson", "nb2", "zip", "zinb"],
             "parkinsons": ["gaussian", "student_t", "skew_normal"]}
PREFLIGHT_TEST_EXCLUSIONS = {
    "test_gamma_inference_audit.py": (
        "Legacy provenance-only audit requires the local historical Git db0c6cd tree "
        "and archived inference checkpoints, which are not in the clean HPC source snapshot. "
        "Run separately in the full local suite; no core or new-protocol failure is excluded.")}


def read(path):
    return audit.read_json(path)


def write(path, value):
    inputs.write_once(path, audit.encoded(value))


def preflight_test_scope(test_root=None):
    directory = Path(test_root) if test_root is not None else ROOT / "tests"
    files = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("test*.py"))
    included = [name for name in files if name not in PREFLIGHT_TEST_EXCLUSIONS]
    if not included:
        raise ValueError("Portable preflight has no test modules")
    return {"name": "portable_core_and_revision_tests", "is_full_local_suite": False,
            "included_modules": included,
            "excluded_modules": [{"path": name, "reason": reason, "present_in_snapshot": name in files}
                                 for name, reason in PREFLIGHT_TEST_EXCLUSIONS.items()],
            "natural_skips": "Existing optional-fixture skips are recorded with test IDs and reasons; never converted to passes",
            "full_local_suite": {"command": [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                                 "status": "separate validation; not run or claimed by HPC preflight"}}


def run_preflight_tests(scope, *, test_root=None, stream=None):
    """Load the allowlisted modules without importing the excluded legacy audit."""
    import unittest

    directory = Path(test_root) if test_root is not None else ROOT / "tests"
    if scope != preflight_test_scope(directory):
        raise ValueError("Portable test scope differs from the frozen single-exclusion policy")
    loader = unittest.TestLoader()
    tests = unittest.TestSuite()
    original_path = list(sys.path)
    try:
        sys.path.insert(0, str(directory.resolve()))
        for path in scope["included_modules"]:
            module = ".".join(Path(path).with_suffix("").parts)
            # unittest retains import errors as failed tests; never skip them.
            tests.addTests(loader.loadTestsFromName(module))
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(tests)
    finally:
        sys.path[:] = original_path
    return {"passed": result.wasSuccessful() and result.testsRun > 0, "scope": scope,
            "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "expected_failures": len(result.expectedFailures), "unexpected_successes": len(result.unexpectedSuccesses),
            "skipped": [{"test": test.id(), "reason": reason} for test, reason in result.skipped]}


def snapshot():
    paths = set((ROOT / "src" / "mixglm").rglob("*.py"))
    paths.update((ROOT / "experiments" / "revision").glob("*.py"))
    paths.update((ROOT / "tests").rglob("*.py"))
    paths.update(ROOT / path for path in ["experiments/revision/submit_revision_suite.sh",
        "experiments/real_data/screen_real_data.py", "experiments/simulations/validate_louis_derivatives.py",
        "pyproject.toml", "requirements.txt"])
    return {str(p.relative_to(ROOT)): inputs.sha256(p.read_bytes()) for p in sorted(paths)}


def runtime():
    return {"python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "scipy", "pandas", "scikit-learn", "statsmodels", "joblib")},
            "threads": {key: os.environ.get(key) for key in THREAD_ENV}}


def fingerprint_file(path):
    if path is None:
        return {"path": None, "sha256": None, "status": "missing"}
    path = Path(path).resolve()
    return {"path": str(path), "sha256": inputs.sha256(path.read_bytes()) if path.is_file() else None,
            "status": "present" if path.is_file() else "missing"}


def candidate_grid(library, kmax):
    from mixglm.identifiability import audit_family_tuple
    allowed, excluded = [], []
    for k in range(1, kmax + 1):
        for names in itertools.combinations_with_replacement(sorted(library), k):
            check = audit_family_tuple(names)
            record = {"families": list(names), "status": check.status,
                      "rule_version": check.rule_version, "issues": [issue.code for issue in check.issues]}
            (excluded if check.status == "known_nonidentifiable" else allowed).append(record)
    return allowed, excluded


def bound(task, stage):
    budgets = PILOT_BUDGETS if stage == "pilot" else BUDGETS
    positive = 0 if task["unpenalized_only"] else len(PILOT_LAMBDAS if stage == "pilot" else LAMBDAS) - 1
    count = len(task["families"])
    # Matched cold prefixes and a separately counted warm refit per support/budget.
    return count * (max(max(budgets), CALIBRATION_STARTS) + 2 * positive *
                    (max(budgets) + sum(budgets) + len(budgets)))


def build_manifest(args):
    if min(args.search_reps, args.coverage_reps, args.pilot_reps, args.splits) < 1:
        raise ValueError("Replication and split counts must be positive")
    if (args.search_reps != 100 or args.coverage_reps != 500 or args.splits != 5) and not args.replication_justification.strip():
        raise ValueError("Changed replication/split counts require a precision/runtime justification")
    if args.start_timeout_seconds <= 0 or not math.isfinite(args.start_timeout_seconds):
        raise ValueError("Start timeout must be finite and positive")
    if args.maxiter < 1:
        raise ValueError("maxiter must be positive")
    if args.chunk_starts < 1 or args.job_hours <= 0 or args.job_hours > 720:
        raise ValueError("Positive chunk size and job hours <=720 required")
    if args.chunk_starts * args.start_timeout_seconds * 1.25 + 600 > args.job_hours * 3600:
        raise ValueError("Chunk deadline bound plus 25% overhead and 600s reserve exceeds Slurm wall time")
    sources = {"rand": fingerprint_file(args.rand_raw), "parkinsons": fingerprint_file(args.parkinsons_raw)}
    tasks, exclusions = {"pilot": [], "production": []}, {}
    cells = []
    for experiment in ("search", "support", "coverage"):
        if experiment in args.experiments:
            for dgm in inputs.DGM_FAMILIES:
                for n in ([1000] if experiment == "support" else [500, 1000, 1500]):
                    cells.append((experiment, dgm, n))
    if "inspired" in args.experiments:
        cells.extend(("inspired", name, n) for name in
                     ("count_empirical_heterogeneous", "count_empirical_homogeneous_control")
                     for n in (500, 1000, 1500))
    for experiment in ("application", "fullfit"):
        if experiment in args.experiments:
            cells.extend((experiment, name, None) for name in ("rand", "parkinsons"))
    for stage in tasks:
        seed_version = VERSION if stage == "pilot" else PRODUCTION_SEED_VERSION
        for experiment, dgm, n in cells:
            count = args.coverage_reps if experiment == "coverage" else args.search_reps
            if experiment in ("application", "fullfit"):
                count = args.splits if experiment == "application" else 1
            if stage == "pilot":
                count = min(count, args.pilot_reps)
            library_key = dgm if dgm in LIBRARIES else "counts"
            kmax = args.app_kmax if experiment in ("application", "fullfit") else args.kmax
            allowed, excluded = candidate_grid(LIBRARIES[library_key], kmax)
            exclusions[f"{library_key}:Kmax={kmax}"] = excluded
            families = [r["families"] for r in allowed]
            if experiment in ("support", "coverage"):
                families = [sorted(inputs.DGM_FAMILIES[dgm])]
            for rep in range(count):
                key = f"{experiment}-{dgm}-n{n or 'all'}-r{rep:04d}"
                task = {"id": key, "index": len(tasks[stage]), "experiment": experiment, "dgm": dgm,
                        "replication": rep, "n_train": n, "n_test": 2000 if n else None,
                        "data_seed": inputs.seed_for(seed_version, args.seed, stage, experiment, dgm, n, rep),
                        "fit_seed": inputs.seed_for(seed_version, args.seed, stage, "fit", experiment, dgm, n, rep),
                        "families": families, "stage": stage}
                task["unpenalized_only"] = experiment in ("search", "coverage", "inspired")
                if experiment in ("application", "fullfit"):
                    task.update(raw_path=sources[dgm]["path"], raw_sha256=sources[dgm]["sha256"])
                if experiment == "inspired":
                    task["data_seed"] = inputs.seed_for(seed_version, args.seed, stage, experiment, n, rep)
                    task.update(raw_path=sources["rand"]["path"], raw_sha256=sources["rand"]["sha256"])
                task["start_upper_bound"] = bound(task, stage)
                tasks[stage].append(task)
    required = set()
    for task in tasks["pilot"]:
        if task["experiment"] in ("application", "fullfit"):
            required.add(task["dgm"])
        if task["experiment"] == "inspired":
            required.add("rand")
    code = snapshot()
    manifest = {"version": VERSION, "seed": args.seed, "sources": sources,
        "preflight_tests": preflight_test_scope(),
        "required_sources": sorted(required), "code": code, "runtime": runtime(),
        "protocol": {"experiments": args.experiments, "kmax": args.kmax, "app_kmax": args.app_kmax, "budgets": BUDGETS,
            "lambdas": LAMBDAS, "schemes": ["absolute", "score_scaled"], "pilot_budgets": PILOT_BUDGETS,
            "pilot_lambdas": PILOT_LAMBDAS, "pilot_starts": CALIBRATION_STARTS,
            "pilot_starts_role": "TRAIN score calibration only; ranking uses pilot_budgets, not this count",
            "seed_versions": {"pilot": VERSION, "production": PRODUCTION_SEED_VERSION},
            "search_support_inspired_reps": args.search_reps,
            "coverage_reps": args.coverage_reps, "splits": args.splits, "pilot_reps": args.pilot_reps,
            "replication_justification": args.replication_justification or "100: rate MCSE <=.05; 500: .95 coverage MCSE .00975",
            "maxiter": args.maxiter, "start_timeout_seconds": args.start_timeout_seconds,
            "chunk_starts": args.chunk_starts, "job_hours": args.job_hours,
            "chunk_runtime_bound_seconds": args.chunk_starts * args.start_timeout_seconds * 1.25 + 600,
            "runtime_bound_caveat": "Deadline bound covers starts with 25% overhead plus 600s; pilot measured throughput must also pass; Slurm enforces hard wall limit",
            "pilot_require_each_candidate_eligible": True, "pilot_coverage_min_valid_ranking_starts": 2,
            "pilot_coverage_min_distinct_certified_parameters": 2,
            "pilot_coverage_diversity": "At least two exact initial parameter hashes among certified ranking starts; diversity, not independence or distinct optima",
            "tol": 1e-6, "stationarity_tol": 1e-5, "bootstrap_replicates": 0,
            "scope": "Frozen restricted library, not all implemented families/methods; controlled Kmax2 and application Kmax3 by default",
            "application_inspired": "Small prespecified empirical covariate set, moderate fixed coefficients and interior parameters; not exact archived calibration or fitted parametric bootstrap",
            "inspired_primary": "Unpenalized family/K recovery, nested-start sensitivity and homogeneous-control false heterogeneous selection; no variable-selection claim",
            "excluded_from_paper_grid": "Archived extreme RAND calibration and its stress/feasibility fixtures; preserved separately, not rerun here",
            "truth_alignment": "family locked; no cross-family permutations; repeated-family support unavailable",
            "search": "unpenalized family/K recovery and nested-start sensitivity only",
            "support": "fixed true families; exact disjoint slopes 1:4 versus 5:8; intercept excluded",
            "coverage": "unpenalized fixed true families; all free coordinates; beta-only summaries separate",
            "regular_information": "analytic Louis; ridge=0; SPD and condition<=1e12; pi>1e-4; transformed nuisance distance from bounds>1e-5; NB alpha>1e-5; invalid intervals retained",
            "count_coverage_existence_screen": "Require successful full-mask Poisson/NB2 recession LP with no detected direction; this is not proof of full mixture identification/existence",
            "selection": "TRAIN refit BIC within scheme; no active1 gate; test and truth never determine eligibility",
            "failure_policy": "planned denominators include missing, incomplete, timeout, unsupported and invalid; conditional rates also reported",
            "runtime_policy": "same per-start deadline at all budgets; failed starts immutable; no automatic scientific retries",
            "production_gate": "tests+derivatives; every prespecified pilot candidate has a certified eligible fit and, when penalized, certified eligible refit; coverage has >=2 certified ranking starts with >=2 distinct initial parameter hashes and selected valid information; runtime bounds; no per-start success fraction, desired winner, support size or coverage-inclusion threshold",
            "refit_accounting": "Cold and warm attempted/valid counts remain separate; refit_valid/refit_attempted are explicitly pooled totals, never cold fractions",
            "comparison_completeness": "Operational complete means terminal attempts, including failures; comparison complete additionally requires every frozen candidate to be certified eligible; survivor rankings are labeled separately"},
        "excluded_tuples": exclusions, "tasks": tasks,
        "workload": {stage: {"replication_tasks": len(rows),
            "single_start_upper_bound": sum(r["start_upper_bound"] for r in rows),
            "slurm_array_elements_upper_bound": sum((r["start_upper_bound"] + args.chunk_starts - 1) // args.chunk_starts for r in rows),
            "maximum_waves": max(((r["start_upper_bound"] + args.chunk_starts - 1) // args.chunk_starts for r in rows), default=0),
            "serial_deadline_hours_upper_bound": sum(r["start_upper_bound"] for r in rows) * args.start_timeout_seconds / 3600}
            for stage, rows in tasks.items()}}
    if snapshot() != code:
        raise ValueError("Source changed during freeze; wait for upstream edits to finish")
    return manifest


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def freeze(args):
    mismatched = {key: os.environ.get(key) for key in THREAD_ENV if os.environ.get(key) != "1"}
    if mismatched:
        settings = " ".join(f"{key}=1" for key in THREAD_ENV)
        raise ValueError(f"Freeze thread environment must match Slurm workers: {mismatched}. "
                         f"Rerun freeze with env {settings}. No environment or fingerprint was changed.")
    root = args.root.resolve()
    with lock(root / ".suite.lock"):
        if (root / "manifest.json").exists():
            raise ValueError("Suite is already frozen; use describe/run or a new root")
        if any(p.name != ".suite.lock" for p in root.iterdir()):
            raise ValueError("Refusing nonempty unfrozen root")
        manifest = build_manifest(args)
        write(root / "manifest.json", manifest)
        inputs.write_once(root / "manifest.sha256", (inputs.sha256((root / "manifest.json").read_bytes()) + "\n").encode())
    return manifest["workload"]


def load_manifest(root, verify=True):
    root = Path(root)
    raw = (root / "manifest.json").read_bytes()
    if inputs.sha256(raw) != (root / "manifest.sha256").read_text().strip():
        raise ValueError("Frozen manifest checksum mismatch")
    manifest = read(root / "manifest.json")
    if manifest["version"] != VERSION:
        raise ValueError("Unsupported suite schema")
    if verify and (snapshot() != manifest["code"] or runtime() != manifest["runtime"]):
        raise ValueError("Source/runtime changed; freeze a fresh root after validation of upstream changes")
    if verify:
        for key in manifest["required_sources"]:
            source = manifest["sources"][key]
            if source["status"] != "present" or fingerprint_file(source["path"]) != source:
                raise ValueError(f"Missing/changed raw source: {key}; provide raw tables and freeze a new root")
    return manifest


def runner_args(manifest, task, data, output, max_new=None, dry_run=False):
    p, stage = manifest["protocol"], task["stage"]
    budgets = p["pilot_budgets"] if stage == "pilot" else p["budgets"]
    lambdas = [0.] if task["unpenalized_only"] else p["pilot_lambdas"] if stage == "pilot" else p["lambdas"]
    argv = ["--data", str(data), "--output-root", str(output), "--families",
            *["+".join(f) for f in task["families"]], "--budgets", ",".join(map(str, budgets)),
            "--lambdas", ",".join(map(str, lambdas)), "--schemes", "absolute", "score_scaled",
            "--seed", str(task["fit_seed"]), "--pilot-starts", str(p["pilot_starts"]),
            "--maxiter", str(p["maxiter"]), "--tol", str(p["tol"]),
            "--stationarity-tol", str(p["stationarity_tol"]),
            "--start-timeout-seconds", str(p["start_timeout_seconds"]),
            "--max-tasks", str(task["start_upper_bound"] if max_new is None else max_new)]
    if dry_run:
        argv.append("--dry-run")
    return audit.parser().parse_args(argv)


def envelope(directory, task_id):
    record = read(directory / "starts" / f"{task_id}.json")
    if record["task_id"] != task_id or audit.digest(record["request"]) != task_id or audit.digest(record["record"]) != record["record_fingerprint"]:
        raise ValueError("Runner start checksum mismatch")
    return record


def truth_extras(truth, order):
    mapped = []
    for index in order:
        name, ex = truth["families"][index], truth["extras_sampler_scale"][index]
        if name == "gaussian":
            extra = {"log_sigma2": 2 * math.log(ex["sigma"])}
        elif name == "student_t":
            extra = {"log_sigma": math.log(ex["scale"]), "log_nu_m2": math.log(ex["df"] - 2)}
        elif name == "gamma":
            extra = {"log_shape": math.log(ex["shape"])}
        elif name == "lognormal":
            extra = {"log_sigma": math.log(ex["sigma"])}
        elif name == "nb2":
            extra = {"log_alpha": math.log(ex["alpha"])}
        else:
            extra = {}
        mapped.append(extra)
    return mapped


def coverage_result(selected, truth, data, artifact):
    """Louis on certified unpenalized fit; affine covariance map to raw beta."""
    from mixglm.inference.louis import _build_index, _pack_theta, louis_observed_information

    families = selected["request"]["families"]
    if sorted(families) != sorted(truth["families"]) or len(set(families)) != len(families):
        raise ValueError("Fixed-model coverage requires distinct family-locked slots")
    order = [truth["families"].index(name) for name in families]
    raw_beta = np.asarray(truth["beta_input_scale"])[order]
    if data["retained_input_indices"] != list(range(raw_beta.shape[1])):
        raise ValueError("Full truth coordinates unavailable after TRAIN basis reduction")
    components = audit.components_for(selected["request"])
    model = selected["record"]["model"]
    result = louis_observed_information(y=data["y_train"], X=data["X_train_std"], components=components,
        pi=np.array(model["pi"]), betas=np.array(model["betas"]), extras=model["extras"],
        tau=np.array(model["responsibilities"]), ridge=0., derivative_method="analytic", diag_hessian=False)
    index = _build_index(components, raw_beta.shape[1])
    target = _pack_theta(pi=np.asarray(truth["pi"])[order], betas=raw_beta,
                         extras=truth_extras(truth, order), components=components, idx=index)
    eigen = np.linalg.eigvalsh(result.info)
    valid_info = bool(np.all(np.isfinite(eigen)) and eigen[0] > 0 and eigen[-1] / eigen[0] <= 1e12)
    boundary = {"small_mixing_weight": bool(np.min(model["pi"]) <= 1e-4), "nuisance_near_bound": [],
                "nb2_near_poisson": []}
    for k, component in enumerate(components):
        extra = component.family.transform_extra(model["extras"][k])
        for name, (low, high) in component.family.bounds_extra().items():
            value = float(extra[name])
            if (low is not None and value - low <= 1e-5) or (high is not None and high - value <= 1e-5):
                boundary["nuisance_near_bound"].append([k, name, value])
        if families[k] == "nb2" and math.exp(extra["log_alpha"]) <= 1e-5:
            boundary["nb2_near_poisson"].append(k)
    valid_info &= not any(boundary.values())
    separation = None
    if all(name in ("poisson", "nb2") for name in families):
        from experiments.revision.diagnose_design_sidecar_20261026 import separation_lp
        separation = separation_lp(data["X_train"], data["y_train"], data["feature_names"])
        valid_info &= separation["success"] and not separation.get("separation_detected", True)
    matrix = np.eye(len(target))
    p = raw_beta.shape[1]
    beta_map = np.column_stack([data["scaler"].beta_to_original_scale(np.eye(p)[:, j]) for j in range(p)])
    for block in index.beta_slices:
        matrix[block, block] = beta_map
    estimates = matrix @ result.theta_hat
    covariance = matrix @ result.cov @ matrix.T if result.cov is not None else np.full((len(target), len(target)), np.nan)
    diagonal = np.diag(covariance)
    valid_info &= bool(np.all(np.isfinite(covariance)) and np.all(diagonal > 0))
    se = np.sqrt(np.maximum(diagonal, 0))
    rows = []
    for name, estimate, value, error in zip(result.param_names, estimates, target, se):
        valid = bool(valid_info and np.isfinite(estimate) and np.isfinite(error) and error > 0)
        rows.append({"parameter": name, "truth": value, "estimate": estimate, "se": error,
                     "valid": valid, "covered": bool(valid and abs(estimate - value) <= 1.959963984540054 * error),
                     "length": 2 * 1.959963984540054 * error if valid else None})
    details = audit.plain({"rows": rows, "information_fit_coordinates": result.info,
                         "covariance_input_coordinates": covariance, "jacobian": matrix,
                         "information_eigenvalues": eigen, "valid_information": valid_info,
                         "derivative_sources": result.derivative_sources, "family_order": families,
                         "boundary_diagnostics": boundary,
                         "count_recession_lp": separation,
                         "existence_qualification": "No LP direction and passed stationarity are necessary screens, not a global identification/existence proof",
                         "alignment": "family names only; never sorted coefficients"})
    write(artifact, details)
    return details


def candidate_key(row):
    return (row.get("budget"), row.get("scheme"), tuple(row.get("families") or []), row.get("lambda"))


def planned_candidates(manifest, task):
    p = manifest["protocol"]
    budgets = p["pilot_budgets"] if task["stage"] == "pilot" else p["budgets"]
    lambdas = [0.] if task["unpenalized_only"] else p["pilot_lambdas"] if task["stage"] == "pilot" else p["lambdas"]
    # The runner emits both scheme rows at lambda=0, sharing the same starts.
    return {(budget, scheme, tuple(names), lam) for budget in budgets
            for scheme in p["schemes"] for names in task["families"] for lam in lambdas}


def certified_candidate(row, stationarity_tol):
    if (row.get("eligible") is not True or row.get("status") != "complete"
            or row.get("candidate_complete") is not True):
        return False
    for field in ("fit_stationarity", "selection_stationarity"):
        certificate = row.get(field)
        if (not isinstance(certificate, dict)
                or any(type(certificate.get(key)) not in (int, float) for key in ("residual", "tolerance"))
                or certificate["tolerance"] != stationarity_tol
                or not audit.passed_certificate(certificate)):
            return False
    budget = row.get("budget")
    lam = row.get("lambda")
    if (type(budget) is not int or budget < 1 or type(lam) not in (int, float)
            or not math.isfinite(lam) or lam < 0):
        return False
    for prefix, expected in (("fit", budget), ("refit_cold", budget), ("refit_warm", 1)):
        if prefix != "fit" and row.get("lambda") == 0:
            continue
        valid, attempted = row.get(f"{prefix}_valid"), row.get(f"{prefix}_attempted")
        if (type(valid) is not int or type(attempted) is not int
                or attempted != expected or not 0 <= valid <= attempted):
            return False
    if row["fit_valid"] < 1:
        return False
    if row.get("lambda", 0) > 0:
        # These are pooled totals, never a cold-start fraction or threshold.
        if (row.get("refit_valid") != row["refit_cold_valid"] + row["refit_warm_valid"]
                or row.get("refit_attempted") != row["refit_cold_attempted"] + row["refit_warm_attempted"]
                or row["refit_valid"] < 1):
            return False
    return True


def comparison_summary(expected, quality, operational_complete, stationarity_tol):
    counts = Counter(candidate_key(row) for row in quality)
    eligible = {candidate_key(row) for row in quality if certified_candidate(row, stationarity_tol)
                and counts[candidate_key(row)] == 1} & expected
    missing, unexpected = expected - counts.keys(), counts.keys() - expected
    duplicates = sum(count - 1 for count in counts.values())
    return {"operational_complete": bool(operational_complete),
            "comparison_complete": bool(operational_complete and eligible == expected and expected
                                        and not unexpected and not duplicates),
            "planned_candidates": len(expected), "reported_candidates": len(quality),
            "certified_eligible_candidates": len(eligible), "missing_candidates": len(missing),
            "ineligible_or_missing_candidates": len(expected - eligible),
            "unexpected_candidates": len(unexpected), "duplicate_candidate_rows": duplicates,
            "candidate_status_counts": dict(Counter(row.get("status", "missing") for row in quality)),
            "counting_unit": "candidate rows; shared lambda-zero starts/refits are not independent attempts"}


def summarize_task(task, report, directory, data_path, manifest):
    metadata = read(data_path.with_suffix(".json"))
    truth = metadata.get("truth")
    output, has_valid = [], False
    data = None
    stationarity_tol = manifest["protocol"]["stationarity_tol"]
    quality = [dict({key: row.get(key) for key in ("families", "scheme", "lambda", "eligible", "status",
               "fit_valid", "fit_attempted", "refit_valid", "refit_attempted", "refit_cold_valid",
               "refit_cold_attempted", "refit_warm_valid", "refit_warm_attempted", "refit_start_kind",
               "candidate_complete", "fit_stationarity", "selection_stationarity", "fit_initialization_diversity")},
               budget=int(budget)) for budget, table in report["budgets"].items() for row in table["rows"]]
    expected = planned_candidates(manifest, task)
    for budget, table in report["budgets"].items():
        for scheme in ("absolute", "score_scaled"):
            if task["unpenalized_only"] and scheme != "absolute":
                continue
            candidates = [r for r in table["rows"] if r["scheme"] == scheme
                          and certified_candidate(dict(r, budget=int(budget)), stationarity_tol)]
            best = min(candidates, key=lambda r: (r["selection_bic"], r["families"], r["lambda"])) if candidates and table["complete"] else None
            row = {"budget": int(budget), "scheme": scheme, "valid_selection": best is not None,
                   "strict_family_recovery": None, "support_exact": None, "coverage": None,
                   "candidate_status_counts": dict(Counter(r["status"] for r in table["rows"] if r["scheme"] == scheme)),
                   "evaluation_role": metadata["evaluation_role"]}
            comparison = comparison_summary({key for key in expected if key[:2] == (int(budget), scheme)},
                [r for r in quality if (r["budget"], r["scheme"]) == (int(budget), scheme)], table["complete"], stationarity_tol)
            row.update(comparison)
            row["selection_scope"] = ("complete_prespecified_comparison" if comparison["comparison_complete"]
                                      else "eligible_survivors_only" if best is not None else "no_selection")
            if best is not None:
                has_valid = True
                row.update(selected_families=best["families"], selected_lambda=best["lambda"],
                           bic=best["selection_bic"], selected_task=best["selected_task"],
                           test_metrics=best.get("test_metrics", {}) if task["experiment"] != "fullfit" else None)
                if truth is not None:
                    correct = sorted(best["families"]) == sorted(truth["families"])
                    row["strict_family_recovery"] = correct
                    row["heterogeneous_selected"] = len(set(best["families"])) > 1
                    if task["experiment"] == "support":
                        if not correct:
                            row["support_exact"] = False
                        else:
                            selected = envelope(directory, best["fit_task"])
                            record = selected["record"]
                            order = [truth["families"].index(name) for name in best["families"]]
                            if record["coefficient_coordinates"]["retained_input_indices"] == list(range(len(truth["beta_input_scale"][0]))):
                                true_support = np.asarray(truth["slope_support"])[order]
                                estimated = np.asarray(record["support"]["mask"])[:, 1:]
                                row["support_exact"] = bool(np.array_equal(estimated, true_support))
                                row["support_counts"] = {"true_positive": int(np.sum(estimated & true_support)),
                                    "false_positive": int(np.sum(estimated & ~true_support)),
                                    "false_negative": int(np.sum(~estimated & true_support))}
                    if task["experiment"] == "coverage":
                        try:
                            if data is None:
                                data, _ = audit.load_data(data_path)
                            selected = envelope(directory, best["selected_task"])
                            coverage = coverage_result(selected, truth, data,
                                directory.parent / f"coverage-budget-{budget}.json")
                            row["coverage"] = coverage["rows"]
                            row["valid_information"] = coverage["valid_information"]
                        except Exception:
                            row["coverage_error"] = traceback.format_exc()
                            row["valid_information"] = False
            output.append(row)
    return {"complete": report["complete"], "has_certified_selection": has_valid, "candidate_quality": quality,
            **comparison_summary(expected, quality, report["complete"], stationarity_tol),
            "rows": output, "runner_task_counts": report["task_counts"],
            "start_stationarity_status_counts": dict(Counter((r.get("stationarity") or {}).get("status", "missing")
                                                             for r in report["records"])),
            "start_status_counts": dict(Counter(r["status"] for r in report["records"]))}


def read_attempt(path, task):
    value = read(path)
    checksum = value.pop("sha256")
    if (audit.digest(value) != checksum or value["task_id"] != task["id"]
            or value.get("attempt") != path.stem):
        raise ValueError("Attempt fingerprint/identity mismatch")
    return value


def runtime_sample(attempt):
    seconds = attempt.get("seconds")
    counts = attempt.get("runner_task_counts", {}).get("new_by_phase")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
            or (counts is not None and (not isinstance(counts, dict)
                                        or any(type(n) is not int or n < 0 for n in counts.values())))):
        raise ValueError("Invalid attempt runtime measurement")
    return {"attempt": attempt["attempt"], "status": attempt["status"],
            "seconds": seconds, "new_starts": sum(counts.values()) if counts is not None else None}


def runtime_history(root, stage, task, manifest_fingerprint):
    """Rebuild from immutable evidence, never a previous cumulative snapshot."""
    directory = Path(root) / stage / task["id"]
    samples = {}
    for path in sorted((directory / "attempts").glob("*.json")):
        attempt = read_attempt(path, task)
        if attempt.get("stage") != stage or attempt.get("manifest_fingerprint") != manifest_fingerprint:
            raise ValueError("Runtime attempt belongs to another stage/manifest")
        samples[path.stem] = runtime_sample(attempt)
    for path in sorted((directory / "invocations").glob("*.json")):
        invocation = read(path)
        if (invocation.get("task_id") != task["id"] or invocation.get("attempt") != path.stem
                or invocation.get("stage") != stage or invocation.get("manifest_fingerprint") != manifest_fingerprint):
            raise ValueError("Runtime invocation identity/stage/manifest mismatch")
        if path.stem not in samples:
            # A killed worker has no trustworthy elapsed time or new-start count.
            samples[path.stem] = {"attempt": path.stem, "status": "running_or_interrupted",
                                  "seconds": None, "new_starts": None}
    return [samples[key] for key in sorted(samples)]


def latest_attempt(root, stage, task):
    directory = Path(root) / stage / task["id"]
    paths = sorted((directory / "attempts").glob("*.json"))
    invocations = sorted((directory / "invocations").glob("*.json"))
    if invocations and (not paths or invocations[-1].stem > paths[-1].stem):
        return {"status": "running_or_interrupted", "complete": False, "rows": []}
    if not paths:
        return {"status": "missing", "complete": False, "rows": []}
    return read_attempt(paths[-1], task)


def execute(root, stage, index, max_new=None):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    if max_new is None:
        max_new = manifest["protocol"]["chunk_starts"]
    if max_new > manifest["protocol"]["chunk_starts"] or max_new < 0:
        raise ValueError("Requested chunk exceeds frozen runtime allowance")
    if index < 0 or index >= len(manifest["tasks"][stage]):
        raise ValueError("Array index outside frozen grid")
    task = manifest["tasks"][stage][index]
    if stage == "production":
        require_gate(root, manifest)
    else:
        preflight = read(root / "preflight.json")
        if not preflight["passed"] or preflight["manifest_fingerprint"] != audit.digest(manifest):
            raise ValueError("Passing preflight required before pilot")
    directory = root / stage / task["id"]
    with lock(directory / ".task.lock"):
        previous = latest_attempt(root, stage, task)
        if previous["complete"]:
            inputs.prepare(task, directory / "input.npz")
            return previous
        history = runtime_history(root, stage, task, audit.digest(manifest))
        attempt_id = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
        outcome = {"task_id": task["id"], "stage": stage, "manifest_fingerprint": audit.digest(manifest),
                   "status": "failed", "complete": False, "rows": [], "attempt": attempt_id}
        begin = time.monotonic()
        write(directory / "invocations" / f"{attempt_id}.json", dict(outcome, max_new_starts=max_new))
        try:
            data = inputs.prepare(task, directory / "input.npz")
            report = audit.run_audit(runner_args(manifest, task, data, directory / "audit", max_new))
            if "task_counts" in report:
                outcome["runner_task_counts"] = report["task_counts"]
            outcome.update(summarize_task(task, report, directory / "audit", data, manifest))
            outcome["status"] = "complete" if report["complete"] else "incomplete"
        except Exception:
            outcome["error"] = traceback.format_exc()
        outcome["seconds"] = time.monotonic() - begin
        outcome["runtime_samples"] = history + [runtime_sample(outcome)]
        outcome["sha256"] = audit.digest(outcome)
        write(directory / "attempts" / f"{attempt_id}.json", outcome)
    return outcome


def preflight(root):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    with lock(root / ".preflight.lock"):
        if (root / "preflight.json").exists():
            return read(root / "preflight.json")
        result = {"manifest_fingerprint": audit.digest(manifest), "passed": False, "checks": [],
                  "test_scope": manifest["preflight_tests"]}
        # Representative of every frozen cell; no fitting occurs here.
        representatives = {}
        for task in manifest["tasks"]["pilot"]:
            representatives.setdefault((task["experiment"], task["dgm"], task["n_train"]), task)
        for task in representatives.values():
            try:
                directory = root / "pilot" / task["id"]
                data = inputs.prepare(task, directory / "input.npz")
                planned = audit.run_audit(runner_args(manifest, task, data, directory / "audit", 0, True))
                result["checks"].append({"task": task["id"], "passed": planned["design_check"]["status"] == "design_pass_only"
                                         and planned["single_start_task_upper_bound"] == task["start_upper_bound"],
                                         "planned_start_upper_bound": planned["single_start_task_upper_bound"]})
            except Exception:
                result["checks"].append({"task": task["id"], "passed": False, "error": traceback.format_exc()})
        test_report = root / "preflight-portable-tests.json"
        for name, command in (("portable_unit_tests", [sys.executable, "-B", str(Path(__file__).resolve()),
                               "preflight-tests", "--manifest", str(root / "manifest.json"), "--report", str(test_report)]),
                              ("louis_derivatives", [sys.executable, "-B", "experiments/simulations/validate_louis_derivatives.py",
                               "--output", str(root / "preflight-louis.csv")])):
            log = root / f"preflight-{name}.log"
            with log.open("xb") as stream:
                completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT)))
            result["checks"].append({"check": name, "passed": completed.returncode == 0,
                                     "log_sha256": inputs.sha256(log.read_bytes())})
            if name == "portable_unit_tests" and test_report.exists():
                report = read(test_report)
                result["checks"][-1].update(tests_run=report["tests_run"], skipped=report["skipped"],
                                             report_sha256=inputs.sha256(test_report.read_bytes()))
                result["checks"][-1]["passed"] &= report["passed"] and report["scope"] == manifest["preflight_tests"]
            elif name == "portable_unit_tests":
                result["checks"][-1]["passed"] = False
        load_manifest(root)
        result["passed"] = all(c["passed"] for c in result["checks"])
        write(root / "preflight.json", result)
        return result


def gate(root):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    evidence = read(root / "preflight.json")
    if not evidence["passed"] or evidence["manifest_fingerprint"] != audit.digest(manifest):
        raise ValueError("Preflight is not a pass for this manifest")
    attempts, blocked, comparisons, runtimes, unknown_runtimes = {}, [], {}, {}, {}
    p = manifest["protocol"]
    if p["chunk_runtime_bound_seconds"] > p["job_hours"] * 3600:
        raise ValueError("Production chunk exceeds frozen Slurm wall time")
    for task in manifest["tasks"]["pilot"]:
        result = latest_attempt(root, "pilot", task)
        quality = result.get("candidate_quality", [])
        comparison = comparison_summary(planned_candidates(manifest, task), quality, result["complete"], p["stationarity_tol"])
        comparisons[task["id"]] = comparison
        valid = (comparison["comparison_complete"] and result.get("has_certified_selection", False)
                 and result.get("manifest_fingerprint") == audit.digest(manifest))
        if task["experiment"] == "coverage":
            for row in quality:
                diversity = row.get("fit_initialization_diversity")
                distinct = diversity.get("distinct_certified_parameters") if isinstance(diversity, dict) else None
                valid &= (type(distinct) is int
                          and p["pilot_coverage_min_distinct_certified_parameters"] <= distinct <= (row.get("fit_valid") or 0)
                          and (row.get("fit_valid") or 0) >= p["pilot_coverage_min_valid_ranking_starts"]
                          and diversity.get("certified_attempts") == row.get("fit_valid")
                          and diversity.get("attempted") == row.get("fit_attempted"))
            for budget in p["pilot_budgets"]:
                selected = [row for row in result.get("rows", [])
                            if row.get("budget") == budget and row.get("scheme") == "absolute"]
                valid &= (len(selected) == 1 and selected[0].get("valid_selection") is True
                          and selected[0].get("valid_information") is True)
        if not result["complete"] or not valid:
            blocked.append(task["id"])
        attempts[task["id"]] = audit.digest(result)
        samples = runtime_history(root, "pilot", task, audit.digest(manifest))
        runtimes[task["id"]] = audit.digest(samples)
        unknown_runtimes[task["id"]] = [sample["attempt"] for sample in samples
                                       if sample["seconds"] is None or sample["new_starts"] is None]
        for sample in samples:
            if (sample["new_starts"] and sample["seconds"] / sample["new_starts"] * p["chunk_starts"] * 1.25 + 600
                    > p["job_hours"] * 3600):
                raise ValueError(f"Measured pilot runtime exceeds production chunk wall allowance: {task['id']}")
    if blocked:
        raise ValueError(f"Pilot gate closed for {len(blocked)} task(s): {blocked[:8]}; inspect failures, do not change winners/thresholds")
    record = {"passed": True, "manifest_fingerprint": audit.digest(manifest),
              "preflight_fingerprint": audit.digest(evidence), "pilot_attempt_fingerprints": attempts,
              "pilot_comparisons": comparisons,
              "pilot_runtime_fingerprints": runtimes, "pilot_runtime_unknown_attempts": unknown_runtimes,
              "runtime_qualification": "All immutable completed-attempt measurements checked; interrupted invocation IDs retained with unknown time/count, never inferred as successful measurements; per-start deadline and Slurm wall limits still apply",
              "meaning": "Operational/numerical release only; no global-optimality, family-recovery or coverage claim"}
    write(root / "gate.json", record)
    return record


def require_gate(root, manifest):
    record = read(Path(root) / "gate.json")
    if not record["passed"] or record["manifest_fingerprint"] != audit.digest(manifest):
        raise ValueError("Production requires a passing gate bound to this frozen manifest")
    if record["preflight_fingerprint"] != audit.digest(read(Path(root) / "preflight.json")):
        raise ValueError("Preflight evidence changed")
    for task in manifest["tasks"]["pilot"]:
        if record["pilot_attempt_fingerprints"].get(task["id"]) != audit.digest(latest_attempt(root, "pilot", task)):
            raise ValueError("Pilot evidence changed after release; inspect before any production")
        history = runtime_history(root, "pilot", task, audit.digest(manifest))
        if record.get("pilot_runtime_fingerprints", {}).get(task["id"]) != audit.digest(history):
            raise ValueError("Pilot runtime evidence changed after release; inspect before any production")


def rate(success, denominator):
    p = success / denominator if denominator else None
    return {"numerator": success, "denominator": denominator, "rate": p,
            "mcse": math.sqrt(p * (1 - p) / denominator) if p is not None else None}


def aggregate(root, stage):
    root = Path(root).resolve()
    manifest = load_manifest(root, verify=False)
    groups = defaultdict(list)
    statuses = Counter()
    for task in manifest["tasks"][stage]:
        result = latest_attempt(root, stage, task)
        expected = planned_candidates(manifest, task)
        quality = result.get("candidate_quality", [])
        result["comparison_summaries"] = {(budget, scheme): comparison_summary(
            {key for key in expected if key[:2] == (budget, scheme)},
            [row for row in quality if (row.get("budget"), row.get("scheme")) == (budget, scheme)], result["complete"],
            manifest["protocol"]["stationarity_tol"])
            for budget, scheme in {key[:2] for key in expected}}
        statuses[result["status"]] += 1
        groups[(task["experiment"], task["dgm"], task["n_train"])].append(result)
    summary = []
    for (experiment, dgm, n), results in groups.items():
        for budget in (manifest["protocol"]["pilot_budgets"] if stage == "pilot" else manifest["protocol"]["budgets"]):
            only_unpenalized = experiment in ("search", "coverage", "inspired")
            for scheme in (["absolute"] if only_unpenalized else ["absolute", "score_scaled"]):
                # Never report a partial prefix or a different budget as a result.
                rows = [row for result in results if result["complete"] for row in result["rows"]
                        if row["budget"] == budget and row["scheme"] == scheme]
                valid = sum(r["valid_selection"] for r in rows)
                comparisons = [r["comparison_summaries"][(budget, scheme)] for r in results]
                comparison_complete = sum(c["comparison_complete"] for c in comparisons)
                entry = {"experiment": experiment, "dgm": dgm, "n_train": n, "budget": budget, "scheme": scheme,
                         "planned_replications": len(results), "complete_replications": sum(r["complete"] for r in results),
                         "operational_complete_replications": sum(r["complete"] for r in results),
                         "comparison_complete_replications": comparison_complete,
                         "comparison_incomplete_replications": len(results) - comparison_complete,
                         "valid_selections_with_incomplete_comparisons": sum(
                             any(row["valid_selection"] and row["budget"] == budget and row["scheme"] == scheme
                                 for row in result["rows"]) and result["complete"] and not comp["comparison_complete"]
                             for result, comp in zip(results, comparisons)),
                         "valid_selections": valid, "missing_failed_or_no_selection": len(results) - valid}
                entry["candidate_comparison_counts"] = {key: sum(c[key] for c in comparisons) for key in
                    ("planned_candidates", "reported_candidates", "certified_eligible_candidates", "missing_candidates",
                     "ineligible_or_missing_candidates", "unexpected_candidates", "duplicate_candidate_rows")}
                entry["selection_qualification"] = "Recovery/support/prediction summaries include eligible-survivor rankings; only comparison_complete_replications have all prespecified comparators"
                for metric in ("strict_family_recovery", "support_exact", "heterogeneous_selected"):
                    observed = [r[metric] for r in rows if r.get(metric) is not None]
                    applicable = (experiment in ("search", "support", "coverage", "inspired") and metric == "strict_family_recovery") or (experiment == "support" and metric == "support_exact") or (experiment == "inspired" and metric == "heterogeneous_selected")
                    if applicable:
                        entry[metric] = {"unconditional": rate(sum(observed), len(results)),
                                         "conditional_on_available": rate(sum(observed), len(observed))}
                intervals = defaultdict(list)
                for row in rows:
                    for interval in row.get("coverage") or []:
                        intervals[interval["parameter"]].append(interval)
                if experiment == "coverage":
                    from mixglm.inference.louis import _build_index
                    components = audit.components_for({"families": sorted(inputs.DGM_FAMILIES[dgm]),
                                                       "lam": 0., "mask": None})
                    names = _build_index(components, 5).names
                    for name in names:
                        intervals.setdefault(name, [])
                entry["coverage"] = {name: {"unconditional": rate(sum(i["covered"] for i in items), len(results)),
                    "conditional_valid_interval": rate(sum(i["covered"] for i in items), sum(i["valid"] for i in items)),
                    "invalid_or_missing": len(results) - sum(i["valid"] for i in items)} for name, items in intervals.items()}
                for name, items in intervals.items():
                    finite = [i for i in items if isinstance(i["estimate"], (float, int)) and math.isfinite(i["estimate"])]
                    valid_intervals = [i for i in items if i["valid"]]
                    entry["coverage"][name].update({
                        "finite_estimates": len(finite),
                        "bias": float(np.mean([i["estimate"] - i["truth"] for i in finite])) if finite else None,
                        "rmse": float(np.sqrt(np.mean([(i["estimate"] - i["truth"])**2 for i in finite]))) if finite else None,
                        "empirical_sd": float(np.std([i["estimate"] for i in finite], ddof=1)) if len(finite) > 1 else None,
                        "mean_valid_se": float(np.mean([i["se"] for i in valid_intervals])) if valid_intervals else None,
                        "mean_valid_length": float(np.mean([i["length"] for i in valid_intervals])) if valid_intervals else None})
                if experiment == "coverage":
                    for label, selected_names in (("all_coordinates", names), ("beta_coordinates", [name for name in names if name.startswith("beta[")])):
                        values = []
                        for result in results:
                            matches = [r for r in result["rows"] if result["complete"] and r["budget"] == budget and r["scheme"] == scheme]
                            coords = (matches[0].get("coverage") or []) if matches else []
                            values.append(sum(i["covered"] for i in coords if i["parameter"] in selected_names) / len(selected_names))
                        entry[label] = {"unconditional_coverage": float(np.mean(values)),
                            "replication_level_mcse": float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else None,
                            "denominator_replications": len(values), "coordinates_per_replication": len(selected_names)}
                summary.append(entry)
    output = {"manifest_fingerprint": audit.digest(manifest), "stage": stage,
              "planned_tasks": len(manifest["tasks"][stage]), "task_status_counts": dict(statuses), "cells": summary,
              "completion_meaning": "Terminal attempts (operational complete) include numerical failures; comparison complete additionally requires every prespecified comparator certified eligible",
              "unique_start_status_counts": dict(sum((Counter(r.get("start_status_counts", {}))
                  for results in groups.values() for r in results), Counter())),
              "unique_start_stationarity_status_counts": dict(sum((Counter(r.get("start_stationarity_status_counts", {}))
                  for results in groups.values() for r in results), Counter())),
              "unique_start_counts_by_phase": dict(sum((Counter(r.get("runner_task_counts", {}).get("by_phase", {}))
                  for results in groups.values() for r in results), Counter())),
              "refit_phase_meaning": "refit is cold only; warm_refit is warm only; neither is a pooled cold fraction"}
    path = root / "summaries" / f"{stage}-{time.time_ns()}-{uuid.uuid4().hex}.json"
    write(path, output)
    return {"path": str(path), "planned_tasks": output["planned_tasks"], "task_status_counts": dict(statuses)}


def parser():
    out = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = out.add_subparsers(dest="command", required=True)
    portable = sub.add_parser("preflight-tests", help="Portable unit scope only; not the full local suite")
    portable.add_argument("--manifest", type=Path, help="Optional frozen suite manifest whose test scope must match")
    portable.add_argument("--report", type=Path, help="Immutable result including natural skip IDs/reasons")
    for name in ("freeze", "describe", "preflight", "gate", "run", "aggregate", "count"):
        child = sub.add_parser(name)
        child.add_argument("--root", required=True, type=Path)
        if name in ("run", "aggregate", "count"):
            child.add_argument("--stage", choices=("pilot", "production"), required=True)
        if name == "run":
            child.add_argument("--index", type=int, required=True)
            child.add_argument("--max-new-starts", type=int)
            child.add_argument("--chunk-exit-success", action="store_true",
                               help="Exit zero for checkpointed incomplete chunks, never for exceptions")
        if name == "freeze":
            child.add_argument("--experiments", choices=EXPERIMENTS, nargs="+", default=EXPERIMENTS)
            child.add_argument("--seed", type=int, default=20261026)
            child.add_argument("--kmax", type=int, choices=(2, 3), default=2)
            child.add_argument("--app-kmax", type=int, choices=(2, 3), default=3)
            child.add_argument("--search-reps", type=int, default=100)
            child.add_argument("--coverage-reps", type=int, default=500)
            child.add_argument("--pilot-reps", type=int, default=1)
            child.add_argument("--splits", type=int, default=5)
            child.add_argument("--replication-justification", default="")
            child.add_argument("--maxiter", type=int, default=200)
            child.add_argument("--start-timeout-seconds", type=float, default=600.)
            child.add_argument("--chunk-starts", type=int, default=256)
            child.add_argument("--job-hours", type=int, default=72)
            child.add_argument("--rand-raw", type=Path)
            child.add_argument("--parkinsons-raw", type=Path)
    return out


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "preflight-tests":
            scope = load_manifest(args.manifest.parent)["preflight_tests"] if args.manifest else preflight_test_scope()
            result = run_preflight_tests(scope)
            if args.report is not None:
                write(args.report, result)
        elif args.command == "freeze":
            result = freeze(args)
        elif args.command == "describe":
            manifest = load_manifest(args.root, verify=False)
            requested = {f for t in manifest["tasks"]["production"] for fs in t["families"] for f in fs}
            result = {key: manifest[key] for key in ("protocol", "workload", "sources", "excluded_tuples", "preflight_tests")}
            result["currently_unsupported_stationarity"] = sorted(requested - set(audit.AUDITED_STATIONARITY_FAMILIES))
        elif args.command == "count":
            print(len(load_manifest(args.root, verify=False)["tasks"][args.stage]))
            return 0
        elif args.command == "preflight":
            result = preflight(args.root)
        elif args.command == "gate":
            result = gate(args.root)
        elif args.command == "run":
            if args.max_new_starts is not None and args.max_new_starts < 0:
                raise ValueError("max-new-starts must be nonnegative")
            result = execute(args.root, args.stage, args.index, args.max_new_starts)
        else:
            result = aggregate(args.root, args.stage)
        print(json.dumps(audit.plain(result), indent=2, sort_keys=True, allow_nan=False))
        if args.command == "run" and args.chunk_exit_success and result.get("status") == "incomplete":
            return 0
        return 2 if result.get("passed") is False or result.get("complete") is False else 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"revision suite: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
