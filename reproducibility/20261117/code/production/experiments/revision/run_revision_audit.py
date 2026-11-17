#!/usr/bin/env python3
"""Bounded, resumable sensitivity audit on an already prepared train/test split.

Example (no fitting):
  python experiments/revision/run_revision_audit.py --data prepared.npz \
    --families poisson nb2 poisson+nb2 nb2+nb2 --output-root audit --dry-run

NPZ keys: X_train, y_train, X_test, y_test; X must include a leading column
of ones. Optional feature_names includes that intercept; optional offset_train
and offset_test (or offsets_train/offsets_test) must be supplied together.
--truth-metadata reads a JSON object, otherwise a unique adjacent .json or
.metadata.json is discovered. Truth is preserved, never used for selection.

The seed bank is independent of tuple, lambda, scheme and budget. Methods and
assignments resolve using K only, never family names or truth. K=2 starts with
quantile_glm identity/reverse, then kmeans_glm identity/reverse; later pairs
alternate random and kmeans_glm with both assignments in each pair. K=3 keeps
all six quantile assignments first, then alternating kmeans_glm/random starts.
K=1 uses quantile_glm once, then kmeans_glm/random; these may be deterministic
duplicates because single-component responsibilities are always one. The
template bank and K-specific resolved banks are frozen in the manifest.
K-means columns are canonically ordered by increasing center before assignment.
Actual initialized parameters depend on family, penalty and
mask. Cold init_parameters is replayed with identical inputs/seed to fingerprint
initialization; this is extra initialization work, not another EM start. Warm
refits use the supplied feasible state directly, without replay initialization.
Both full-state and parameter-only hashes are recorded; duplicates remain.
Exact initialization diversity is reported separately from certified attempts.
Distinct hashes are not independent starts: roundoff and label permutations
can differ, and different starts may converge to the same optimum. Missing
fingerprints never count as distinct; no diversity gate is imposed here.

Each tuple uses a fixed --pilot-starts prefix, independent of the fit budgets.
Frozen scores use TRAIN only and component_derivatives(method='analytic').
score_scaled is a conditional empirical sensitivity method, NOT an equal-
selection or identification theorem. Unpenalized pilot tasks are shared with
lambda-zero candidates only within their ranking prefix. Calibration attempts,
including calibration-only starts outside that prefix, are counted explicitly.
Penalized starts maximize the penalized objective;
masked unpenalized refits maximize raw training likelihood. BIC rankings use
the selected refit's likelihood and its free-parameter count. Lambda zero is
eligible without refitting and counts all its freely fitted coefficients.
Refits must not lose more than --refit-ll-tolerance * (1 + abs(baseline))
relative to the feasible selected fit with omitted slopes zeroed. This guard
adds exactly one separately counted warm start from that baseline, in addition
to the matched cold prefix. Baseline, mask, parent and initial-state hashes are
retained even when the best refit is inferior and excluded from ranking.

A canonical column basis is learned on TRAIN covariates only and applied to
both splits before TRAIN-only standardization. Original truth is preserved,
not silently relabeled as truth in the reduced coordinates. Fitted coefficients
use reduced original-scale coordinates, labeled by retained input indices.
All audit starts enable bounded joint polishing using audited analytic scores
of the same objective, with unchanged stationarity tolerance. Its settings are
frozen in each request and share the existing per-start deadline.
All audit starts request a stationarity certificate; missing certificates are
reported as missing, never zero. Defaults are a bounded pilot (32 new tasks,
budget 2); larger budgets/caps are explicit. The lambda grid stops at 20.
The guarded stationarity scope is Gaussian, Student-t, skew-normal and lognormal
with identity links; Poisson, NB2, ZIP, ZINB, Gamma and inverse Gaussian with log
links. This is not the full library. Domain/boundary guards remain required for
EVERY fit, including pilots and cold/warm refits; family membership alone never
certifies a fit. Clipped/unavailable derivatives fail the KKT certificate.
Numerical-boundary flags remain diagnostics: passing first-order tolerance does
not establish a finite interior MLE, identification or Louis/Wald validity.
Other families require --comparison-scope diagnostic_only (no rankings).
Analytic Louis derivatives and a complete KKT certificate are distinct claims.

--max-tasks caps NEW single-start tasks, including failed attempts and refits;
cached tasks do not consume the cap. No incomplete prefix freezes a pilot or
leaderboard. Failed/nonconverged tasks are retained, not silently retried.
Legacy complete and attempts_terminal mean terminal attempts, not successful
optimization of every candidate. candidate_comparison_complete requires an
eligible certified solution for every non-rejected candidate; survivor-only
rankings are labeled explicitly and never include uncertified fits.
--start-timeout-seconds (default 120) bounds each start, including initialization
replay, fit initialization, fitting and diagnostics. Prediction timeouts do not
invalidate completed TRAIN validation. Linux SIGALRM requires the main thread
and an unused, unblocked ITIMER_REAL; conflicting use fails closed. Python
delivers signals at interpreter checkpoints, so a nonreturning native call is
not forcibly killed. No process-wide optimizer settings are changed.
Resume the SAME plan with another bounded invocation or a larger cap; changing data, code, runtime
or scientific settings requires a fresh output root. A process lock prevents
concurrent writers. JSON caches are atomic, checksummed, and fail closed on
mismatch. Completed budget tables and manifest are immutable; progress.json
is an atomic, replaceable snapshot, updated before each start and stage and
after each checkpoint (not a periodic heartbeat). Live snapshots use a compact
task index. Final catalog requests and row baselines omit initial_state with an
explicit initial_state_omitted label; their full-state fingerprints are retained.
Full per-start envelopes still retain exact warm replay states; baseline
fingerprints continue to refer to the full baseline, not its summary.
No test-outcome gates, bootstrap, or Louis
inference are performed. JSON strings NaN/Infinity/-Infinity preserve failures.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import tempfile
import threading
import time
import traceback
import warnings
from dataclasses import asdict

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from experiments.revision.check_design import check_design

VERSION = "revision-audit-5"
# Preserve matched RNG seeds; method/assignment changes have a separate protocol.
START_SEED_NAMESPACE = "revision-audit-3"
START_BANK_PROTOCOL = "assignment-balanced-20261027-v2"
DEFAULT_START_TIMEOUT_SECONDS = 120.0
DEFAULT_LAMBDAS = (0, .1, .25, .5, 1, 2, 5, 10, 20)
DEFAULT_BUDGETS = (2,)
AUDITED_STATIONARITY_FAMILIES = (
    "gamma", "gaussian", "inverse_gaussian", "lognormal", "nb2", "poisson",
    "skew_normal", "student_t", "zinb", "zip",
)


def plain(value):
    """Strict JSON, retaining nonfinite diagnostics without invalid JSON tokens."""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def encoded(value):
    return (json.dumps(plain(value), sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def read_json(path):
    def invalid(token):
        raise ValueError(f"Nonstandard JSON constant {token} in {path}")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), parse_constant=invalid,
                      object_pairs_hook=unique)


def atomic_bytes(path, content, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Immutable artifact mismatch: {path}; use a new output root.")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f"Immutable artifact mismatch: {path}; use a new output root.")
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def start_bank(seed, size, K=None):
    """Nested seed/template bank, optionally resolved for a component count."""
    bank = []
    for index in range(size):
        raw = hashlib.sha256(f"{START_SEED_NAMESPACE}:start:{seed}:{index}".encode()).digest()
        bank.append({"index": index, "seed": int.from_bytes(raw[:8], "big"),
                     "init": "quantile_glm" if index < 6 else
                     ("kmeans_glm" if index % 2 == 0 else "random")})
    return bank if K is None else [resolve_start(start, K) for start in bank]


def resolve_start(start, K):
    """Resolve methods without family names, responses, truth, or budget size."""
    index = start["index"]
    method = start["init"]
    if index >= 0 and method != "warm":
        if K == 1:
            method = "quantile_glm" if index == 0 else ("kmeans_glm" if index % 2 else "random")
        elif K == 2:
            method = ("quantile_glm" if index < 2 else "kmeans_glm" if index < 4
                      else "random" if ((index - 4) // 2) % 2 == 0 else "kmeans_glm")
    return dict(start, init=method)


def start_cluster_order(start, K):
    """Resolve a shared start to cluster indices for family slots, using only K."""
    index = start["index"]
    if index < 0 or start["init"] == "warm":
        return None
    if K <= 2:
        return list(range(K)) if index % 2 == 0 else list(reversed(range(K)))
    if index < 6:
        if K == 3:
            return list(((0, 1, 2), (2, 1, 0), (1, 2, 0),
                         (0, 2, 1), (2, 0, 1), (1, 0, 2))[index])
        return list(range(K)) if index % 2 == 0 else list(reversed(range(K)))
    raw = hashlib.sha256(
        f"{START_BANK_PROTOCOL}:assignment:{start['seed']}:{index}:{K}".encode()).digest()
    return np.random.default_rng(int.from_bytes(raw[:8], "big")).permutation(K).tolist()


def code_snapshot():
    script = Path(__file__).resolve()
    paths = sorted((ROOT / "src" / "mixglm").rglob("*.py")) + [
        script, script.with_name("check_design.py"), script.with_name("design_basis.py")]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def load_data(path, truth_path=None):
    from experiments.revision.design_basis import fit_design_basis
    from mixglm.utils.standardize import Standardizer

    path = Path(path).resolve()
    raw = path.read_bytes()
    data = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        for key in ("X_train", "y_train", "X_test", "y_test"):
            value = archive[key]
            if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
                raise ValueError(f"{key} must contain finite real numbers.")
            data[key] = np.asarray(value, dtype=float)
        p = data["X_train"].shape[1] if data["X_train"].ndim == 2 else 0
        for split in ("train", "test"):
            X, y = data[f"X_{split}"], data[f"y_{split}"]
            if X.ndim != 2 or p == 0 or X.shape[1] != p or y.shape != (len(X),) or not len(X):
                raise ValueError("Nonempty 2D designs and matching 1D responses are required.")
            if not np.all(X[:, 0] == 1):
                raise ValueError("Prepared X must contain an explicit first intercept column of ones.")
            keys = [k for k in (f"offset_{split}", f"offsets_{split}") if k in archive]
            if len(keys) > 1:
                raise ValueError(f"Ambiguous {split} offsets.")
            offset = np.asarray(archive[keys[0]]) if keys else np.zeros(len(y))
            if offset.dtype.kind not in "biuf" or offset.shape != y.shape or not np.all(np.isfinite(offset)):
                raise ValueError(f"Invalid {split} offset.")
            data[f"offset_{split}"] = offset.astype(float)
            data[f"has_offset_{split}"] = bool(keys)
        if data["has_offset_train"] != data["has_offset_test"]:
            raise ValueError("Train and test offsets must be provided together.")
        names = archive["feature_names"] if "feature_names" in archive else np.array(
            ["intercept"] + [f"x{j}" for j in range(1, p)])
        if names.shape != (p,) or names.dtype.kind not in "US":
            raise ValueError("feature_names must be a string vector including the intercept.")
        data["feature_names"] = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    if truth_path is None:
        adjacent = [q for q in (path.with_suffix(".json"), path.with_suffix(".metadata.json")) if q.exists()]
        if len(adjacent) > 1:
            raise ValueError("Multiple truth sidecars; specify --truth-metadata explicitly.")
        truth_path = adjacent[0] if adjacent else None
    truth = read_json(truth_path) if truth_path else None
    if truth is not None and not isinstance(truth, dict):
        raise ValueError("Truth metadata must be a JSON object.")
    data["feature_names_input"] = list(data["feature_names"])
    input_design = check_design(data["X_train"], data["feature_names_input"])
    basis = fit_design_basis(data["X_train"], data["feature_names_input"], scope="training")
    for split in ("train", "test"):
        data[f"X_{split}_input"] = data[f"X_{split}"]
        data[f"X_{split}"] = basis.transform(data[f"X_{split}_input"])
    data["basis"] = basis
    data["feature_names"] = list(basis.retained_names)
    data["retained_input_indices"] = list(basis.retained_original_indices)
    scaler = Standardizer(intercept_col=0).fit(data["X_train"])
    data.update(X_train_std=scaler.transform(data["X_train"]),
                X_test_std=scaler.transform(data["X_test"]), scaler=scaler)
    provenance = {"npz_sha256": hashlib.sha256(raw).hexdigest(),
                  "design_check": check_design(data["X_train"], data["feature_names"]),
                  "input_design_check": input_design, "design_basis": basis.to_metadata(),
                  "truth": truth, "truth_sha256": digest(truth),
                  "truth_coordinate_policy": "Supplied truth preserved verbatim; no automatic reduced-basis remapping.",
                  "original_support_recovery": "unavailable_rank_deficient_input" if len(basis.retained_indices) < p
                                               else "not_evaluated; full design rank alone is not mixture identification",
                  "feature_names": data["feature_names"],
                  "feature_names_input": data["feature_names_input"],
                  "retained_input_indices": data["retained_input_indices"],
                  "n_train": len(data["y_train"]), "n_test": len(data["y_test"]),
                  "p_input": p, "p": data["X_train"].shape[1],
                  "has_offsets": data["has_offset_train"],
                  "standardizer": {"mean": scaler.mean_, "scale": scaler.scale_}}
    return data, plain(provenance)


def parser():
    out = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("--data", "--input", required=True, type=Path)
    out.add_argument("--truth-metadata", "--truth-sidecar", type=Path)
    out.add_argument("--families", required=True, nargs="+")
    out.add_argument("--lambdas", nargs="+", default=list(map(str, DEFAULT_LAMBDAS)))
    out.add_argument("--budgets", nargs="+", default=list(map(str, DEFAULT_BUDGETS)))
    out.add_argument("--schemes", nargs="+", default=["absolute", "score_scaled"])
    out.add_argument("--output-root", required=True, type=Path)
    out.add_argument("--maxiter", "--max-iter", type=int, default=200)
    out.add_argument("--tol", type=float, default=1e-6)
    out.add_argument("--stationarity-tol", type=float, default=1e-5)
    out.add_argument("--comparison-scope", choices=("audited_pilot", "diagnostic_only"),
                     default="audited_pilot",
                     help="Guarded ten-family KKT pilot (see scope above), or explicitly unranked broader diagnostics. "
                          "Every fit still requires domain/boundary guards and a complete/passed certificate.")
    out.add_argument("--seed", type=int, default=42)
    out.add_argument("--pilot-starts", type=int, default=2)
    out.add_argument("--refit-budget-cap", type=int)
    out.add_argument("--refit-ll-tolerance", type=float, default=1e-8)
    out.add_argument("--score-floor", type=float, default=1e-8)
    out.add_argument("--support-threshold", type=float, default=1e-5)
    out.add_argument("--min-active1", action="store_true",
                     help="Also rank candidates having >=1 selected slope in EVERY component.")
    out.add_argument("--max-tasks", type=int, default=32,
                     help="Maximum NEW starts this invocation (default: bounded 32-task pilot).")
    out.add_argument("--start-timeout-seconds", type=float, default=DEFAULT_START_TIMEOUT_SECONDS,
                     help="Positive wall seconds per start, including initialization and fit (default: 120). "
                          "Frozen in manifest; changes require a new output root.")
    out.add_argument("--dry-run", action="store_true")
    return out


def settings_from_args(args):
    from mixglm.identifiability import audit_family_tuple

    def items(values):
        return [v.strip() for value in values for v in value.split(",")]

    families = sorted({audit_family_tuple(tuple(v.split("+"))).family_names for v in items(args.families)})
    lambdas = sorted(set(map(float, items(args.lambdas))))
    budgets = sorted(set(map(int, items(args.budgets))))
    schemes = sorted(set(items(args.schemes)))
    unsupported = sorted({name for names in families
                          if audit_family_tuple(names).status != "known_nonidentifiable"
                          for name in names if name not in AUDITED_STATIONARITY_FAMILIES})
    if unsupported and args.comparison_scope != "diagnostic_only":
        raise ValueError(f"Stationarity is not audited for {unsupported}. This is not a full-library comparison. "
                         "Use --comparison-scope diagnostic_only for unranked diagnostics, or extend audited core support. "
                         "Analytic Louis derivatives do not certify KKT convergence.")
    if not lambdas or any(not math.isfinite(v) or v < 0 or v > 20 for v in lambdas):
        raise ValueError("Lambdas must be finite, nonnegative and at most 20.")
    if not budgets or min(budgets) < 1:
        raise ValueError("Budgets must be positive integers.")
    if not schemes or not set(schemes) <= {"absolute", "score_scaled"}:
        raise ValueError("Schemes must be absolute and/or score_scaled.")
    if args.maxiter < 1 or args.pilot_starts < 1 or (args.refit_budget_cap is not None and args.refit_budget_cap < 1):
        raise ValueError("Iteration, pilot and refit limits must be positive.")
    if args.max_tasks is not None and args.max_tasks < 0:
        raise ValueError("--max-tasks must be nonnegative.")
    for name in ("tol", "stationarity_tol", "score_floor", "support_threshold", "refit_ll_tolerance",
                 "start_timeout_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    return plain({"families": families, "lambdas": lambdas, "budgets": budgets,
                  "schemes": schemes, "seed": args.seed, "pilot_starts": args.pilot_starts,
                  "refit_budget_cap": args.refit_budget_cap, "score_floor": args.score_floor,
                  "refit_ll_tolerance": args.refit_ll_tolerance,
                  "start_timeout_seconds": args.start_timeout_seconds,
                  "support_threshold": args.support_threshold, "min_active1": args.min_active1,
                  "comparison_scope": args.comparison_scope,
                  "unsupported_stationarity_families": unsupported,
                  "solver": {"max_iter": args.maxiter, "tol": args.tol, "n_starts": 1,
                             "stationarity_tol": args.stationarity_tol,
                             "joint_polish": True, "polish_after": 25, "polish_max_iter": 3000,
                             "inner_mstep_iter": 2, "min_pi": 1e-6, "compute_icl": False}})


def make_manifest(data_provenance, settings, code):
    from mixglm.identifiability import audit_family_tuple

    audits = []
    for names in settings["families"]:
        audit = audit_family_tuple(names)
        audits.append(dict(asdict(audit), status=audit.status))
    bank = start_bank(settings["seed"], max(max(settings["budgets"]), settings["pilot_starts"]))
    component_counts = sorted({len(names) for names in settings["families"]})
    return plain({"version": VERSION, "start_seed_namespace": START_SEED_NAMESPACE,
                  "start_bank_protocol": START_BANK_PROTOCOL, "data": data_provenance,
                  "data_fingerprint": digest(data_provenance), "settings": settings,
                  "settings_fingerprint": digest(settings), "code": code,
                  "code_fingerprint": digest(code), "audits": audits,
                  "comparison_scope": {"mode": settings["comparison_scope"],
                                       "audited_stationarity_families": AUDITED_STATIONARITY_FAMILIES,
                                       "unsupported_requested_families": settings["unsupported_stationarity_families"],
                                       "full_library_comparison": False,
                                       "analytic_louis": "Derivative availability is distinct from optimizer KKT certification.",
                                       "ranking_enabled": settings["comparison_scope"] == "audited_pilot"},
                  "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": importlib.metadata.version("scipy"),
                              "threads": {k: os.environ.get(k) for k in
                                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
                  "start_bank": bank,
                  "resolved_start_banks_by_k": {
                      str(K): [resolve_start(start, K) for start in bank] for K in component_counts},
                  "cluster_orders_by_k": {
                      str(K): [start_cluster_order(start, K) for start in bank] for K in component_counts},
                  "policies": {"pilot": "converged finite TRAIN raw likelihood; fixed prefix",
                               "assignments": "K2: quantile pair, kmeans pair, then alternating random/kmeans pairs, each identity/reverse; K3: six quantile permutations then kmeans/random; K1: quantile once then kmeans/random; seeds shared, methods resolve only by K",
                               "initialization_diversity": "exact parameter/state fingerprint counts, including certified subsets; unknown fingerprints excluded; not independence or a diversity eligibility gate; roundoff/label permutations may count separately and K1 may be deterministic",
                               "calibration": "fixed pilot prefix, counted once; shared with lambda-zero only within ranking budget; extra calibration starts never silently ranked",
                               "fit": "converged finite TRAIN penalized objective; budget prefix",
                               "refit": "converged finite TRAIN raw likelihood; masked matched cold prefix plus one parent-specific warm start",
                               "refit_guard": "best refit must not be inferior to feasible zeroed-support baseline",
                               "ranking": "TRAIN refit BIC; lam0 full-model BIC without refit",
                               "completeness": "complete aliases attempts_terminal; candidate_comparison_complete requires every non-rejected candidate eligible; otherwise rankings are eligible survivors only",
                               "joint_polish": "bounded analytic observed-score polishing of the same objective; unchanged certificate tolerance; included in each start deadline",
                               "stationarity": "explicit solver tolerance; missing certificate is not zero or a pass",
                               "domain_boundary_guard": "required for every fit, including pilots and cold/warm refits; audited family membership is not certification; boundary flags do not establish a finite interior MLE or inference validity",
                               "deadline": "shared wall deadline for initialization, fit and diagnostics; prediction timeout never changes TRAIN eligibility; SIGALRM on main thread with unused ITIMER_REAL",
                               "design": "canonical TRAIN-only basis; lambda-zero df uses reduced basis dimension",
                               "min_active1": "optional secondary >=1 selected slope per component",
                               "score_scaled": "frozen TRAIN pilot empirical sensitivity; not a theorem",
                               "test_and_truth": "evaluation/provenance only; never eligibility gates"}})


def plan(manifest):
    s = manifest["settings"]
    allowed = sum(a["status"] != "known_nonidentifiable" for a in manifest["audits"])
    positive = sum(v > 0 for v in s["lambdas"])
    max_budget = max(s["budgets"])
    unpenalized = max(s["pilot_starts"], max_budget if 0 in s["lambdas"] else 0)
    refits = sum(min(b, s["refit_budget_cap"] or b) for b in s["budgets"])
    combinations = allowed * len(s["schemes"]) * positive
    warm = combinations * len(s["budgets"])
    cold = allowed * unpenalized + combinations * (max_budget + refits)
    calibration = allowed * s["pilot_starts"]
    shared_calibration = allowed * min(s["pilot_starts"], max_budget) if 0 in s["lambdas"] else 0
    return {"manifest_fingerprint": digest(manifest), "audits": manifest["audits"],
            "comparison_scope": manifest["comparison_scope"],
            "start_bank_protocol": manifest["start_bank_protocol"],
            "resolved_start_banks_by_k": manifest["resolved_start_banks_by_k"],
            "cluster_orders_by_k": manifest["cluster_orders_by_k"],
            "start_bank": manifest["start_bank"], "pilot_tasks": allowed * s["pilot_starts"],
            "calibration_task_budget": calibration,
            "calibration_shared_with_lambda_zero_budget": shared_calibration,
            "calibration_only_task_budget": calibration - shared_calibration,
            "cold_task_upper_bound": cold, "warm_refit_task_upper_bound": warm,
            "single_start_task_upper_bound": cold + warm,
            "production_eligibility": "Only the explicitly audited pilot scope can rank, conditional on valid reduced TRAIN design and finite converged complete/passed KKT fits with domain/boundary guards required for every fit. No full-library, finite-interior-MLE or inference-validity claim; test/truth never gate ranking.",
            "note": "Cold refits sharing support reuse cache; warm refits reuse only an identical parent/baseline/mask/state. Bounds may overcount."}


def components_for(request):
    from mixglm.families.registry import FAMILIES, register_defaults
    from mixglm.links.registry import LINKS, register_defaults as register_links
    from mixglm.model import ComponentSpec
    from mixglm.penalties.base import NoPenalty
    from mixglm.penalties.lasso import LassoPenalty
    from mixglm.penalties.weighted_lasso import WeightedLassoPenalty

    register_defaults()
    register_links()
    components = []
    for k, name in enumerate(request["families"]):
        family = FAMILIES.create(name)
        if request["lam"] == 0:
            penalty = NoPenalty()
        elif request["scheme"] == "score_scaled":
            penalty = WeightedLassoPenalty(request["lam"], request["weights"][k])
        else:
            penalty = LassoPenalty(request["lam"])
        mask = tuple(request["mask"][k]) if request["mask"] is not None else None
        components.append(ComponentSpec(family, LINKS.create(family.default_link_name), penalty, mask))
    return components


def support_of(betas, threshold):
    mask = np.abs(np.asarray(betas)) > threshold
    mask[:, 0] = True
    return {"mask": mask.tolist(), "active_counts": mask[:, 1:].sum(axis=1).tolist()}


def residual_metrics(y, prediction):
    """Accumulate scaled residuals without overflowing their squares or sums."""
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(prediction)):
        return {"rmse": float("nan"), "mae": float("nan")}
    with np.errstate(over="ignore", invalid="ignore"):
        residual = y - prediction
        if np.all(np.isfinite(residual)):
            scale = float(np.max(np.abs(residual)))
            scaled = residual / scale if scale else residual
        else:
            # The subtraction itself may overflow although the RMS is finite.
            scale = float(max(np.max(np.abs(y)), np.max(np.abs(prediction))))
            scaled = y / scale - prediction / scale
        return {"rmse": float(scale * np.sqrt(np.mean(scaled * scaled))),
                "mae": float(scale * np.mean(np.abs(scaled)))}


def stationarity_diagnostics(history):
    """Preserve the core's certificate, including unavailable/nonfinite values."""
    from mixglm.em.pem import STATIONARITY_STATUS_CODES

    fields = {k: v for k, v in history.items() if k.startswith("stationarity_")}

    def last(key):
        values = fields.get(f"stationarity_{key}")
        return values[-1] if values is not None and len(values) else None

    complete, passed = last("complete"), last("passed")
    status = ("missing" if complete is None or passed is None or last("residual") is None else
              "incomplete" if complete != 1 else "passed" if passed == 1 else "failed")
    return plain({"available": bool(fields), "status": status, "residual": last("residual"),
                  "complete": None if complete is None else bool(complete == 1),
                  "passed": None if passed is None else bool(passed == 1),
                  "tolerance": last("tolerance"), "history": fields,
                  "status_codes": STATIONARITY_STATUS_CODES})


def evaluate(components, result, data, split):
    from mixglm.em.responsibilities import log_component_terms
    from mixglm.utils.numerics import logsumexp

    X, y, offset = data[f"X_{split}_std"], data[f"y_{split}"], data[f"offset_{split}"]
    eta = np.column_stack([X @ result.betas[k] + offset for k in range(len(components))])
    means = np.column_stack([c.family.mean_from_mu(c.link.inverse(eta[:, k]), result.extras[k])
                             for k, c in enumerate(components)])
    prediction = means @ result.pi
    logp = logsumexp(log_component_terms(y=y, X=X, components=components, pi=result.pi,
                                        betas=result.betas, extras=result.extras, offset=offset), axis=1)
    metrics = dict(residual_metrics(y, prediction), loglik=float(np.sum(logp)))
    # Observe the existing LogLink.inverse bounds; do not clip or change predictions.
    clips = [{"component": k, "lower": int(np.sum(eta[:, k] < -700.0)),
              "upper": int(np.sum(eta[:, k] > 700.0))}
             for k, c in enumerate(components) if c.link.name == "log"]
    finite = {key: math.isfinite(value) for key, value in metrics.items()}
    return {"mean": prediction, "component_means": means, "log_density": logp, **metrics,
            "prediction_finite": bool(np.all(np.isfinite(prediction))),
            "component_means_finite": bool(np.all(np.isfinite(means))),
            "log_density_finite": bool(np.all(np.isfinite(logp))),
            "metric_finite": finite, "metrics_finite": all(finite.values()),
            "loglink_clip_counts": clips,
            "loglink_clip_total": sum(c["lower"] + c["upper"] for c in clips)}


class StartTimeout(BaseException):
    """Escape solver fallbacks that catch Exception; only the audit handles this."""


class DeadlineUnavailable(RuntimeError):
    """Fail closed without taking over another user's process-wide alarm."""


class StartDeadline:
    """Exclusive Linux real-time alarm, restored even on timeout or interruption."""

    def __init__(self, seconds, started_at=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("start_timeout_seconds must be finite and positive.")
        self.expires_at = (time.monotonic() if started_at is None else started_at) + seconds
        self.closing = False

    def check(self):
        if time.monotonic() >= self.expires_at:
            raise StartTimeout("Per-start wall deadline exceeded")

    def _alarm(self, signum, frame):
        if not self.closing:
            raise StartTimeout("Per-start wall deadline exceeded")

    def __enter__(self):
        if threading.current_thread() is not threading.main_thread():
            raise DeadlineUnavailable("Start deadlines require the main thread; no timer was changed.")
        if not sys.platform.startswith("linux"):
            raise DeadlineUnavailable("Start deadlines require Linux SIGALRM; no unbounded fallback.")
        self.old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        installed = False
        try:
            try:
                if (signal.SIGALRM in self.old_mask or signal.SIGALRM in signal.sigpending()
                        or any(signal.getitimer(signal.ITIMER_REAL))):
                    raise DeadlineUnavailable("SIGALRM is blocked/pending or ITIMER_REAL is already active; no timer was changed.")
                self.old_handler = signal.getsignal(signal.SIGALRM)
                self.check()
                signal.signal(signal.SIGALRM, self._alarm)
                installed = True
                signal.setitimer(signal.ITIMER_REAL, max(self.expires_at - time.monotonic(), 1e-9))
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, self.old_mask)
        except BaseException:
            # Expiry can occur while unblocking, before __enter__ returns.
            if installed:
                self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        # The mask is thread-local: a BLAS/worker thread may already have queued
        # Python's handler. Late delivery must not interrupt timer cleanup.
        self.closing = True
        # Drain our thread's pending alarm before restoring a default handler.
        try:
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        finally:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if signal.SIGALRM in signal.sigpending():
                    signal.sigwait({signal.SIGALRM})
            finally:
                try:
                    signal.signal(signal.SIGALRM, self.old_handler)
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, self.old_mask)


def execute_single_start(request, data, *, progress=None):
    """One bounded n_starts=1 call; progress(stage) is synchronous and optional."""
    begin = time.monotonic()
    timeout = request["start_timeout_seconds"]
    stage, fitting = "initializing", None
    record = {"status": "failed", "converged": False, "training_finite": False,
              "model": None, "initialization": None, "evaluations": {}, "evaluation_errors": {},
              "start_timeout_seconds": timeout, "timed_out": False}

    def report_stage(value):
        nonlocal stage
        stage = value
        if progress is not None:
            progress(stage)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with StartDeadline(timeout, begin) as deadline:
                report_stage("initializing")
                from mixglm.em.init import InitState, init_parameters
                from mixglm.em.pem import fit_pem

                components = components_for(request)
                start = request["start"]
                warm = request.get("initial_state")
                if warm is not None:
                    initial = InitState(np.asarray(warm["pi"], dtype=float).copy(),
                                        [np.asarray(b, dtype=float).copy() for b in warm["betas"]],
                                        [dict(ex) for ex in warm["extras"]],
                                        np.asarray(warm["tau"], dtype=float).copy())
                    source = "feasible masked selected penalized parent; no initialization replay"
                    fitting_args = {"initial_state": initial}
                else:
                    initial = init_parameters(y=data["y_train"], X=data["X_train_std"],
                                              components=components, init=start["init"],
                                              cluster_order=request.get("cluster_order"),
                                              rng=np.random.default_rng(start["seed"]),
                                              min_pi=request["solver"]["min_pi"], offset=data["offset_train"])
                    source = "deterministic replay of init_parameters before fit_pem"
                    fitting_args = {"init": start["init"], "seed": start["seed"],
                                    "cluster_order": request.get("cluster_order")}
                state = plain(asdict(initial))
                record["initialization"] = {
                    "source": source,
                    "cluster_order": request.get("cluster_order") if warm is None else None,
                    "state": state, "fingerprint": digest(state),
                    "parameter_fingerprint": digest({k: state[k] for k in ("pi", "betas", "extras")})}
                deadline.check()
                record["initialization_seconds"] = time.monotonic() - begin
                report_stage("fitting")
                fitting = time.monotonic()
                result = fit_pem(y=data["y_train"], X=data["X_train_std"], components=components,
                                 offset=data["offset_train"], **fitting_args, **request["solver"])
                deadline.check()
                record["fit_seconds"] = time.monotonic() - fitting
                report_stage("validating_train")
                record["model"] = plain(asdict(result))
                record["converged"] = bool(result.converged)
                record["stationarity"] = stationarity_diagnostics(result.history)
                record["loglik"] = float(result.loglik)
                record["objective"] = float(result.history["obj"][-1])
                record["support"] = support_of(result.betas, request["support_threshold"])
                record["betas_original_scale"] = [data["scaler"].beta_to_original_scale(b) for b in result.betas]
                record["coefficient_coordinates"] = {
                    "space": "reduced basis, original input units (not original full-coordinate truth)",
                    "retained_input_indices": data["retained_input_indices"],
                    "feature_names": data["feature_names"],
                    "input_dimension": data["X_train_input"].shape[1],
                    "basis_fingerprint": digest(data["basis"].to_metadata())}
                parameters = np.concatenate([np.asarray(result.pi).ravel(), np.asarray(result.betas).ravel(),
                                             np.asarray([v for ex in result.extras for v in ex.values()], dtype=float)])
                history = np.asarray(result.history["obj"] + result.history["loglik"], dtype=float)
                tau = np.asarray(result.responsibilities)
                expected_obj = result.loglik - sum(c.penalty.value(result.betas[k][1:]) for k, c in enumerate(components))
                record["training_finite"] = bool(
                    np.all(np.isfinite(parameters)) and np.all(np.isfinite(history))
                    and math.isfinite(record["loglik"]) and math.isfinite(record["objective"])
                    and np.all(np.asarray(result.pi) > 0) and np.isclose(np.sum(result.pi), 1)
                    and tau.shape == (len(data["y_train"]), len(components))
                    and np.all(np.isfinite(tau)) and np.all((tau >= 0) & (tau <= 1))
                    and np.allclose(tau.sum(axis=1), 1)
                    and np.isclose(record["objective"], expected_obj, rtol=1e-8, atol=1e-8))
                if request["mask"] is not None:
                    record["training_finite"] &= bool(np.all(np.asarray(result.betas)[~np.asarray(request["mask"])] == 0))
                deadline.check()
                record["status"] = "ok" if record["training_finite"] else "invalid_training_result"
                for split in ("train", "test"):
                    report_stage(f"evaluating_{split}")
                    try:
                        deadline.check()
                        evaluation = evaluate(components, result, data, split)
                        deadline.check()
                        record["evaluations"][split] = evaluation
                    except Exception:
                        record["evaluation_errors"][split] = traceback.format_exc()
                record["evaluation_status"] = "failed" if record["evaluation_errors"] else "ok"
        except StartTimeout as exc:
            record.update(timed_out=True, timeout_stage=stage, timeout_error=str(exc))
            if record["status"] in {"ok", "invalid_training_result"}:
                record["evaluation_status"] = "timeout"
                record["evaluation_errors"][stage] = str(exc)
            else:
                record.update(status="timeout", converged=False, training_finite=False)
        except DeadlineUnavailable:
            record.update(status="deadline_unavailable", error=traceback.format_exc())
        except Exception:
            record["error"] = traceback.format_exc()
        record["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    record["seconds"] = time.monotonic() - begin
    if fitting is not None:
        record.setdefault("fit_seconds", time.monotonic() - fitting)
    else:
        record.setdefault("initialization_seconds", record["seconds"])
    return plain(record)


def passed_certificate(certificate):
    certificate = certificate or {}
    residual, tolerance = certificate.get("residual"), certificate.get("tolerance")
    return (certificate.get("status") == "passed"
            and certificate.get("complete") is True and certificate.get("passed") is True
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (residual, tolerance))
            and 0 <= residual <= tolerance and tolerance > 0)


def valid(record):
    return (record.get("status") == "ok" and record.get("converged") is True
            and record.get("training_finite") is True
            and passed_certificate(record.get("stationarity"))
            and all(isinstance(record.get(k), (int, float)) and math.isfinite(record[k])
                    for k in ("loglik", "objective")))


def certificate_fields(record=None):
    diagnostic = (record or {}).get("stationarity") or {}
    complete, passed = diagnostic.get("complete"), diagnostic.get("passed")
    status = diagnostic.get("status") or "missing"
    return {"stationarity_status": status, "stationarity_complete": complete,
            "stationarity_passed": passed, "stationarity_residual": diagnostic.get("residual")}


def attempted_certificates(envelopes):
    return [dict(task_id=e["task_id"], **certificate_fields(e["record"]))
            for e in envelopes if e is not None]


def failed_candidate_certificate(envelopes):
    """Explain one attempted certificate without promoting it to a selected fit."""
    attempts = [e for e in envelopes if e is not None]
    if not attempts:
        return certificate_fields()
    representative = attempts[0]
    return dict(certificate_fields(representative["record"]),
                stationarity_task=representative["task_id"],
                stationarity_role="first_attempt_diagnostic_only; all certificates retained")


def best_start(envelopes, metric):
    good = [e for e in envelopes if e is not None and valid(e["record"])]
    return min(good, key=lambda e: (-e["record"][metric], e["request"]["start"]["index"])) if good else None


def initialization_diversity(envelopes):
    """Count exact known states, without treating missing hashes as unique."""
    attempts = [e for e in envelopes if e is not None]
    certified = [e for e in attempts if valid(e["record"])]
    result = {"attempted": len(attempts), "certified_attempts": len(certified)}
    for field, label in (("parameter_fingerprint", "parameters"), ("fingerprint", "states")):
        fingerprints = [(e["record"].get("initialization") or {}).get(field) for e in attempts]
        known = [value for value in fingerprints if value is not None]
        result[f"missing_{label}_fingerprints"] = len(attempts) - len(known)
        result[f"distinct_{label}"] = len(set(known))
        result[f"distinct_certified_{label}"] = len({
            (e["record"].get("initialization") or {}).get(field) for e in certified
            if (e["record"].get("initialization") or {}).get(field) is not None})
    result["qualification"] = "Exact hashes only; roundoff/labels can differ; not independent starts or distinct optima."
    return result


def masked_baseline(selected, data, mask):
    """Feasible TRAIN likelihood, retaining pi/extras and zeroing omitted betas."""
    from mixglm.em.responsibilities import compute_responsibilities

    model = selected["record"]["model"]
    betas = np.asarray(model["betas"], dtype=float).copy()
    betas[~np.asarray(mask, dtype=bool)] = 0.0
    request = dict(selected["request"], lam=0.0, scheme="absolute", weights=None, mask=mask)
    tau, ll = compute_responsibilities(
        y=data["y_train"], X=data["X_train_std"], components=components_for(request),
        pi=np.asarray(model["pi"], dtype=float), betas=betas, extras=model["extras"],
        offset=data["offset_train"])
    if not math.isfinite(ll) or not np.all(np.isfinite(tau)):
        raise ValueError("Masked feasible baseline likelihood is nonfinite.")
    state = plain({"pi": model["pi"], "betas": betas, "extras": model["extras"], "tau": tau})
    baseline = plain({"source_task": selected["task_id"],
                      "source_record_fingerprint": selected.get("record_fingerprint", digest(selected["record"])),
                      "loglik": float(ll), "betas_fit_scale": betas,
                      "pi": model["pi"], "extras": model["extras"], "mask": mask,
                      "mask_fingerprint": digest(mask), "initial_state": state,
                      "initial_state_fingerprint": digest(state)})
    baseline["fingerprint"] = digest(baseline)
    return baseline


def pilot_scores(selected, data, floor):
    from mixglm.inference.analytic_blocks import component_derivatives
    from mixglm.penalties.weighted_lasso import fixed_pilot_score_weights

    model = selected["record"]["model"]
    X, y = data["X_train_std"], data["y_train"]
    tau = np.asarray(model["responsibilities"], dtype=float)
    details = []
    for k, component in enumerate(components_for(selected["request"])):
        eta = X @ np.asarray(model["betas"][k]) + data["offset_train"]
        score_eta = np.array([component_derivatives(
            y=float(y_i), eta=float(eta_i), family=component.family, link=component.link,
            extra=model["extras"][k], method="analytic").score_eta for y_i, eta_i in zip(y, eta)])
        scores = score_eta[:, None] * X[:, 1:]
        weights = fixed_pilot_score_weights(scores, tau[:, k], floor=floor)
        weighted = np.abs(scores) * np.sqrt(tau[:, k, None])
        largest = np.max(weighted, axis=0)
        scales = largest * np.sqrt(np.mean((weighted / np.where(largest > 0, largest, 1))**2, axis=0))
        details.append({"component": k, "tau": tau[:, k], "effective_size": float(tau[:, k].sum()),
                        "score_eta": score_eta, "raw_scores": scores,
                        "raw_second_moments": scales**2, "raw_scales": scales,
                        "floor": floor, "floored": scales < floor, "weights": weights})
    return plain({"status": "ready", "selected_task": selected["task_id"],
                  "selected_record_fingerprint": selected["record_fingerprint"],
                  "components": details, "weights": [d["weights"] for d in details],
                  "interpretation": "Frozen TRAIN pilot empirical score scaling, not an identification or selection theorem."})


def summarize_initial_state(payload):
    """Omit replay state from summaries without mutating payload or its hashes."""
    summary = {key: value for key, value in payload.items() if key != "initial_state"}
    if payload.get("initial_state") is not None:
        if "initial_state_fingerprint" not in summary:
            summary["initial_state_fingerprint"] = digest(payload["initial_state"])
        summary["initial_state_omitted"] = True
    return summary


class AuditRunner:
    def __init__(self, root, manifest, data, max_tasks=None):
        self.root, self.manifest, self.data = Path(root), manifest, data
        self.manifest_fingerprint = digest(manifest)
        self.max_tasks, self.new_tasks = max_tasks, 0
        self.records = {}
        self.new_task_ids = set()
        self.new_tasks_by_phase = {}
        self.current_task = self.last_task = None

    def write_progress(self, stage=None, *, status="running"):
        if self.current_task is not None:
            if stage is not None:
                self.current_task["stage"] = stage
            self.current_task["elapsed_seconds"] = time.monotonic() - self.task_started
        atomic_bytes(self.root / "progress.json", encoded({
            "manifest_fingerprint": self.manifest_fingerprint, "complete": False,
            "attempts_terminal": False, "candidate_comparison_complete": False,
            "status": status, "updated_at_unix": time.time(),
            "current_task": self.current_task, "last_task": self.last_task,
            "new_tasks": self.new_tasks, "new_tasks_by_phase": self.new_tasks_by_phase,
            "records": [dict(
                {key: value for key, value in entry.items() if key not in {"request", "stationarity"}},
                phase=entry["request"]["phase"], start=entry["request"]["start"],
                families=entry["request"]["families"], warm_parent=entry["request"]["warm_parent"],
                initial_state_fingerprint=entry["request"].get("initial_state_fingerprint"))
                for entry in self.records.values()]}))

    def check_code(self):
        if code_snapshot() != self.manifest["code"]:
            raise ValueError("Code changed during the audit; stop and use a new output root.")

    def request(self, families, start, lam=0.0, scheme="absolute", weights=None, mask=None,
                baseline=None):
        s, m = self.manifest["settings"], self.manifest
        if baseline is not None and (lam != 0 or mask != baseline["mask"]):
            raise ValueError("Warm refits require the matching feasible baseline mask and lambda zero.")
        start = resolve_start(start, len(families)) if baseline is None else start
        return plain({"version": VERSION, "manifest_fingerprint": self.manifest_fingerprint,
                "start_bank_protocol": m["start_bank_protocol"],
                "data_fingerprint": m["data_fingerprint"], "code_fingerprint": m["code_fingerprint"],
                "settings_fingerprint": m["settings_fingerprint"], "families": families,
                "phase": "warm_refit" if baseline is not None else
                         ("refit" if mask is not None else ("unpenalized" if lam == 0 else "penalized")),
                "start": start, "lam": float(lam), "scheme": scheme if lam else "absolute",
                "cluster_order": None if baseline is not None else start_cluster_order(start, len(families)),
                "weights": weights if lam and scheme == "score_scaled" else None,
                "mask": mask, "solver": s["solver"], "support_threshold": s["support_threshold"],
                "start_timeout_seconds": s["start_timeout_seconds"],
                "initial_state": baseline["initial_state"] if baseline is not None else None,
                "warm_parent": {"task_id": baseline["source_task"],
                                "record_fingerprint": baseline["source_record_fingerprint"],
                                "baseline_fingerprint": baseline["fingerprint"],
                                "mask_fingerprint": baseline["mask_fingerprint"],
                                "initial_state_fingerprint": baseline["initial_state_fingerprint"]}
                               if baseline is not None else None})

    def get(self, request):
        task_id = digest(request)
        path = self.root / "starts" / f"{task_id}.json"
        interrupted, changed = False, False
        new = not path.exists()
        if not new:
            self.check_code()
            envelope = read_json(path)
            if (not isinstance(envelope, dict) or not isinstance(envelope.get("record"), dict)
                    or envelope.get("task_id") != task_id or envelope.get("request") != request
                    or envelope.get("record_fingerprint") != digest(envelope.get("record"))):
                raise ValueError(f"Cache fingerprint mismatch: {path}")
        else:
            if self.max_tasks is not None and self.new_tasks >= self.max_tasks:
                return None
            self.check_code()
            self.new_tasks += 1
            self.new_task_ids.add(task_id)
            phase = request["phase"]
            self.new_tasks_by_phase[phase] = self.new_tasks_by_phase.get(phase, 0) + 1
            self.task_started = time.monotonic()
            self.current_task = {
                "task_id": task_id, "path": f"starts/{task_id}.json", "phase": phase,
                "families": request["families"], "lambda": request["lam"], "scheme": request["scheme"],
                "start": request["start"], "started_at_unix": time.time(),
                "start_timeout_seconds": request["start_timeout_seconds"]}
            self.write_progress("starting")
            try:
                record = execute_single_start(request, self.data, progress=self.write_progress)
            except KeyboardInterrupt:
                interrupted = True
                record = {"status": "interrupted", "converged": False, "training_finite": False,
                          "model": None, "interrupted_stage": self.current_task["stage"],
                          "start_timeout_seconds": request["start_timeout_seconds"],
                          "seconds": time.monotonic() - self.task_started}
            after = code_snapshot()
            changed = after != self.manifest["code"]
            if changed:
                record.update(status="code_changed", training_finite=False, code_snapshot_after=after)
            envelope = {"task_id": task_id, "request": request, "record": record,
                        "record_fingerprint": digest(record)}
            atomic_bytes(path, encoded(envelope), immutable=True)
        record = envelope["record"]
        initial = record.get("initialization") or {}
        self.records[task_id] = {"task_id": task_id, "path": f"starts/{task_id}.json",
                                 "request": summarize_initial_state(request), "request_fingerprint": task_id,
                                 "record_fingerprint": envelope["record_fingerprint"],
                                 "status": record.get("status", "missing"), "converged": record.get("converged", False),
                                 "timed_out": record.get("timed_out", False),
                                 "timeout_stage": record.get("timeout_stage"),
                                 "evaluation_status": record.get("evaluation_status"),
                                 "stationarity": record.get("stationarity"),
                                 "initialization_fingerprint": initial.get("fingerprint"),
                                 "parameter_fingerprint": initial.get("parameter_fingerprint"),
                                 "seconds": record.get("seconds")}
        if new:
            self.last_task = dict(self.current_task, status=record.get("status", "missing"),
                                  elapsed_seconds=time.monotonic() - self.task_started,
                                  record_fingerprint=envelope["record_fingerprint"])
            self.current_task = None
            self.write_progress(status="interrupted" if interrupted else "code_changed" if changed else "between_tasks")
        if interrupted:
            raise KeyboardInterrupt
        if changed:
            raise ValueError("Code changed during a start; its invalidated record was retained. Use a new output root.")
        return envelope

    def collect(self, families, size, **kwargs):
        return [self.get(self.request(families, start, **kwargs))
                for start in self.manifest["start_bank"][:size]]

    def pilot(self, families):
        s = self.manifest["settings"]
        records = self.collect(families, s["pilot_starts"])
        provenance = {"families": families, "budget": s["pilot_starts"],
                      "manifest_fingerprint": digest(self.manifest),
                      "initialization_diversity": initialization_diversity(records),
                      "tasks": [e["task_id"] if e else None for e in records],
                      "record_fingerprints": [e["record_fingerprint"] if e else None for e in records]}
        if any(e is None for e in records):
            return dict(provenance, status="pending")
        path = self.root / "pilots" / f"{digest(families)}.json"
        if path.exists():
            cached = read_json(path)
            fingerprint = cached.pop("pilot_fingerprint", None)
            if fingerprint != digest(cached) or any(cached.get(k) != v for k, v in provenance.items()):
                raise ValueError(f"Pilot fingerprint mismatch: {path}")
            return dict(cached, pilot_fingerprint=fingerprint)
        selected = best_start(records, "loglik")
        if selected is None:
            result = dict(provenance, status="no_valid_pilot")
        else:
            try:
                result = dict(provenance, **pilot_scores(selected, self.data, s["score_floor"]))
            except Exception:
                result = dict(provenance, status="score_error", selected_task=selected["task_id"],
                              error=traceback.format_exc())
        result["pilot_fingerprint"] = digest(result)
        self.check_code()
        atomic_bytes(path, encoded(result), immutable=True)
        return result

    def candidate(self, families, scheme, lam, budget, pilot, audit):
        s = self.manifest["settings"]
        row = {"families": families, "scheme": scheme, "lambda": lam, "fit_budget": budget,
               "refit_budget": 0 if lam == 0 else min(budget, s["refit_budget_cap"] or budget),
               "refit_warm_budget": int(lam > 0),
               "fit_attempted": 0, "refit_attempted": 0, "refit_cold_attempted": 0,
               "refit_warm_attempted": 0, "eligible": False,
               "identifiability": audit["status"], "status": "pending",
               "comparison_scope": s["comparison_scope"], **certificate_fields()}
        row["refit_total_budget"] = row["refit_budget"] + row["refit_warm_budget"]
        if audit["status"] == "known_nonidentifiable":
            return dict(row, status="rejected_identifiability")
        weights = None
        if scheme == "score_scaled" and lam > 0:
            if pilot["status"] != "ready":
                return dict(row, status="pending" if pilot["status"] == "pending" else "blocked_pilot")
            weights = pilot["weights"]
            row["pilot_task"] = pilot["selected_task"]
        fits = self.collect(families, budget, lam=lam, scheme=scheme, weights=weights)
        row["fit_attempted"] = sum(e is not None for e in fits)
        row["fit_valid"] = sum(e is not None and valid(e["record"]) for e in fits)
        row["fit_tasks"] = [e["task_id"] if e else None for e in fits]
        row["fit_certificates"] = attempted_certificates(fits)
        row["fit_initialization_diversity"] = initialization_diversity(fits)
        if any(e is None for e in fits):
            return row
        fit = best_start(fits, "objective")
        if fit is None:
            return dict(row, status="no_valid_fit", **failed_candidate_certificate(fits))
        row.update(fit_task=fit["task_id"], fit_start=fit["request"]["start"]["index"],
                   fit_objective=fit["record"]["objective"], fit_loglik=fit["record"]["loglik"],
                   support=fit["record"]["support"], fit_stationarity=fit["record"].get("stationarity"))
        row.update(certificate_fields(fit["record"]))
        row.update(stationarity_task=fit["task_id"], stationarity_role="selected_fit")
        selected = fit
        mask = row["support"]["mask"]
        if lam > 0:
            try:
                baseline = masked_baseline(fit, self.data, mask)
                warm_request = self.request(families, {"index": -1, "init": "warm", "seed": None},
                                            mask=mask, baseline=baseline)
                row["refit_baseline"] = summarize_initial_state(baseline)
                row["refit_baseline_loglik"] = baseline["loglik"]
            except Exception:
                return dict(row, status="invalid_refit_baseline", refit_baseline_error=traceback.format_exc())
            refits = self.collect(families, row["refit_budget"], mask=mask)
            warm = self.get(warm_request)
            row["refit_cold_attempted"] = sum(e is not None for e in refits)
            row["refit_warm_attempted"] = int(warm is not None)
            row["refit_attempted"] = row["refit_cold_attempted"] + row["refit_warm_attempted"]
            row["refit_cold_valid"] = sum(e is not None and valid(e["record"]) for e in refits)
            row["refit_warm_valid"] = int(warm is not None and valid(warm["record"]))
            row["refit_valid"] = row["refit_cold_valid"] + row["refit_warm_valid"]
            row["refit_tasks"] = [e["task_id"] if e else None for e in refits]
            row["refit_warm_task"] = warm["task_id"] if warm is not None else None
            row["refit_cold_certificates"] = attempted_certificates(refits)
            row["refit_warm_certificates"] = attempted_certificates([warm])
            row["refit_cold_initialization_diversity"] = initialization_diversity(refits)
            row["refit_warm_initialization_diversity"] = initialization_diversity([warm])
            row["refit_certificates"] = attempted_certificates(refits + [warm])
            if any(e is None for e in refits) or warm is None:
                return row
            selected = best_start(refits + [warm], "loglik")
            if selected is None:
                return dict(row, status="no_valid_refit", **failed_candidate_certificate(refits + [warm]))
            row.update(refit_task=selected["task_id"], refit_start=selected["request"]["start"]["index"],
                       refit_start_kind="warm" if selected is warm else "cold")
            row.update(certificate_fields(selected["record"]))
            row.update(stationarity_task=selected["task_id"], stationarity_role="selected_refit")
            row["refit_best_loglik"] = selected["record"]["loglik"]
            row["refit_loglik_gap"] = row["refit_best_loglik"] - row["refit_baseline_loglik"]
            row["refit_guard_tolerance"] = s["refit_ll_tolerance"] * (1 + abs(row["refit_baseline_loglik"]))
            if row["refit_loglik_gap"] < -row["refit_guard_tolerance"]:
                return dict(row, status="inferior_refit")
        else:
            mask = [[True] * self.data["X_train"].shape[1] for _ in families]
        model = selected["record"]["model"]
        pcount = len(families) - 1 + int(np.sum(mask)) + sum(len(ex) for ex in model["extras"])
        ll = selected["record"]["loglik"]
        bic, aic = -2 * ll + np.log(len(self.data["y_train"])) * pcount, -2 * ll + 2 * pcount
        if not math.isfinite(bic) or not math.isfinite(aic):
            return plain(dict(row, status="invalid_information_criterion", selection_bic=bic, selection_aic=aic))
        row.update(status="complete", eligible=True, selected_task=selected["task_id"],
                   selection_loglik=ll, parameter_count=pcount,
                   basis_dimension=self.data["X_train"].shape[1],
                   selection_stationarity=selected["record"].get("stationarity"),
                   selection_bic=bic, selection_aic=aic,
                   min_active1=all(n >= 1 for n in row["support"]["active_counts"]))
        row["test_metrics"] = {k: v for k, v in selected["record"].get("evaluations", {}).get("test", {}).items()
                               if k in {"loglik", "rmse", "mae", "prediction_finite", "metric_finite",
                                        "metrics_finite", "log_density_finite", "component_means_finite",
                                        "loglink_clip_counts", "loglink_clip_total"}}
        if s["comparison_scope"] == "diagnostic_only":
            row.update(status="diagnostic_only_complete", eligible=False)
        return plain(row)


def ranked(rows, min_active1):
    terminal = {"complete", "diagnostic_only_complete", "rejected_identifiability", "blocked_pilot",
                "no_valid_fit", "invalid_refit_baseline", "no_valid_refit", "inferior_refit",
                "invalid_information_criterion"}
    complete = all(row.get("status") in terminal for row in rows)
    for row in rows:
        row["attempts_terminal"] = row.get("status") in terminal
        row["candidate_complete"] = (
            row.get("eligible") is True and row.get("status") == "complete"
            and passed_certificate(row.get("selection_stationarity")))
        row["rank_unconstrained"] = None
        if min_active1:
            row["rank_min_active1"] = None
    candidates = [row for row in rows if row.get("status") != "rejected_identifiability"]
    comparison_complete = bool(candidates) and all(row["candidate_complete"] for row in candidates)
    ranking_scope = ("pending" if not complete else "complete_candidate_comparison" if comparison_complete
                     else "eligible_survivors_only" if any(row["candidate_complete"] for row in candidates)
                     else "no_eligible_candidates")
    for row in rows:
        row["candidate_comparison_complete"] = comparison_complete
        row["ranking_scope"] = ranking_scope
    if complete:
        eligible = sorted((r for r in rows if r["candidate_complete"]), key=lambda r: (
            r["selection_bic"], tuple(r["families"]), r["scheme"], r["lambda"]))
        secondary = 0
        for index, row in enumerate(eligible, 1):
            row["rank_unconstrained"] = index
            if min_active1 and row["min_active1"]:
                secondary += 1
                row["rank_min_active1"] = secondary
    return {"complete": complete, "attempts_terminal": complete,
            "candidate_comparison_complete": comparison_complete, "ranking_scope": ranking_scope,
            "candidate_count": len(candidates),
            "eligible_candidate_count": sum(row["candidate_complete"] for row in candidates),
            "excluded_candidate_count": len(rows) - len(candidates), "rows": rows}


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    fields = sorted({key for row in rows for key in row})
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return stream.getvalue().encode()


def run_audit(args):
    # Snapshot before lazy imports, then check again before any fitting/caching.
    code = code_snapshot()
    settings = settings_from_args(args)
    data, provenance = load_data(args.data, args.truth_metadata)
    manifest = make_manifest(provenance, settings, code)
    if code_snapshot() != code:
        raise ValueError("Code changed while preparing the audit; rerun after edits finish.")
    planning = plan(manifest)
    if args.dry_run:
        return dict(planning, dry_run=True, settings=settings, max_new_tasks=args.max_tasks,
                    design_check=provenance["design_check"], input_design_check=provenance["input_design_check"],
                    design_basis=provenance["design_basis"], retained_input_indices=provenance["retained_input_indices"])
    design = provenance["design_check"]
    if design["status"] != "design_pass_only":
        raise ValueError(
            f"Training design blocked: rank {design['rank']}/{design['columns']}; "
            f"constant slopes={design['constant_or_numerically_constant_slopes']}; "
            f"duplicate pairs={design['exact_duplicate_slope_pairs']}. "
            "Canonical TRAIN basis failed validation; no fitting permitted.")
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_bytes(root / "manifest.json", encoded(manifest), immutable=True)
        runner = AuditRunner(root, manifest, data, args.max_tasks)
        pilots = {}
        for names, audit in zip(settings["families"], manifest["audits"]):
            pilots[tuple(names)] = (runner.pilot(names) if audit["status"] != "known_nonidentifiable"
                                    else {"status": "rejected_identifiability"})
        tables = {}
        for budget in settings["budgets"]:
            rows = [runner.candidate(names, scheme, lam, budget, pilots[tuple(names)], audit)
                    for names, audit in zip(settings["families"], manifest["audits"])
                    for scheme in settings["schemes"] for lam in settings["lambdas"]]
            table = ranked(rows, settings["min_active1"])
            tables[str(budget)] = table
            if table["complete"]:
                atomic_bytes(root / f"leaderboard-budget-{budget}.json", encoded(table), immutable=True)
                atomic_bytes(root / f"leaderboard-budget-{budget}.csv", csv_bytes(table["rows"]), immutable=True)
        seen = {}
        catalog = sorted(runner.records.values(), key=lambda r: (r["request"]["start"]["index"], r["task_id"]))
        for entry in catalog:
            group = dict(entry["request"])
            group.pop("start")
            group.pop("cluster_order", None)
            key = (digest(group), entry["parameter_fingerprint"])
            entry["duplicate_initialization_of"] = seen.get(key) if key[1] is not None else None
            if key[1] is not None:
                seen.setdefault(key, entry["task_id"])
        task_counts = {phase: sum(r["request"]["phase"] == phase for r in catalog)
                       for phase in ("unpenalized", "penalized", "refit", "warm_refit")}
        calibration_ids = {task for pilot in pilots.values() for task in pilot.get("tasks", [])
                           if task is not None}
        lambda_zero_ids = {task for table in tables.values() for row in table["rows"]
                           if row["lambda"] == 0 for task in row.get("fit_tasks", []) if task is not None}
        new_calibration = len(calibration_ids & runner.new_task_ids)
        calibration_counts = {
            "planned": planning["calibration_task_budget"], "attempted": len(calibration_ids),
            "new": new_calibration, "cached": len(calibration_ids) - new_calibration,
            "shared_with_lambda_zero": len(calibration_ids & lambda_zero_ids),
            "calibration_only": len(calibration_ids - lambda_zero_ids)}
        report = {"manifest_fingerprint": digest(manifest), "plan": planning,
                  "complete": all(t["complete"] for t in tables.values()) and
                              all(p["status"] != "pending" for p in pilots.values()),
                  "new_tasks": runner.new_tasks, "records": catalog,
                  "task_counts": {"unique_total": len(catalog), "cached": len(catalog) - runner.new_tasks,
                                  "by_phase": task_counts, "new_by_phase": runner.new_tasks_by_phase,
                                  "calibration": calibration_counts},
                  "pilots": {"+".join(k): v for k, v in pilots.items()}, "budgets": tables}
        report.update(attempts_terminal=report["complete"], candidate_comparison_complete=(
            report["complete"] and all(t["candidate_comparison_complete"] for t in tables.values())))
        report.update(status="complete" if report["complete"] else "task_limit_reached",
                      current_task=None, last_task=runner.last_task, updated_at_unix=time.time())
        runner.check_code()
        atomic_bytes(root / "progress.json", encoded(report))
        return report


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run_audit(args)
    except (ValueError, OSError, KeyError) as exc:
        print(f"revision audit: {exc}", file=sys.stderr)
        return 1
    summary = result if args.dry_run else {
        "complete": result["complete"], "new_tasks": result["new_tasks"],
        "attempts_terminal": result["attempts_terminal"],
        "candidate_comparison_complete": result["candidate_comparison_complete"],
        "calibration": result["task_counts"]["calibration"],
        "cached_or_new_records": len(result["records"]), "output_root": str(args.output_root),
        "manifest_fingerprint": result["manifest_fingerprint"]}
    print(json.dumps(plain(summary), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
