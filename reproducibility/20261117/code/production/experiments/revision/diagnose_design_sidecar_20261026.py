"""Read-only train diagnostics; stdout only, no fitting or random draws.

Population covariate frequencies and frozen-DGM expectations are separate
planning quantities. Never reads test arrays, latent labels, or archived y.
Run with python -B to avoid bytecode writes. --self-test runs synthetic checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.revision.design_basis import fit_design_basis


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def separation_lp(X, y, names, method="highs"):
    """Seek X_pos d=0, X_zero d<=0, sum(X_zero d)<0 with |d_j|<=1.

    Center/range scale while retaining an intercept, preserving column space.
    The box fixes scale only; any strict recession direction can be rescaled.
    A negative optimum certifies Poisson separation to numerical tolerance,
    not mixture identifiability. Residual checks guard the LP witness.
    """
    A = np.array(X, dtype=float, copy=True)
    spans = np.ptp(A[:, 1:], axis=0)
    A[:, 1:] = (A[:, 1:] - A[0, 1:]) / np.where(spans > 0, spans, 1)
    positive, zero = A[y > 0], A[y == 0]
    result = linprog(zero.sum(axis=0), A_ub=zero if len(zero) else None,
                     b_ub=np.zeros(len(zero)) if len(zero) else None,
                     A_eq=positive if len(positive) else None,
                     b_eq=np.zeros(len(positive)) if len(positive) else None,
                     bounds=[(-1, 1)] * A.shape[1], method=method,
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    out = {"method": method, "success": bool(result.success),
           "message": result.message,
           "positive_design_rank": int(np.linalg.matrix_rank(positive)) if len(positive) else 0}
    if result.success:
        dz, dp = zero @ result.x, positive @ result.x
        eq = float(np.max(np.abs(dp), initial=0))
        inequality = float(np.max(dz, initial=0))
        out.update(objective=float(result.fun), positive_residual=eq,
                   inequality_violation=inequality,
                   strictly_decreased_zero_rows=int(np.sum(dz < -1e-7)),
                   zero_direction_min=float(np.min(dz, initial=0)),
                   separation_detected=bool(result.fun < -1e-7 and eq < 1e-7 and inequality < 1e-7),
                   scaled_direction={str(name): float(v) for name, v in zip(names, result.x)
                                     if abs(v) > 1e-7})
    return out


def cell_summary(X, y, population, names):
    cells = []
    for j, name in enumerate(names[1:], start=1):
        values, counts = np.unique(population[:, j], return_counts=True)
        mode = values[np.argmax(counts)]
        if len(values) > 10 and np.max(counts) < 0.95 * len(population):
            continue
        # Include low-cardinality imputed indicators and aggregate sparse time.
        levels = values if len(values) <= 10 and name != "time" else [None]
        for level in levels:
            train = X[:, j] == level if level is not None else X[:, j] != mode
            pop = population[:, j] == level if level is not None else population[:, j] != mode
            yy = y[train]
            cells.append({"feature": name, "level": None if level is None else float(level),
                          "cell": "nonmodal" if level is None or level != mode else "modal",
                          "population_n": int(pop.sum()), "train_n": len(yy),
                          "positive_n": int(np.sum(yy > 0)), "zero_n": int(np.sum(yy == 0)),
                          "response_sum": int(yy.sum()),
                          "response_max": int(yy.max()) if len(yy) else None})
    return cells


def archived_fit_diagnostics(root):
    """Recheck saved TRAIN coefficients, not fits or test performance."""
    output = []
    groups = {"canonical_poisson_smoke_20261026": "heterogeneous_calibrated",
              "canonical_poisson_control_smoke_20261026": "homogeneous_family_stress",
              "canonical_mixture_short_profile_20261026": "heterogeneous_calibrated"}
    for group, dgm in groups.items():
        with np.load(root / dgm / "rep_0000.npz", allow_pickle=False) as archive:
            X, y = archive["X_train"], archive["y_train"]
        for path in sorted((root.parent / group / "starts").glob("*.json")):
            before = fingerprint(path)
            saved = json.loads(path.read_text())
            record, request = saved["record"], saved["request"]
            coordinates = record["coefficient_coordinates"]
            reduced = X[:, coordinates["retained_input_indices"]]
            eta = reduced @ np.array(record["betas_original_scale"]).T
            names = np.array(coordinates["feature_names"])
            mask = np.array(record["support"]["mask"][0])
            extras = record["model"]["extras"]
            output.append({"path": str(path), "sha256": before, "phase": request["phase"],
                           "lambda": request["lam"], "families": request["families"],
                           "historical_code_fingerprint": request["code_fingerprint"],
                           "historical_stationarity_passed": record["stationarity"]["passed"],
                           "historical_stationarity_codes": record["stationarity"]["history"],
                           "eta_min": eta.min(axis=0).tolist(), "eta_max": eta.max(axis=0).tolist(),
                           "below_historical_mean_floor": (eta < np.log(1e-12)).sum(axis=0).tolist(),
                           "at_link_clip": (np.abs(eta) >= 700).sum(axis=0).tolist(),
                           "extras": extras,
                           "nb2_alpha_mu_max": [float(np.max(np.exp(e["log_alpha"] + eta[:, k])))
                                                if "log_alpha" in e else None
                                                for k, e in enumerate(extras)],
                           "first_component_support_lp": separation_lp(reduced[:, mask], y, names[mask])})
            assert before == fingerprint(path)
    return output


def assess(root):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert fingerprint(manifest_path) == (root / "manifest.sha256").read_text().strip()
    source = Path(manifest["sources"]["full_data_design.npz"]["path"])
    assert fingerprint(source) == manifest["sources"]["full_data_design.npz"]["sha256"]
    with np.load(source, allow_pickle=False) as archive:
        population = archive["X"][:, manifest["calibration"]["population_basis"]["retained_indices"]]
    names = manifest["calibration"]["feature_names"]
    watched = [manifest_path, root / "manifest.sha256", source]
    for info in manifest["sources"].values():
        assert fingerprint(info["path"]) == info["sha256"]
        if Path(info["path"]) not in watched:
            watched.append(Path(info["path"]))
    for entry in manifest["simulation_plan"]:
        watched.extend([root / entry["npz"], root / entry["sidecar"]])
    before = {str(path): fingerprint(path) for path in watched}
    out = {"manifest_sha256": before[str(manifest_path)], "population_n": len(population),
           "columns": len(names), "training": {}, "planning_only": {}}
    for entry in manifest["simulation_plan"]:
        path = root / entry["npz"]
        sidecar = json.loads((root / entry["sidecar"]).read_text())
        assert fingerprint(path) == sidecar["npz_sha256"]
        assert sidecar["manifest_sha256"] == out["manifest_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            X, y = archive["X_train"], archive["y_train"]
            assert archive["feature_names"].tolist() == names
        basis = fit_design_basis(X, names)
        reduced = basis.transform(X)
        metadata = basis.to_metadata()
        out["training"][entry["dgm"]] = {
            "n": len(y), "positive_n": int(np.sum(y > 0)), "zero_n": int(np.sum(y == 0)),
            "mean": float(y.mean()), "variance": float(y.var()), "max": int(y.max()),
            "distinct_design_rows": len(np.unique(X, axis=0)),
            "rank": basis.rank, "excluded_names": metadata["excluded_names"],
            "excluded_details": metadata["excluded"],
            "condition_normalized": metadata["condition_number_normalized"],
            "cells": cell_summary(X, y, population, names),
            "lp": [separation_lp(reduced, y, basis.retained_names, method)
                   for method in ("highs-ds", "highs-ipm")]}
    for name, dgm in manifest["dgms"].items():
        beta, pi = np.array(dgm["generating_beta_input_scale"]), np.array(dgm["true_pi"])
        eta = population @ beta.T
        mu = np.maximum(np.exp(np.clip(eta, -700, 700)), 1e-12)
        nonzero = np.empty_like(mu)
        for k, family in enumerate(dgm["families"]):
            alpha = np.exp(dgm["extras"][k]["log_alpha"]) if family == "nb2" else 0
            logp0 = -np.log1p(alpha * mu[:, k]) / alpha if alpha else -mu[:, k]
            nonzero[:, k] = -np.expm1(logp0)
        rare = []
        for j, feature in enumerate(names[1:], 1):
            values, counts = np.unique(population[:, j], return_counts=True)
            if counts.max() < 0.95 * len(population):
                continue
            selected = population[:, j] != values[np.argmax(counts)]
            q = float(selected.mean())
            event_rates = (nonzero[selected].sum(axis=0) / len(population)) * pi
            rare.append({"feature": feature, "population_n": int(selected.sum()),
                         "q": q, "p_absent_n500": float((1-q)**500),
                         "n_for_95pct_one": int(np.ceil(np.log(.05)/np.log1p(-q))),
                         "joint_component_positive_rates": event_rates.tolist(),
                         "n_for_expected_10_component_positives": (10/event_rates).tolist()})
        out["planning_only"][name] = {
            "pi": pi.tolist(), "alpha": [float(np.exp(e["log_alpha"])) if e else 0 for e in dgm["extras"]],
            "component_eta_min": eta.min(axis=0).tolist(), "component_eta_max": eta.max(axis=0).tolist(),
            "component_mean_floor_n": (eta < np.log(1e-12)).sum(axis=0).tolist(),
            "expected_component_positives_n500": (500 * pi * nonzero.mean(axis=0)).tolist(),
            "rare_patterns": rare}
    assert before == {str(path): fingerprint(path) for path in watched}
    out["input_hashes_verified_unchanged"] = before
    out["historical_train_fits"] = archived_fit_diagnostics(root)
    return out


def self_test():
    X = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=float)
    for method in ("highs-ds", "highs-ipm"):
        assert separation_lp(X, np.array([1, 2, 0, 0]), ["i", "x"], method)["separation_detected"]
        assert not separation_lp(X, np.array([1, 0, 2, 0]), ["i", "x"], method)["separation_detected"]
        assert not separation_lp(np.ones((4, 2)), np.array([1, 0, 2, 0]), ["i", "alias"], method)["separation_detected"]
        assert separation_lp(X, np.zeros(4), ["i", "x"], method)["separation_detected"]
        assert not separation_lp(X, np.ones(4), ["i", "x"], method)["separation_detected"]
        rescaled = X.copy()
        rescaled[:, 1] = 1e6 * X[:, 1] + 3
        assert separation_lp(rescaled, np.array([1, 2, 0, 0]), ["i", "x"], method)["separation_detected"]
    print("12 synthetic LP assertions passed (two solvers, six cases each).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "scratch/canonical_rand_pilot_20261026")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        print(json.dumps(assess(args.root), indent=2, allow_nan=False))
