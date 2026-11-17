"""Audit retained Gamma/lognormal records, without importing or calling a fitter.

Only historical DGM, standardization, and parameter-packing definitions execute.
Outputs default to a private scratch directory; source artifacts are read-only.
The historical source revision is a reconstruction reference, NOT a runtime
attestation. Run with the project's Python from any working directory.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from statistics import NormalDist
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logsumexp


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "paper_outputs/v7_gamma_lognormal_full_inference_20260817"
OUTPUT = ROOT / "scratch/gamma_inference_audit_20261026"
REVISION = "db0c6cdef2e2aa72c751835a06d4860766fecb6e"
Z95 = NormalDist().inv_cdf(0.975)
MASTER = "experiments/simulations/master_run.py"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def definition(source, name):
    return next(n for n in ast.parse(source).body if getattr(n, "name", None) == name)


def parameter_type(param):
    if param.startswith("beta["):
        return "regression"
    return "mixing" if param.startswith("eta_pi[") else "nuisance"


class HistoricalReconstruction:
    """Load selected historical definitions only; no experiment driver or EM."""

    def __init__(self, revision=REVISION):
        self.revision = git("rev-parse", revision)
        self.sources = {}
        self.evidence = {}
        self.env = {"__name__": __name__, "np": np, "dataclass": dataclass}
        for path, names in [
            ("src/mixglm/links/base.py", ["BaseLink"]),
            ("src/mixglm/links/identity.py", ["IdentityLink"]),
            ("src/mixglm/links/log.py", ["LogLink"]),
            ("src/mixglm/sim/design.py", ["DesignConfig", "_ar1_cov", "make_design"]),
            ("src/mixglm/sim/components.py", ["_get", "_pos", "gamma_sampler", "lognormal_sampler"]),
            ("src/mixglm/sim/mixture.py", ["SimComponent", "MixtureSimResult", "normalize_pi", "sample_mixture"]),
            ("src/mixglm/utils/standardize.py", ["Standardizer"]),
            (MASTER, ["setup_example"]),
            ("src/mixglm/inference/louis.py", ["LouisParamIndex", "_build_index", "_pack_theta"]),
        ]:
            self.execute(path, names)
        families = []
        for filename, classname in [("gamma", "GammaFamily"), ("lognormal", "LogNormalFamily")]:
            path = f"src/mixglm/families/{filename}.py"
            cls = definition(self.source(path), classname)
            # Only the actual historical transform and naming methods are needed.
            cls.bases = []
            cls.body = [n for n in cls.body if getattr(n, "name", None) in
                        {"extra_param_names", "transform_extra"}]
            self.execute_nodes(path, [cls])
            families.append(SimpleNamespace(family=self.env[classname]()))
        self.components = families
        self.index = self.env["_build_index"](families, 5)
        markers = [np.arange(5) + 100., np.arange(5) + 200.]
        packed = self.env["_pack_theta"](
            pi=np.array([.55, .45]), betas=markers,
            extras=[{"log_shape": np.log(30.)}, {"log_sigma": 0.}],
            components=families, idx=self.index,
        )
        mapping = dict(zip(self.index.names, packed))
        for k in range(2):
            for j in range(5):
                if mapping[f"beta[{k}][{j}]"] != markers[k][j]:
                    raise ValueError("Historical packing changes the family coordinate")
        if not np.isclose(mapping["eta_pi[0]"], np.log(.55 / .45)):
            raise ValueError("Unexpected mixing-logit packing")
        if mapping["extra[0].log_shape_t"] != np.log(30.) or mapping["extra[1].log_sigma_t"] != 0:
            raise ValueError("Unexpected nuisance packing")
        model = self.source("src/mixglm/model/mixture_glm.py")
        cls = definition(model, "MixtureGLM")
        table = next(n for n in cls.body if getattr(n, "name", None) == "inference_table")
        table_text = ast.get_source_segment(model, table)
        required = ['X_use = self._X_fit_scale(X)', 'theta_hat = np.asarray(se_res.theta_hat, dtype=float)',
                    'names = list(se_res.param_names)', '"estimate": theta_hat',
                    'ci_lo = theta_hat - zc * se', 'ci_hi = theta_hat + zc * se']
        if not all(s in table_text for s in required):
            raise ValueError("Historical inference-table contract changed")
        if any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", ""))
               in {"sort", "sorted", "argsort"} for n in ast.walk(table)):
            raise ValueError("Unexpected sorting in historical inference table")
        self.evidence["packing"] = {"verified": True, "ordered_parameters": self.index.names,
                                    "marker_values": mapping,
                                    "inference_table_line": table.lineno}

    def source(self, path):
        if path not in self.sources:
            content = subprocess.check_output(["git", "show", f"{self.revision}:{path}"], cwd=ROOT)
            self.sources[path] = content.decode()
            self.evidence[path] = {"historical_sha256": sha256(content), "definitions": {}}
        return self.sources[path]

    def execute_nodes(self, path, nodes):
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
        exec(compile(module, f"{self.revision}:{path}", "exec"), self.env)

    def execute(self, path, names):
        source = self.source(path)
        nodes = [definition(source, name) for name in names]
        for node in nodes:
            self.evidence[path]["definitions"][node.name] = {"line": node.lineno, "end_line": node.end_lineno}
        self.execute_nodes(path, nodes)

    def reconstruct(self, n, seed):
        sim, X, kind, comps, pi, families = self.env["setup_example"](
            2, n, 5, sparsity=False, rng=np.random.default_rng(seed))
        if families != ["gamma", "lognormal"] or kind != "positive":
            raise ValueError("Unexpected historical family ordering")
        scaler = self.env["Standardizer"](intercept_col=0).fit(X)
        truth = {"eta_pi[0]": float(np.log(pi[0]) - np.log(pi[1])),
                 "extra[0].log_shape_t": float(np.log(comps[0].extra["shape"])),
                 "extra[1].log_sigma_t": float(np.log(comps[1].extra["sigma"]))}
        for k, comp in enumerate(comps):
            for j, value in enumerate(scaler.beta_to_fit_scale(comp.beta)):
                truth[f"beta[{k}][{j}]"] = float(value)
        return sim, X, comps, scaler, truth


def point_estimate_checks(rows, sim, X, comps, scaler):
    """Replay the joint density at saved coordinates, never optimize it."""
    estimates = {r["param"]: float(r["estimate"]) for r in rows}
    betas = [np.array([estimates[f"beta[{k}][{j}]"] for j in range(5)]) for k in range(2)]
    raw_betas = [scaler.beta_to_original_scale(b) for b in betas]
    direct = sum(np.linalg.norm(comps[k].beta - raw_betas[k]) for k in range(2))
    crossed = sum(np.linalg.norm(comps[k].beta - raw_betas[1 - k]) for k in range(2))
    pi0 = expit(estimates["eta_pi[0]"])
    shape = np.exp(estimates["extra[0].log_shape_t"])
    sigma = np.exp(estimates["extra[1].log_sigma_t"])
    Xfit = scaler.transform(X)
    y = np.clip(sim.y, 1e-300, None)
    mean = np.clip(np.exp(np.clip(Xfit @ betas[0], -700, 700)), 1e-12, None)
    scale = np.clip(mean / shape, 1e-300, None)
    gamma_ll = (shape - 1) * np.log(y) - y / scale - gammaln(shape) - shape * np.log(scale)
    lognormal_ll = -np.log(y) - np.log(sigma) - .5 * np.log(2 * np.pi) - (np.log(y) - Xfit @ betas[1]) ** 2 / (2 * sigma ** 2)
    ll = logsumexp(np.column_stack([np.log(pi0) + gamma_ll, np.log1p(-pi0) + lognormal_ll]), axis=1).sum()
    head = rows[0]
    return {"replayed_loglik": float(ll), "loglik_abs_error": float(abs(ll - head["fit_loglik"])),
            "direct_distance_abs_error": float(abs(direct - head["direct_beta_distance"])),
            "crossed_distance_abs_error": float(abs(crossed - head["crossed_beta_distance"])),
            "min_pi_abs_error": float(abs(min(pi0, 1 - pi0) - head["fit_min_pi"])),
            "replayed_allocation": "crossed" if crossed < direct else "direct",
            "gamma_weight_estimate": float(pi0), "gamma_shape_estimate": float(shape),
            "lognormal_sigma_estimate": float(sigma),
            "gamma_raw_beta_estimate": raw_betas[0].tolist(),
            "lognormal_raw_beta_estimate": raw_betas[1].tolist()}


def audit_row(row, truth):
    estimate, se, length = [float(row[x]) for x in ["estimate", "se", "ci_len"]]
    valid = bool(np.isfinite([estimate, se, length]).all() and se > 0 and length > 0)
    half = Z95 * se
    covered = bool(valid and estimate - half <= truth <= estimate + half)
    saved_covered = bool(valid and estimate - half <= row["truth"] <= estimate + half)
    return {**row, "reconstructed_truth": truth,
            "truth_abs_error": abs(row["truth"] - truth), "valid_interval": valid,
            "reconstructed_coverage": int(covered),
            "saved_coverage_reproduced": saved_covered == bool(row["coverage"]),
            "ci_length_abs_error": abs(length - 2 * half),
            "signed_error": estimate - truth, "absolute_error": abs(estimate - truth),
            "squared_error": (estimate - truth) ** 2}


def aggregate(rows, expected_seeds, params):
    """Cluster by replicate; missing/invalid intervals count as noncoverage.

    Conditional coverage is supplied separately. It agrees with unconditional
    coverage only when every planned coordinate has a valid interval.
    """
    selected = rows[rows["param"].isin(params)].copy()
    if selected.duplicated(["seed", "param"]).any():
        raise ValueError("Duplicate replicate-coordinate")
    grid = pd.MultiIndex.from_product([expected_seeds, params], names=["seed", "param"])
    aligned = selected.set_index(["seed", "param"]).reindex(grid)
    coverage = aligned["reconstructed_coverage"].fillna(0).astype(float)
    per_rep = coverage.groupby(level="seed").mean()
    valid = aligned["valid_interval"].fillna(False).astype(bool)
    p = float(coverage.mean())
    return {"Planned_Replicates": len(expected_seeds), "Replicates": int(selected["seed"].nunique()),
            "Coordinates": len(params), "Planned_Rows": len(grid), "Recorded_Rows": len(selected),
            "Valid_Intervals": int(valid.sum()), "Covered": int(coverage.sum()),
            "Coverage": p, "Conditional_Coverage": float(coverage[valid].mean()) if valid.any() else None,
            "Coverage_MCSE": float(per_rep.std(ddof=1) / np.sqrt(len(per_rep))) if len(per_rep) > 1 else None,
            "Naive_Row_MCSE": float(np.sqrt(p * (1 - p) / len(grid))),
            "Mean_Abs_Bias": float(selected["absolute_error"].mean()),
            "Mean_Absolute_Coordinate_Bias": float(selected.groupby("param")["signed_error"].mean().abs().mean()),
            "Parameter_RMSE": float(np.sqrt(selected["squared_error"].mean())),
            "Mean_SE": float(selected["se"].mean()), "CI_Length": float(selected["ci_len"].mean()),
            "SE_Success": float(selected["se_success"].mean())}


def compare_table(path, recomputed, keys, columns):
    saved = pd.read_csv(path)
    saved = saved[saved["example_id"].eq(2)]
    joint = saved.merge(recomputed, on=keys, how="outer", suffixes=("_saved", "_audit"), indicator=True,
                        validate="one_to_one")
    deltas = {}
    for column in columns:
        deltas[column] = float((joint[column + "_saved"] - joint[column + "_audit"]).abs().max())
    return {"path": str(path.relative_to(ROOT)), "rows": len(saved),
            "key_sets_equal": bool(joint["_merge"].eq("both").all()), "max_abs_differences": deltas,
            "matches_at_1e_minus_12": bool(joint["_merge"].eq("both").all() and
                                           all(v <= 1e-12 for v in deltas.values()))}


def run_audit(source=SOURCE, output=OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "scratch") or output == source or source in output.parents:
        raise ValueError("Audit output must be private scratch, outside retained records")
    metadata_path = source / "run_metadata.json"
    raw_path = source / "raw_results.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["sim_version"] != "v4_positive_repaired_louis" or metadata["scenario_C_examples"] != [2] or metadata["inference_methods"] != "louis":
        raise ValueError("Unsupported metadata; do not guess DGM/version")
    historical = HistoricalReconstruction()
    raw = json.loads(raw_path.read_text())
    expected = [(n, 100 * rep + 2) for rep in range(metadata["n_reps_c"]) for n in metadata["sample_sizes"]]
    expected_set = set(expected)
    blocks = {}
    empty = 0
    for block in raw["C"]:
        if not block:
            empty += 1
            continue
        head = block[0]
        key = (head["n"], head["seed"])
        if key in blocks or key not in expected_set:
            raise ValueError(f"Duplicate or unexpected replicate: {key}")
        if any((r["n"], r["seed"]) != key or r["example_id"] != 2 or r["scenario"] != "C" for r in block):
            raise ValueError(f"Mixed replicate block: {key}")
        blocks[key] = block
    manifest = []
    input_paths = [p for p in source.iterdir() if p.is_file()]
    frozen = ROOT / "experiments/paper_figures/csda_data/simulation_inference.csv"
    if frozen.exists():
        input_paths.append(frozen)
    for path in sorted(input_paths):
        manifest.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path.read_bytes())})
    audits, replicas, scaling, discrepancies = [], [], [], []
    names = historical.index.names
    checkpoint_paths = set((source / "checkpoints").glob("*.json"))
    expected_paths = set()
    for n, seed in expected:
        checkpoint = source / "checkpoints" / f'{metadata["sim_version"]}_C_2_{n}_{seed}.json'
        expected_paths.add(checkpoint)
        block = blocks.get((n, seed), [])
        checkpoint_equal = False
        if checkpoint.exists():
            data = checkpoint.read_bytes()
            manifest.append({"path": str(checkpoint.relative_to(ROOT)), "sha256": sha256(data)})
            checkpoint_equal = json.loads(data) == block
        record = {"n": n, "seed": seed, "recorded_rows": len(block), "checkpoint_exists": checkpoint.exists(),
                  "checkpoint_equal": checkpoint_equal, "error_rows": sum("error" in r for r in block)}
        params = [r.get("param") for r in block if "error" not in r]
        record["complete_coordinates"] = len(params) == len(names) and set(params) == set(names)
        if len(params) != len(set(params)):
            raise ValueError(f"Duplicate parameter in {n, seed}")
        sim, X, comps, scaler, truths = historical.reconstruct(n, seed)
        scale_row = {"n": n, "seed": seed}
        for j in range(5):
            scale_row[f"mean_{j}"] = float(scaler.mean_[j])
            scale_row[f"scale_{j}"] = float(scaler.scale_[j])
        scale_row["design_sha256"] = sha256(X.astype("<f8").tobytes())
        scale_row["response_sha256"] = sha256(sim.y.astype("<f8").tobytes())
        scaling.append(scale_row)
        for row in block:
            if "error" in row:
                continue
            if row["param"] not in truths or row.get("method") != "louis":
                raise ValueError("Unexpected parameter/method")
            if row["parameter_type"] != parameter_type(row["param"]):
                raise ValueError("Incorrect saved parameter class")
            result = audit_row(row, truths[row["param"]])
            audits.append(result)
            if result["truth_abs_error"] > 1e-12 or not result["saved_coverage_reproduced"]:
                discrepancies.append({"n": n, "seed": seed, "param": row["param"],
                                      "truth_abs_error": result["truth_abs_error"]})
        if block:
            head = block[0]
            candidates = json.loads(head.get("candidate_fits", "{}"))
            record.update({"selected_init": head.get("selected_init"),
                           "alignment_swapped": head.get("alignment_swapped"),
                           "allocation_mode": head.get("allocation_mode")})
            for init in metadata["scenario_C_inits"]:
                candidate = candidates.get(init, {})
                record[f"{init}_converged"] = bool(candidate.get("converged", False))
                record[f"{init}_error"] = "error" in candidate
                record[f"{init}_n_starts"] = candidate.get("n_starts")
            eligible = {key: value for key, value in candidates.items() if value.get("converged") and
                        np.isfinite(value.get("loglik", np.nan))}
            selected = head.get("selected_init")
            record["selected_converged"] = selected in eligible
            record["selected_best_recorded_loglik"] = bool(selected in eligible and
                abs(eligible[selected]["loglik"] - max(v["loglik"] for v in eligible.values())) <= 1e-10 and
                abs(eligible[selected]["loglik"] - head["fit_loglik"]) <= 1e-10)
            if record["complete_coordinates"]:
                common = ["candidate_fits", "fit_loglik", "fit_n_iter", "fit_min_pi", "alignment_swapped",
                          "allocation_mode", "direct_beta_distance", "crossed_beta_distance", "selected_init", "n_starts"]
                record["common_fields_consistent"] = all(all(r[k] == head[k] for k in common) for r in block)
                record.update(point_estimate_checks(block, sim, X, comps, scaler))
                record["analytic_derivatives_reported"] = all(r["derivative_sources"] ==
                    {"gamma:analytic": n, "lognormal:analytic": n} for r in block)
        replicas.append(record)
    df, rep = pd.DataFrame(audits), pd.DataFrame(replicas)
    summaries, coordinates, denominators, mode_summaries = [], [], [], []
    seeds = [100 * i + 2 for i in range(metadata["n_reps_c"])]
    for n in metadata["sample_sizes"]:
        data, rdata = df[df["n"].eq(n)], rep[rep["n"].eq(n)]
        denominator = {"n": n, "planned_replicates": len(seeds),
            "observed_replicates": int(rdata["recorded_rows"].gt(0).sum()),
            "complete_replicates": int(rdata["complete_coordinates"].sum()),
            "error_rows": int(rdata["error_rows"].sum()), "coordinate_rows": len(data),
            "invalid_intervals": int((~data["valid_interval"]).sum()),
            "nonpositive_se": int(data["se"].le(0).sum()),
            "saved_se_success_false": int((~data["se_success"]).sum()),
            "missing_checkpoints": int((~rdata["checkpoint_exists"]).sum()),
            "checkpoint_mismatches": int((~rdata["checkpoint_equal"]).sum()),
            "selected_fit_not_converged": int((~rdata["selected_converged"].fillna(False)).sum()),
            "crossed_allocations": int(rdata["allocation_mode"].eq("crossed").sum())}
        for init in metadata["scenario_C_inits"]:
            denominator[f"{init}_nonconverged_or_error"] = int((~rdata[f"{init}_converged"].fillna(False)).sum())
            denominator[f"{init}_selected"] = int(rdata["selected_init"].eq(init).sum())
        denominators.append(denominator)
        for group in ["regression", "mixing", "nuisance", "all"]:
            parameters = [p for p in names if group == "all" or parameter_type(p) == group]
            summaries.append({"example_id": 2, "n": n, "method": "louis", "parameter_type": group,
                              **aggregate(data, seeds, parameters)})
        for param in names:
            data_p = data[data["param"].eq(param)]
            summary = aggregate(data_p, seeds, [param])
            coordinates.append({"example_id": 2, "n": n, "method": "louis", "param": param,
                "parameter_type": parameter_type(param), **summary,
                "Truth": float(data_p["reconstructed_truth"].mean()), "Mean_Est": float(data_p["estimate"].mean()),
                "Signed_Bias": float(data_p["signed_error"].mean()),
                "Empirical_Error_SD": float(data_p["signed_error"].std(ddof=1)),
                "Binomial_Plug_In_MCSE": summary["Naive_Row_MCSE"]})
        for mode in ["direct", "crossed"]:
            mode_seeds = rdata.loc[rdata["allocation_mode"].eq(mode), "seed"].tolist()
            if mode_seeds:
                mode_summaries.append({"n": n, "allocation_mode": mode, **aggregate(
                    data[data["seed"].isin(mode_seeds)], mode_seeds, [p for p in names if p.startswith("beta[")])})
    summary_df, coord_df = pd.DataFrame(summaries), pd.DataFrame(coordinates)
    regression = summary_df[summary_df["parameter_type"].eq("regression")]
    columns = ["Mean_Abs_Bias", "Parameter_RMSE", "Mean_SE", "SE_Success", "Coverage", "Coverage_MCSE", "CI_Length", "Replicates"]
    comparisons = [compare_table(source / "table_scenario_C_main.csv", regression,
                                 ["example_id", "n", "method"], columns),
                   compare_table(source / "table_scenario_C_full_summary.csv", summary_df[~summary_df["parameter_type"].eq("all")],
                                 ["example_id", "n", "method", "parameter_type"], columns)]
    coord_legacy = coord_df.copy()
    coord_legacy["Coverage_MCSE"] = coord_legacy["Binomial_Plug_In_MCSE"]
    comparisons.append(compare_table(source / "table_scenario_C.csv", coord_legacy,
        ["example_id", "n", "method", "param"], ["Truth", "Mean_Est", "Mean_SE", "SE_Success", "Coverage", "Coverage_MCSE", "CI_Length"]))
    if frozen.exists():
        comparisons.append(compare_table(frozen, regression, ["example_id", "n", "method"], columns))
    checks = {"truth_mismatches_at_1e_minus_12": int(df["truth_abs_error"].gt(1e-12).sum()),
              "max_truth_abs_error": float(df["truth_abs_error"].max()),
              "saved_coverage_not_reproduced": int((~df["saved_coverage_reproduced"]).sum()),
              "family_locked_coverage_changes": int(df["coverage"].ne(df["reconstructed_coverage"]).sum()),
              "max_ci_length_abs_error": float(df["ci_length_abs_error"].max()),
              "alignment_swapped_replicates": int(rep["alignment_swapped"].fillna(False).sum()),
              "allocation_replay_mismatches": int(rep["allocation_mode"].ne(rep["replayed_allocation"]).sum()),
              "not_best_recorded_candidate": int((~rep["selected_best_recorded_loglik"].fillna(False)).sum()),
              "inconsistent_common_fields": int((~rep["common_fields_consistent"].fillna(False)).sum()),
              "nonanalytic_derivative_reports": int((~rep["analytic_derivatives_reported"].fillna(False)).sum())}
    for key in ["loglik_abs_error", "direct_distance_abs_error", "crossed_distance_abs_error", "min_pi_abs_error"]:
        checks[f"max_{key}"] = float(rep[key].max())
    report = {"scope": "All saved Gamma/lognormal Scenario C records; no refits, no old-data writes",
        "interpretation": "When the reported checks pass, the retained numbers reproduce as fixed-model, finite-budget regression summaries. They are not simultaneous or uniformly nominal coordinatewise coverage. Use MAE, not absolute bias, and ten regression coordinates, not all thirteen parameters.",
        "reconstruction_target": {
            "component_0": {"family": "gamma", "link": "log", "raw_beta": [-.6, .2, -.15, .15, -.1], "shape": 30., "weight": .55},
            "component_1": {"family": "lognormal", "link": "identity", "raw_beta": [1., -.35, .3, -.25, .2], "log_scale_sd": 1., "weight": .45},
            "design": "Four normal slopes with AR(1) rho=.2, plus intercept; default_rng(seed), seed=100*rep+2; n-specific training mean and SD (ddof=0).",
            "coefficient_transform": "beta_fit[j]=sd_train[j]*beta_raw[j] for slopes; beta_fit[0]=beta_raw[0]+sum(mean_train[j]*beta_raw[j]).",
            "transformed_parameters": "eta_pi[0]=log(.55/.45), extra[0].log_shape_t=log(30), extra[1].log_sigma_t=0",
        },
        "provenance": {"historical_reference_revision": historical.revision, "runtime_commit_attested": False,
            "runtime_commit_limitation": "Metadata and checkpoints record no runtime Git SHA, source hashes, or dependency versions. The reference is consistent with metadata and saved records, not an attestation.",
            "metadata": metadata, "audit_python": platform.python_version(), "audit_numpy": np.__version__,
            "audit_head": git("rev-parse", "HEAD"), "historical_sources": historical.evidence,
            "audit_script_sha256": sha256(Path(__file__).read_bytes()),
            "audit_test_sha256": sha256((ROOT / "tests/test_gamma_inference_audit.py").read_bytes()),
            "source_manifest_sha256": sha256(json.dumps(manifest, sort_keys=True).encode())},
        "inventory": {"planned_replicates": len(expected), "raw_blocks": len(raw["C"]), "empty_blocks": empty,
            "raw_coordinate_rows": len(df), "checkpoint_files": len(checkpoint_paths),
            "unexpected_checkpoint_files": len(checkpoint_paths - expected_paths),
            "other_scenario_blocks": {key: len(raw.get(key, [])) for key in ["A", "B"]}},
        "checks": checks, "denominators": denominators, "comparisons": comparisons,
        "class_summaries": summaries, "allocation_sensitivity_descriptive_only": mode_summaries,
        "discrepancies": discrepancies,
        "limits": [
            "Reference-source DGM/design/response replay is conditional on the recovered implementation; no original X/y arrays or runtime environment attestation were saved.",
            "Point estimates map beta[0] to Gamma and beta[1] to lognormal via historical packing, original-scale distances, and replayed joint likelihood. Crossed allocation is not permission to swap families.",
            "Saved SE success means covariance and SE objects existed; finite positive SEs do not establish positive-definite information or a global optimum. Full information/covariance matrices and per-start trajectories are absent.",
            "Candidate diagnostics retain one outcome per initialization strategy, not the success/failure history of each of the 50 k-means starts.",
            "Wald endpoints were not saved; reconstructed as estimate +/- normal(.975)*SE, checked against saved length and coverage. No observed-information or derivative recalculation is claimed.",
            "Regression summaries cover ten fitted-scale coefficients including intercepts, not all thirteen free parameters and not simultaneous coverage.",
            "Mean_Abs_Bias is mean absolute error, not absolute Monte Carlo bias; the separately computed mean absolute coordinate bias is different.",
            "Same seeds recur across sample sizes, so MCSEs are within-size cluster-replicate MCSEs; differences across sizes cannot be treated as independent.",
            "Five crossed-pattern fits, if found, remain in primary denominators; mode-stratified summaries are descriptive sensitivity, not replacements.",
            "No post-selection, uniform calibration, optimization stability, or new theoretical claim follows from these retained fixed-model finite-budget records.",
        ]}
    # Detect concurrent changes to any retained input before publishing the audit.
    for entry in manifest:
        if sha256((ROOT / entry["path"]).read_bytes()) != entry["sha256"]:
            raise RuntimeError(f'Input changed during audit: {entry["path"]}')
    output.mkdir(parents=True, exist_ok=True)
    (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    df.to_csv(output / "coordinate_records.csv", index=False)
    rep.to_csv(output / "replicate_checks.csv", index=False)
    pd.DataFrame(scaling).to_csv(output / "training_standardization.csv", index=False)
    coord_df.to_csv(output / "coordinate_coverage.csv", index=False)
    summary_df.to_csv(output / "class_summary.csv", index=False)
    pd.DataFrame(denominators).to_csv(output / "failure_denominators.csv", index=False)
    pd.DataFrame(mode_summaries).to_csv(output / "allocation_sensitivity.csv", index=False)
    lines = ["GAMMA/LOGNORMAL SAVED-RECORD AUDIT", "", report["scope"], report["interpretation"],
             f"Historical reconstruction reference: {historical.revision}",
             "Runtime commit attested: NO", "", "DGM AND TRAINING COORDINATES",
             json.dumps(report["reconstruction_target"], indent=2), "", "CHECKS", json.dumps(checks, indent=2),
             "", "FAILURE DENOMINATORS", pd.DataFrame(denominators).to_string(index=False),
             "", "REGRESSION SUMMARY (MAE, NOT ABSOLUTE BIAS)",
             regression[["n", "Mean_Abs_Bias", "Mean_Absolute_Coordinate_Bias", "Parameter_RMSE", "Coverage", "Coverage_MCSE", "Naive_Row_MCSE"]].to_string(index=False),
             "", "COORDINATE COVERAGE (500 planned replicates per coordinate)",
             coord_df[["n", "param", "Covered", "Valid_Intervals", "Coverage", "Coverage_MCSE"]].to_string(index=False),
             "", "COMPARISONS", json.dumps(comparisons, indent=2), "", "LIMITS", *report["limits"]]
    (output / "report.txt").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = run_audit(output=args.output)
    print(json.dumps({"output": str(args.output), "inventory": report["inventory"],
                      "checks": report["checks"], "comparisons": report["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
