"""Read-only reconstruction of frozen Scenario C family-labelled coverage.

Run from any directory with the project's Python. No fitting or output writes.
The historical Git snapshot is evidence for the implementation, not an attested
runtime commit: the archived run metadata does not contain a Git revision.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from statistics import NormalDist
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mixglm.model.mixture_glm import MixtureGLM
from mixglm.model.component import ComponentSpec
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.sim.components import (
    gaussian_sampler, student_t_sampler, gamma_sampler, lognormal_sampler,
    poisson_sampler, nb2_sampler, zip_sampler,
)
from mixglm.sim.design import DesignConfig, make_design
from mixglm.sim.mixture import SimComponent, sample_mixture
from mixglm.utils.standardize import Standardizer

REVISION = "6e071d43"
SOURCE = ROOT / "experiments/simulations/paper_outputs/v4_positive_repaired_20260624_b"


def historical(path):
    return subprocess.check_output(
        ["git", "show", f"{REVISION}:{path}"], cwd=ROOT, text=True,
    )


def node(source, name):
    return next(item for item in ast.parse(source).body if getattr(item, "name", None) == name)


def semantic_equal(left, right):
    return ast.dump(ast.parse(left), include_attributes=False) == ast.dump(
        ast.parse(right), include_attributes=False
    )


def main():
    master_path = "experiments/simulations/master_run.py"
    master = historical(master_path)
    setup = node(master, "setup_example")
    scenario = node(master, "run_scenario_c")
    coordinate_sources = {}
    for path in ["src/mixglm/sim/design.py", "src/mixglm/utils/standardize.py"]:
        old = historical(path)
        current = (ROOT / path).read_text()
        equal = semantic_equal(old, current)
        if not equal:
            raise RuntimeError(f"Coordinate reconstruction requires the historical implementation of {path}")
        coordinate_sources[path] = {
            "historical_sha256": hashlib.sha256(old.encode()).hexdigest(),
            "current_semantically_identical": equal,
        }

    # Execute only the historical DGP definition, not the experiment's main driver.
    env = dict(globals())
    exec(compile(ast.Module(body=[setup], type_ignores=[]), master_path, "exec"), env)
    historical_setup = env["setup_example"]

    # Verify the historical Louis packing maps beta[k][j] to component k, not a sorted component.
    louis_path = "src/mixglm/inference/louis.py"
    louis = historical(louis_path)
    packing_nodes = [node(louis, name) for name in ["LouisParamIndex", "_build_index", "_pack_theta"]]
    packing_env = dict(globals())
    exec(compile(ast.Module(body=packing_nodes, type_ignores=[]), louis_path, "exec"), packing_env)
    register_defaults()
    components = [ComponentSpec(FAMILIES.create(name), IdentityLink())
                  for name in ["gaussian", "student_t"]]
    index = packing_env["_build_index"](components, 5)
    coordinate_markers = [np.arange(5) + 100.0, np.arange(5) + 200.0]
    packed = packing_env["_pack_theta"](
        pi=np.array([0.6, 0.4]), betas=coordinate_markers,
        extras=[{"log_sigma2": 0.0}, {"log_sigma": 0.0, "log_nu_m2": np.log(2.0)}],
        components=components, idx=index,
    )
    for k in range(2):
        for j in range(5):
            assert packed[index.names.index(f"beta[{k}][{j}]")] == coordinate_markers[k][j]

    model_path = "src/mixglm/model/mixture_glm.py"
    model_source = historical(model_path)
    model_node = node(model_source, "MixtureGLM")
    table = next(item for item in model_node.body if getattr(item, "name", None) == "inference_table")
    table_source = ast.get_source_segment(model_source, table)
    assert 'theta_hat = np.asarray(se_res.theta_hat, dtype=float)' in table_source
    assert 'names = list(se_res.param_names)' in table_source
    assert '"estimate": theta_hat' in table_source
    assert not any(isinstance(item, ast.Call) and
                   ((isinstance(item.func, ast.Name) and item.func.id == "sorted") or
                    (isinstance(item.func, ast.Attribute) and item.func.attr in {"sort", "argsort"}))
                   for item in ast.walk(table))

    alignment_if = next(item for item in ast.walk(scenario)
                        if isinstance(item, ast.If) and any(
                            isinstance(child, ast.Assign) and any(
                                isinstance(target, ast.Name) and target.id == "swapped"
                                for target in child.targets)
                            for child in item.body))
    raw_path = SOURCE / "raw_results.json"
    raw = json.loads(raw_path.read_text())
    z = NormalDist().inv_cdf(0.975)
    coverage = defaultdict(list)
    allocations = Counter()
    first = None

    for rows in raw["C"]:
        if not rows or rows[0]["example_id"] not in (1, 4):
            continue
        head = rows[0]
        _, X, _, truth_components, _, family_order = historical_setup(
            head["example_id"], head["n"], 5, sparsity=False,
            rng=np.random.default_rng(head["seed"]),
        )
        scaler = Standardizer(intercept_col=0).fit(X)
        truths = [scaler.beta_to_fit_scale(c.beta) for c in truth_components]
        matches = set()
        for row in rows:
            match = re.fullmatch(r"beta\[(\d+)\]\[(\d+)\]", row.get("param", ""))
            if row["method"] != "louis" or match is None:
                continue
            k, j = map(int, match.groups())
            saved_truth = row["truth"]
            own_truth, other_truth = truths[k][j], truths[1 - k][j]
            if np.isclose(saved_truth, own_truth, rtol=1e-12, atol=1e-12):
                matches.add("family_correct")
            elif np.isclose(saved_truth, other_truth, rtol=1e-12, atol=1e-12):
                matches.add("cross_family_swap")
            else:
                raise RuntimeError(f"Unexplained truth coordinate: {row}")
            half_width = z * row["se"]
            assert np.isclose(row["ci_len"], 2 * half_width, rtol=1e-10, atol=1e-12)
            assert float(abs(row["estimate"] - saved_truth) <= half_width) == row["coverage"]
            locked = float(abs(row["estimate"] - own_truth) <= half_width)
            coverage[(head["example_id"], head["n"])].append([row["coverage"], locked])
            if first is None and head["example_id"] == 1:
                first = {
                    "saved_row": row,
                    "family_order": family_order,
                    "coordinate_family": family_order[k],
                    "raw_true_betas": [c.beta.tolist() for c in truth_components],
                    "standardizer_mean": scaler.mean_.tolist(),
                    "standardizer_scale": scaler.scale_.tolist(),
                    "fit_scale_true_betas": [beta.tolist() for beta in truths],
                    "own_family_truth": float(own_truth),
                    "other_family_truth": float(other_truth),
                    "wald_interval": [row["estimate"] - half_width, row["estimate"] + half_width],
                    "family_locked_coverage": locked,
                }
        if len(matches) != 1:
            raise RuntimeError(f"Mixed alignment within a replicate: {head}")
        allocations[(head["example_id"], matches.pop())] += 1

    report = {
        "provenance": {
            "historical_revision": subprocess.check_output(
                ["git", "rev-parse", REVISION], cwd=ROOT, text=True).strip(),
            "runtime_commit_attested": False,
            "limitation": "Archived metadata has no Git revision. Historical DGP and packing reconstruct all checked coordinates.",
            "raw_path": str(raw_path),
            "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "metadata": json.loads((SOURCE / "run_metadata.json").read_text()),
            "coordinate_sources": coordinate_sources,
            "historical_setup_line": setup.lineno,
            "historical_alignment_line": alignment_if.lineno,
            "historical_alignment_rule": ast.get_source_segment(master, alignment_if),
            "historical_louis_packing_verified": True,
            "historical_inference_table_line": table.lineno,
        },
        "first_gaussian_t_coordinate": first,
        "replicate_alignment_counts": [
            {"example_id": ex, "alignment": alignment, "replicates": count}
            for (ex, alignment), count in sorted(allocations.items())
        ],
        "coefficient_average_coverage": [
            {"example_id": ex, "n": n, "coefficient_rows": len(values),
             "saved": float(np.mean(values, axis=0)[0]),
             "family_locked": float(np.mean(values, axis=0)[1])}
            for (ex, n), values in sorted(coverage.items())
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
