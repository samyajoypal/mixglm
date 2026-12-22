"""Validate the chain of inputs and export aggregate results, without refitting."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.revision.applications import application_diagnostics as diag
from experiments.revision.applications import application_inference as inference
from experiments.revision.applications import application_validation as v
from experiments.revision.applications import frozen_applications as f, count_runner


def export(root):
    cfg = f.check(root)
    base = root/f.VERSION

    def digest(path):
        return f.sha256(Path(path).read_bytes())

    def load(label):
        return json.loads((base/(label+".json")).read_bytes())

    result = dict(protocol=digest(base/"freeze.json"))
    extension = load("count_exchange")
    if extension["freeze"] != result["protocol"] or extension["source"] != digest(count_runner.__file__):
        raise ValueError("Check count exchange provenance")
    diagnostics = load("diagnostics")
    counts = [Counter(), Counter()]
    seen = set()
    for task, r in f.report.records(base/"rand"):
        if tuple(task["families"]) == f.PAIRS["rand"]:
            if r["count_exchange_source"] != extension["source"]:
                raise ValueError("Wrong count routing")
            seen.add(task["fold"])
            if task["fold"] < 5 and "ebic" in r:
                for counter, comp in zip(counts, r["ebic"]["components"]):
                    counter.update(comp["active"])
    if seen != set(range(6)):
        raise ValueError("Missing RAND results")
    result["rand_fold_inclusion_counts"] = counts
    for name in f.PAIRS:
        val, stats = load(name+"_validation"), load(name+"_inference")
        audit = diagnostics[name]
        if (val["source"] != digest(v.__file__) or stats["source"] != digest(inference.__file__)
                or val["freeze"] != result["protocol"] or stats["freeze"] != result["protocol"]
                or stats["validation"] != digest(base/(name+"_validation.json"))):
            raise ValueError("Inconsistent inputs")
        if not stats["issues"]:
            if (audit["source"] != digest(diag.__file__)
                    or audit["inference"] != digest(base/(name+"_inference.json"))
                    or audit["max_relative_curvature_error"] > 1e-3):
                raise ValueError("Numerical diagnostics failed")
            slopes = stats["coefficients"]
            age, sex = ("xage", "female") if name == "rand" else ("RIDAGEYR", "RIAGENDR")
            contrast = np.array([(slopes[0][field]["estimate"]-slopes[1][field]["estimate"])*scale
                                 for field, scale in ((age, 10.), (sex, 1.))])
            q = contrast @ np.linalg.solve(stats["joint"]["covariance"], contrast)
            np.testing.assert_allclose(q, stats["joint"]["chi2"])
        for rule in ("full", "ebic"):
            table = val[rule]["models"]
            if len(table) != (5 if name == "rand" else 14):
                raise ValueError("Incomplete leaderboard")
            if "issue" not in val[rule]:
                a, b = [table["+".join(pair)] for pair in (f.PAIRS[name], f.COMPARATORS[name])]
                parts = val[rule]["paired_parts"]
                np.testing.assert_equal(sum(p["n"] for p in parts), a["n"])
                np.testing.assert_allclose(a["log_score"]-b["log_score"],
                                           sum(p["n"]*p["delta"] for p in parts)/a["n"], atol=1e-10)
        result[name] = dict(target=cfg["targets"][name], comparator=cfg["comparators"][name],
                            validation=val, fixed_inference=stats, diagnostics=audit)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    v.record(args.output, export(args.folder))
