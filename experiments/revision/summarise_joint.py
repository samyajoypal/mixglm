"""Verify completeness and summarise the benchmark and archived Wald records."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path

import numpy as np

from experiments.revision.audit_joint_wald import TRUTHS, SIZES
from experiments.revision.benchmark_joint_information import GRID, PAIRS


def load(path):
    return json.loads(path.read_text())


def speed(times, baseline):
    ratio = np.asarray(times) / np.asarray(baseline)
    if not np.all(np.isfinite(ratio) & (ratio > 0)):
        raise ValueError("Invalid timing")
    return dict(median_ms=float(np.median(times)), median_ratio=float(np.median(ratio)),
                range=[float(ratio.min()), float(ratio.max())], louis_faster=int(sum(ratio > 1)))


def benchmark(path):
    rows = []
    methods = ["louis", "jax", "scalar_fd", "score_fd"]
    for pair in PAIRS:
        for n, p, k in GRID:
            row = load(path / f"{pair[0]}-{n}-{p}-{k}.json")
            if ([row["n"], row["p"], row["k"]] != [n, p, k] or not row["passed"]
                    or row["names"] != [pair[j%2] for j in range(k)]
                    or (rows and row["settings"] != rows[0]["settings"])):
                raise ValueError("Inconsistent benchmark")
            for m in methods:
                v = row["raw_ms"][m]
                if len(v) != 5 or np.median(v) != row["median_ms"][m] or min(v) <= 0:
                    raise ValueError("Check repetitions and medians")
            rows.append(row)

    def summary(group):
        baseline = [r["median_ms"]["louis"] for r in group]
        return dict(count=len(group), **{
            m: speed([r["median_ms"][m] for r in group], baseline) for m in methods})

    return dict(settings=rows[0]["settings"], all=summary(rows),
                by_k={k: summary([r for r in rows if r["k"] == k]) for k in (1, 2, 3, 5, 8)},
                first_ms={m: np.median([r["first_ms"][m] for r in rows]) for m in methods},
                max_error={m: max(r["errors"][m] for r in rows) for m in methods})


def pairs(root):
    check = load(root / "pairs.json")
    old = load(root / "pairs_timing.json")
    expected = {p for group in check["groups"].values()
                for p in combinations_with_replacement(group, 2)}
    for data in (check, old):
        if (len(data["rows"]) != len(expected) or len(expected) != 138
                or {tuple(r["pair"]) for r in data["rows"]} != expected):
            raise ValueError("Incorrect pair grid")
    if not all(r["passed"] for r in check["rows"]):
        raise ValueError("Failed matrix validation")
    rows = old["rows"]
    def times(m):
        if any(len(r["raw_ms"][m]) != 5 for r in rows):
            raise ValueError("Check repetitions")
        return [np.median(r["raw_ms"][m]) for r in rows]
    return dict(count=len(rows), flags=dict(Counter(r["structural_flag"] for r in check["rows"])),
                max_fd_error=max(max(r["normalised_max_error"]) for r in check["rows"]),
                vectorized_ms=np.median(times("vectorized")),
                comparison=speed(times("rowwise"), times("vectorized")),
                max_error=max(r["error"] for r in rows))


def wald(path):
    output = []
    for dgm in TRUTHS:
        for n in SIZES:
            cell = load(path / f"{dgm}-{n}.json")
            rows = cell["rows"]
            if (cell["dgm"] != dgm or cell["n"] != n or
                    [r["id"] for r in rows] != [f"coverage-{dgm}-n{n}-r{i:04d}" for i in range(500)]):
                raise ValueError("Incomplete coverage cell")
            names = {"summed", "joint", "alternative"}
            if dgm != "gaussian_t":
                names.add("ratio")
            for r in rows:
                eligible = r["old_valid"] and not r["issues"]
                if set(r["tests"]) != (names if eligible else set()):
                    raise ValueError("Incomplete tests")
            tested = [r["tests"] for r in rows if r["tests"]]
            tests = {}
            for key in sorted(names):
                vals = [t[key]["p"] for t in tested]
                if not all(0 <= v <= 1 for v in vals):
                    raise ValueError("Invalid p-value")
                count = sum(v < .05 for v in vals)
                rate = count/len(vals) if vals else None
                tests[key] = dict(rejections=count, rate=rate,
                    mcse=math.sqrt(rate*(1-rate)/len(vals)) if vals else None,
                    coverage=sum(t[key]["covered"] for t in tested)/len(rows))
            output.append(dict(dgm=dgm, n=n, planned=len(rows), eligible=len(tested),
                originally_valid=sum(r["old_valid"] for r in rows), tests=tests,
                issues=dict(Counter(i for r in rows for i in r["issues"])),
                max_information_error=max(r["info_error"] for r in rows),
                max_covariance_error=max((r["cov_error"] for r in rows if r["old_valid"]), default=None)))
    return output


def missing(root):
    results = []
    data = load(root / "missing.json")
    for n in SIZES:
        rows = data[str(n)]["rows"]
        refs = load(root / "wald" / f"poisson_nb2-{n}.json")["rows"]
        if len(rows) != 500 or [r["id"] for r in rows] != [r["id"] for r in refs]:
            raise ValueError("Incomplete information comparison")
        observed = np.array([r["observed"]["p"] for r in rows])
        frozen = np.array([r["frozen"]["p"] for r in rows])
        np.testing.assert_allclose(observed, [r["tests"]["summed"]["p"] for r in refs], atol=1e-9)
        ratio = np.array([r["frozen"]["se"] / r["observed"]["se"] for r in rows])
        if not (np.all((ratio > 0) & (ratio <= 1+1e-9)) and np.all((0 <= frozen) & (frozen <= 1))):
            raise ValueError("Invalid standard errors or p-values")
        difference = (frozen < .05).astype(float) - (observed < .05)
        results.append(dict(n=n, observed=int(sum(observed < .05)), frozen=int(sum(frozen < .05)),
                            median_se_ratio=np.median(ratio), excess_rejections=difference.mean(),
                            paired_mcse=difference.std(ddof=1)/math.sqrt(len(rows))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    report = dict(benchmark=benchmark(a.root / "timings"), pairs=pairs(a.root),
                  wald=wald(a.root / "wald"), missing_information=missing(a.root))
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
