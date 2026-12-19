"""Recalculate joint information and Wald tests from fixed-model coverage archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.inference import vectorized_louis, linear_wald, nonlinear_wald
from mixglm.inference.hypotheses import _change_coordinates
from mixglm.inference.louis import _build_index, _unpack_theta
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec
from mixglm.utils.standardize import Standardizer


TRUTHS = {
    "poisson_nb2": (["poisson", "nb2"], [.6, -.6]),
    "gamma_lognormal": (["gamma", "lognormal"], [.55, -.45]),
    "gaussian_t": (["gaussian", "student_t"], [1.3, -1.6]),
}
SIZES = (500, 1000, 1500)


def discrepancy(value, saved):
    saved = np.asarray(saved, float)
    if saved.shape != value.shape:
        raise ValueError("Matrix dimensions differ")
    err = np.max(abs(value - saved)) / max(1., np.max(abs(saved)))
    if not np.isfinite(err) or err > 1e-7:
        raise ValueError(f"Archive discrepancy: {err}")
    return float(err)


def _read(root, task):
    folder = root / task["id"]
    return tuple((folder / name).read_bytes() for name in
                 ("input.json", "input.npz", "coverage-budget-50.json"))


def audit_one(root, task, files=None):
    source, raw, saved = _read(root, task) if files is None else files
    meta = json.loads(source)
    if meta["spec"] != task or hashlib.sha256(raw).hexdigest() != meta["npz_sha256"]:
        raise ValueError("Input or task mismatch")
    with np.load(io.BytesIO(raw)) as data:
        x, y = data["X_train"], data["y_train"]
    record = json.loads(saved)
    order, rows = record["family_order"], record["rows"]
    names, target = TRUTHS[task["dgm"]]
    if (len(x) != task["n_train"] or [order] != task["families"]
            or meta["truth"]["families"] != names or sorted(order) != sorted(names)):
        raise ValueError("Unexpected sample or family labels")
    families = [FAMILIES.create(name) for name in order]
    comps = [ComponentSpec(f, LINKS.create(f.default_link_name)) for f in families]
    p = x.shape[1]
    idx = _build_index(comps, p)
    if [r["parameter"] for r in rows] != idx.names:
        raise ValueError("Archive coordinates differ")
    scaler = Standardizer().fit(x)
    block = np.column_stack([scaler.beta_to_original_scale(e) for e in np.eye(p)])
    a = np.eye(len(rows))
    for s in idx.beta_slices:
        a[s, s] = block
    np.testing.assert_allclose(a, record["jacobian"], rtol=1e-12, atol=1e-12)
    estimates = np.array([r["estimate"] for r in rows])
    pi, beta, extras = _unpack_theta(np.linalg.solve(a, estimates), components=comps, idx=idx)
    fit = vectorized_louis(y=y, X=scaler.transform(x), components=comps, pi=pi,
                           betas=beta, extras=extras)
    info_error = discrepancy(fit.info, record["information_fit_coordinates"])
    result = _change_coordinates(fit, a)
    np.testing.assert_allclose(result.theta_hat, estimates, atol=1e-12)
    old_valid = record["valid_information"] and all(r["valid"] for r in rows)
    lp = record["count_recession_lp"]
    if old_valid and (any(record["boundary_diagnostics"].values()) or
                      ("poisson" in names and not (lp["success"] and not lp["separation_detected"]))):
        raise ValueError("Inconsistent original decision")
    c = np.zeros((2, len(rows)))
    for family, sign in zip(names, (1., -1.)):
        b = idx.beta_slices[order.index(family)]
        c[:, b.start+1:b.start+3] = sign * np.eye(2)
    truth = np.array([r["truth"] for r in rows])
    np.testing.assert_allclose(c @ truth, target, atol=1e-12)
    b0, b1 = np.asarray(meta["truth"]["beta_input_scale"])
    np.testing.assert_allclose((b0-b1)[1:3], target, atol=1e-12)
    out = dict(id=task["id"], info_error=info_error, old_valid=old_valid, issues=fit.issues,
               stationarity=fit.stationarity, tests={},
               decrement=fit.newton_decrement if np.isfinite(fit.newton_decrement) else None)
    if not old_valid:
        return out
    out["cov_error"] = discrepancy(result.cov, record["covariance_input_coordinates"])
    np.testing.assert_allclose(result.se, [r["se"] for r in rows], rtol=1e-7, atol=1e-10)
    if fit.issues:
        return out
    tests = dict(summed=linear_wald(result, c.sum(axis=0), sum(target)),
                 joint=linear_wald(result, c, target),
                 alternative=linear_wald(result, c[0]))
    if "gaussian" not in names:
        tests["ratio"] = nonlinear_wald(result, lambda t: np.exp(c[0] @ t),
                                        lambda t: np.exp(c[0] @ t)*c[0], np.exp(target[0]))
    for key, w in tests.items():
        covered = w.pvalue >= .05
        if key == "alternative":
            covered = bool(w.intervals[0, 0] <= target[0] <= w.intervals[0, 1])
        out["tests"][key] = dict(p=w.pvalue, covered=covered)
    return out


def _prefetch(root, tasks, readers):
    # Bound memory and outstanding requests on the shared filesystem.
    with ThreadPoolExecutor(max_workers=readers) as pool:
        for i in range(0, len(tasks), 4*readers):
            batch = tasks[i:i+4*readers]
            futures = [pool.submit(_read, root, t) for t in batch]
            yield from zip(batch, futures)


def run(root, manifest, output, readers=8):
    register_defaults()
    register_links()
    tasks = json.loads(manifest.read_text())["tasks"]["production"]
    by_id = {t["id"]: t for t in tasks if t["experiment"] == "coverage"}
    if len(by_id) != 4500:
        raise ValueError("Expected 4,500 unique fixed-model records")
    output.mkdir(parents=True, exist_ok=True)
    for dgm in TRUTHS:
        for n in SIZES:
            start = time.perf_counter()
            records = []
            cell = [by_id[f"coverage-{dgm}-n{n}-r{i:04d}"] for i in range(500)]
            for task, future in _prefetch(root, cell, readers):
                try:
                    records.append(audit_one(root, task, future.result()))
                except Exception as exc:
                    raise RuntimeError(f"Audit failed at {task['id']}") from exc
            payload = dict(dgm=dgm, n=n, readers=readers, elapsed=time.perf_counter()-start, rows=records)
            path = output / f"{dgm}-{n}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, allow_nan=False) + "\n")
            tmp.replace(path)
            print(path, sum(bool(r["tests"]) for r in records), payload["elapsed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "manifest", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--readers", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    run(args.archive, args.manifest, args.output, args.readers)
