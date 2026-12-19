"""Freeze and simulate RAND-calibrated count data, without fitting any model.

The source is a FULL-DATA calibration, including full-data feature selection.
These simulations are not honest held-out empirical RAND performance. Train
and test covariates are independent draws with replacement from the saved
empirical design; their source rows can overlap. Responses and latent labels
are freshly and independently generated in each split, never resampled from y.
"Input scale" means the columns of full_data_design.npz, not unprocessed RAND
variables. Any later standardization must be learned on simulated training X.

The second DGM is a homogeneous family stress control, NOT a fitted homogeneous
calibration or a moment-matched projection: both saved component mean functions
and pi are retained, while both families use the archived NB2 dispersion.
There is no single-component NB2 fit or control inferred from these artifacts.

Each replication has one NPZ containing data AND evaluation-only truth, and a
JSON sidecar containing extras, diagnostics, seeds and fingerprints. Runners
must use load_runner_inputs(), not pass the whole archive to a fitting method:
z, source row indices, generating parameters and support are evaluation-only.
The loader returns X/y and feature names only; y_test is for evaluation, not fit.

Default: two pilot replications. Production requires --replications 100.
--dry-run verifies the calibration and frozen-root compatibility but writes
nothing and draws no samples. No fitting budget enters the seed derivation.
Exact archived float64 log-likelihood equality is a fail-closed prerequisite;
numerical-environment drift must be investigated, not hidden by a fit/tolerance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mixglm.em.responsibilities import compute_responsibilities
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.poisson import PoissonFamily
from mixglm.links.log import LogLink
from mixglm.model import ComponentSpec
from mixglm.utils.standardize import Standardizer
from mixglm.em.responsibilities import observed_loglik_from_log_terms
from scipy.special import gammaln


DEFAULT_SOURCE = PROJECT_ROOT / (
    "experiments/real_data/targeted_outputs/rand_final_inference_v2_lower_penalty"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments/revision/calibrated_rand_pilot"
SCHEMA_VERSION = 1
SEED_NAMESPACE = "mixglm.calibrated_rand.v1"
QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
RUNNER_KEYS = ("X_train", "y_train", "X_test", "y_test", "feature_names")
LINK_CONSTANTS = {"name": "log", "eta_min": -700.0, "eta_max": 700.0, "mu_floor": 1e-12}


def canonical_json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_fingerprint(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": sha256(data), "bytes": len(data)}


def _finite(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers.")
    return array.astype(float)


def _validate_design(X, y, names) -> None:
    if X.ndim != 2 or min(X.shape) < 1 or y.shape != (X.shape[0],):
        raise ValueError("X must be nonempty (n, p); y must have shape (n,).")
    if not np.all(X[:, 0] == 1.0):
        raise ValueError("The first design column must be an exact unit intercept.")
    if np.any(y < 0) or np.any(y != np.floor(y)) or np.any(y >= 2**63):
        raise ValueError("y must contain nonnegative int64-representable counts.")
    if names.shape != (X.shape[1],) or not all(isinstance(v, str) and v for v in names):
        raise ValueError("feature_names must contain one nonempty string per column.")
    if names[0] != "Intercept" or len(set(names)) != len(names):
        raise ValueError("feature_names must be unique, starting with 'Intercept'.")


def archived_loglik(X, y, betas, pi, extras) -> float:
    """Replay the historical float64 formula, solely to verify archived files.

    This reference deliberately retains the old arithmetic; new fitting uses
    the cancellation-free family implementations and is checked separately.
    """
    terms = np.empty((len(y), 2))
    for k in range(2):
        mu = np.clip(LogLink().inverse(X @ betas[k] + np.zeros(len(y))), 1e-12, None)
        if k == 0:
            ll = y * np.log(mu) - mu - gammaln(y + 1.0)
        else:
            r = 1.0 / np.exp(extras[k]["log_alpha"])
            p = r / (r + mu)
            ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                  + r * np.log(p) + y * np.log(mu / (r + mu)))
        terms[:, k] = np.log(pi[k]) + ll
    return observed_loglik_from_log_terms(terms)


def current_loglik(X, y, betas, pi, extras) -> float:
    """Evaluate the same fixed model using the current numerical implementation."""
    components = [
        ComponentSpec(PoissonFamily(), LogLink()),
        ComponentSpec(NegativeBinomial2Family(), LogLink()),
    ]
    return compute_responsibilities(
        X=X, y=y, components=components, betas=betas, pi=pi, extras=extras
    )[1]


def load_calibration(source_dir: Path = DEFAULT_SOURCE) -> dict:
    """Read trusted LOCAL archives; allow pickle only for existing feature_names."""
    source_dir = Path(source_dir).resolve()
    paths = {name: source_dir / name for name in ("post_lasso_model.json", "full_data_design.npz")}
    fingerprints = {name: file_fingerprint(path) for name, path in paths.items()}
    model = json.loads(paths["post_lasso_model.json"].read_text())
    design_path = paths["full_data_design.npz"]
    with np.load(design_path, allow_pickle=False) as data:
        if set(data.files) != {"X", "y", "feature_names", "keep_idx"}:
            raise ValueError("Expected exactly X, y, feature_names, keep_idx in the design archive.")
        X, y = _finite(data["X"], "X"), _finite(data["y"], "y")
        keep = data["keep_idx"]
    # Only this explicitly named field of the trusted local source is unpickled.
    with np.load(design_path, allow_pickle=True) as data:
        names = data["feature_names"]
    _validate_design(X, y, names)
    p = X.shape[1]
    if (keep.shape != (p,) or keep.dtype.kind not in "iu" or keep[0] != 0
            or np.any(keep < 0) or len(np.unique(keep)) != p):
        raise ValueError("keep_idx must be distinct original column indices, starting at zero.")
    if model["families"] != ["poisson", "nb2"]:
        raise ValueError("The calibration must have the archived Poisson/NB2 family order.")
    beta_fit = _finite(model["betas_fit_scale"], "betas_fit_scale")
    beta_saved = _finite(model["betas_input_scale"], "betas_input_scale")
    pi = _finite(model["pi"], "pi")
    if beta_fit.shape != (2, p) or beta_saved.shape != (2, p):
        raise ValueError("Both beta arrays must have shape (2, number of design columns).")
    if pi.shape != (2,) or np.any(pi <= 0) or abs(pi.sum() - 1.0) > 1e-14:
        raise ValueError("pi must contain two positive probabilities summing to one.")
    extras = model["extras"]
    if (not isinstance(extras, list) or len(extras) != 2 or extras[0] != {}
            or not isinstance(extras[1], dict) or set(extras[1]) != {"log_alpha"}):
        raise ValueError("Expected empty Poisson extras and NB2 log_alpha only.")
    log_alpha = _finite(extras[1]["log_alpha"], "log_alpha")
    if log_alpha.ndim != 0:
        raise ValueError("log_alpha must be scalar.")
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        alpha = np.exp(log_alpha)
        size = 1.0 / alpha
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(size) or size <= 0:
        raise ValueError("NB2 alpha and reciprocal size must be positive and finite.")
    scaler = Standardizer(intercept_col=0).fit(X)
    beta = np.array([scaler.beta_to_original_scale(b) for b in beta_fit])
    if not np.array_equal(beta, beta_saved):
        raise ValueError("Reconstructed input-scale beta does not exactly match the archive.")
    support = [np.flatnonzero(b[1:] != 0.0).astype(int).tolist() for b in beta]
    active = [[j + 1 for j in indices] for indices in support]
    active_names = [[str(names[j]) for j in indices] for indices in active]
    masks = np.asarray(model["coef_masks"])
    expected_masks = beta != 0.0
    expected_masks[:, 0] = True
    if (model["active_sets"] != active or model["active_features"] != active_names
            or masks.dtype.kind != "b" or not np.array_equal(masks, expected_masks)):
        raise ValueError("Archived active sets, masks and feature-name mapping disagree with beta.")
    saved = float(_finite(model["loglik"], "loglik").reshape(()))
    fit_ll = archived_loglik(scaler.transform(X), y, beta_fit, pi, extras)
    input_ll = archived_loglik(X, y, beta, pi, extras)
    if fit_ll != saved or input_ll != saved:
        raise ValueError(
            f"Exact saved loglik verification failed: saved={saved!r}, "
            f"fit_scale={fit_ll!r}, input_scale={input_ll!r}."
        )
    stable_ll = current_loglik(X, y, beta, pi, extras)
    stable_tolerance = 1e-9
    if not np.isfinite(stable_ll) or abs(stable_ll - saved) > stable_tolerance:
        raise ValueError("Current likelihood differs materially from the verified calibration.")
    if fingerprints != {name: file_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Calibration source files changed while being read.")
    X.flags.writeable = y.flags.writeable = beta.flags.writeable = False
    return {
        "X": X, "y": y, "feature_names": names.astype(str), "keep_idx": keep,
        "beta": beta, "model": model,
        "sources": {name: {"path": str(paths[name]), **fp} for name, fp in fingerprints.items()},
        "verification": {"saved_loglik": saved, "fit_scale_loglik": fit_ll,
                         "input_scale_loglik": input_ll, "exact_equality": True,
                         "current_loglik": stable_ll, "current_absolute_tolerance": stable_tolerance,
                         "historical_formula_replay": True},
        "standardizer": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                         "ddof": 0, "intercept_column": 0},
    }


def _integer(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def stream_seed(seed: int, dgm: str, rep: int, split: str, stream: str) -> int:
    """SHA-256 first 128 bits, big endian; independent of sizes/order/fit budgets."""
    key = [SEED_NAMESPACE, _integer(seed, "seed", 0), dgm,
           _integer(rep, "rep", 0), split, stream]
    return int.from_bytes(hashlib.sha256(canonical_json(key)).digest()[:16], "big")


def build_manifest(calibration: dict, *, n_train=1000, n_test=2000, replications=2,
                   seed=20261026) -> dict:
    n_train = _integer(n_train, "n_train", 1)
    n_test = _integer(n_test, "n_test", 1)
    replications = _integer(replications, "replications", 1)
    seed = _integer(seed, "seed", 0)
    model = calibration["model"]
    log_alpha = float(model["extras"][1]["log_alpha"])
    alpha = float(np.exp(log_alpha))
    dgms = {}
    for name, families, extras, description in (
        ("heterogeneous_calibrated", ["poisson", "nb2"], [{}, {"log_alpha": log_alpha}],
         "Archived full-data Poisson/NB2 calibration; not held-out empirical performance."),
        ("homogeneous_family_stress", ["nb2", "nb2"], [{"log_alpha": log_alpha}] * 2,
         "Homogeneous family stress control, NOT a fitted homogeneous calibration or "
         "moment-matched projection. Same component means/pi; common saved NB2 alpha."),
    ):
        dgms[name] = {
            "description": description, "families": families,
            "generating_beta_input_scale": calibration["beta"].tolist(),
            "true_pi": list(model["pi"]), "extras": [dict(e) for e in extras],
            "alpha": [alpha if f == "nb2" else 0.0 for f in families],
            "nb2_size": [1.0 / alpha if f == "nb2" else None for f in families],
            "active_slope_columns": model["active_sets"],
            "active_features": model["active_features"], "link": dict(LINK_CONSTANTS),
            "support_definition": "Exact nonzero input-scale slopes; intercept excluded.",
        }
    plan = []
    for name in dgms:
        for rep in range(replications):
            plan.append({
                "dgm": name, "replication": rep, "npz": f"{name}/rep_{rep:04d}.npz",
                "sidecar": f"{name}/rep_{rep:04d}.json",
                "seeds": {split: {stream: stream_seed(seed, name, rep, split, stream)
                                   for stream in ("rows", "labels", "response_0", "response_1")}
                          for split in ("train", "test")},
            })
    return {
        "schema_version": SCHEMA_VERSION,
        "interpretation": "Full-data calibration, not honest held-out empirical performance. "
                          "No tuning to empirical metrics or desired method wins.",
        "sources": calibration["sources"], "verification": calibration["verification"],
        "preparation_source_sha256": file_fingerprint(Path(__file__))["sha256"],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__},
        "calibration": {"n": len(calibration["y"]), "p": calibration["X"].shape[1],
                        "feature_names": calibration["feature_names"].tolist(),
                        "original_column_indices": calibration["keep_idx"].tolist(),
                        "betas_fit_scale": model["betas_fit_scale"],
                        "reconstructed_standardizer": calibration["standardizer"],
                        "input_scale": "Exactly the saved design, already preprocessed; "
                                       "not raw RAND variables. No new standardization here."},
        "sampling": {"n_train": n_train, "n_test": n_test, "replications": replications,
                     "seed": seed, "production_replications_reference": 100,
                     "covariates": "Independent empirical row draws with replacement; overlap allowed.",
                     "responses": "Fresh independent labels/responses per split; archived y is never sampled.",
                     "generator": "numpy.random.Generator(PCG64)",
                     "seed_derivation": "SHA256(canonical JSON [namespace, seed, DGM, rep, split, stream]); "
                                        "first 128 bits big-endian, no fitting-budget dependence.",
                     "seed_namespace": SEED_NAMESPACE, "nb2_variance": "mu + alpha * mu**2",
                     "nb2_sampling": "negative_binomial(n=1/alpha, p=n/(n+mu))",
                     "quantile_levels": list(QUANTILES), "quantile_method": "linear"},
        "runner_input_keys": list(RUNNER_KEYS),
        "evaluation_only_npz_keys": ["true_family_order", "generating_beta_input_scale", "true_pi",
                                     "true_slope_support", "z_train", "z_test",
                                     "row_indices_train", "row_indices_test"],
        "truth_contract": "Use load_runner_inputs: never expose z, row indices, support or generating "
                          "parameters to fitting/selection. Test responses are evaluation-only. "
                          "Ground truth remains on input scale after any runner standardization.",
        "dgms": dgms, "simulation_plan": plan,
    }


def component_means(X: np.ndarray, dgm: dict) -> np.ndarray:
    beta = np.asarray(dgm["generating_beta_input_scale"], dtype=float)
    link = dgm["link"]
    return np.column_stack([
        np.maximum(np.exp(np.clip(X @ b, link["eta_min"], link["eta_max"])), link["mu_floor"])
        for b in beta
    ])


def draw_responses(X: np.ndarray, dgm: dict, seeds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Draw labels and counts with distinct fixed streams, never using archived y."""
    rng = np.random.Generator(np.random.PCG64(seeds["labels"]))
    z = rng.choice(len(dgm["families"]), size=len(X), p=dgm["true_pi"])
    mu = component_means(X, dgm)
    y = np.empty(len(X), dtype=np.int64)
    for k, family in enumerate(dgm["families"]):
        rng = np.random.Generator(np.random.PCG64(seeds[f"response_{k}"]))
        selected = z == k
        if family == "poisson":
            y[selected] = rng.poisson(mu[selected, k])
        elif family == "nb2":
            size = dgm["nb2_size"][k]
            y[selected] = rng.negative_binomial(size, size / (size + mu[selected, k]))
        else:
            raise ValueError(f"Unsupported generating family: {family}")
    return y, z.astype(np.int64)


def count_diagnostics(y: np.ndarray, z: np.ndarray, k: int, quantiles=QUANTILES) -> dict:
    return {"n": len(y), "zero_fraction": float(np.mean(y == 0)),
            "mean": float(np.mean(y)), "variance": float(np.var(y)),
            "quantiles": {str(q): float(v) for q, v in zip(quantiles, np.quantile(y, quantiles))},
            "max": int(np.max(y)), "latent_counts": np.bincount(z, minlength=k).tolist()}


def generate_replication(calibration: dict, manifest: dict, entry: dict) -> tuple[dict, dict]:
    dgm = manifest["dgms"][entry["dgm"]]
    beta = np.asarray(dgm["generating_beta_input_scale"], dtype=float)
    arrays = {"feature_names": np.asarray(manifest["calibration"]["feature_names"], dtype=str),
              "true_family_order": np.asarray(dgm["families"], dtype=str),
              "generating_beta_input_scale": beta, "true_pi": np.asarray(dgm["true_pi"]),
              "true_slope_support": beta[:, 1:] != 0.0}
    diagnostics = {}
    for split in ("train", "test"):
        seeds = entry["seeds"][split]
        rng = np.random.Generator(np.random.PCG64(seeds["rows"]))
        rows = rng.integers(len(calibration["X"]), size=manifest["sampling"][f"n_{split}"])
        X = calibration["X"][rows].copy()
        y, z = draw_responses(X, dgm, seeds)
        arrays.update({f"X_{split}": X, f"y_{split}": y, f"z_{split}": z,
                       f"row_indices_{split}": rows})
        diagnostics[split] = count_diagnostics(y, z, len(dgm["families"]),
                                             manifest["sampling"]["quantile_levels"])
    return arrays, diagnostics


def load_runner_inputs(path: Path) -> dict:
    """Strict allowlist: return no labels, source indices or other oracle truth."""
    with np.load(path, allow_pickle=False) as data:
        inputs = {key: data[key].copy() for key in RUNNER_KEYS}
    for split in ("train", "test"):
        X, y = _finite(inputs[f"X_{split}"], "X"), _finite(inputs[f"y_{split}"], "y")
        _validate_design(X, y, inputs["feature_names"])
    return inputs


def _write_or_verify(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing altered existing artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def prepare(*, source_dir=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, n_train=1000,
            n_test=2000, replications=2, seed=20261026, dry_run=False) -> dict:
    calibration = load_calibration(Path(source_dir))
    manifest = build_manifest(calibration, n_train=n_train, n_test=n_test,
                              replications=replications, seed=seed)
    manifest_bytes = canonical_json(manifest)
    manifest_hash = sha256(manifest_bytes)
    root = Path(output_root).resolve()
    if root == Path(source_dir).resolve() or Path(source_dir).resolve() in root.parents:
        raise ValueError("Output root must not be inside the calibration source directory.")
    frozen = {"manifest.json": manifest_bytes, "manifest.sha256": (manifest_hash + "\n").encode()}
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        for name, content in frozen.items():
            path = root / name
            if not path.is_file() or path.read_bytes() != content:
                raise ValueError("Refusing altered/incompatible manifest or nonempty unfrozen output root.")
    summary = {"dry_run": bool(dry_run), "output_root": str(root),
               "manifest_sha256": manifest_hash, "verification": calibration["verification"],
               "datasets": len(manifest["simulation_plan"]), "dgms": list(manifest["dgms"]),
               "n_train": n_train, "n_test": n_test, "replications": replications}
    if dry_run:
        return summary
    for name, content in frozen.items():
        _write_or_verify(root / name, content)
    # The complete manifest, including every DGM and seed, is on disk before any draw.
    for entry in manifest["simulation_plan"]:
        arrays, diagnostics = generate_replication(calibration, manifest, entry)
        buffer = io.BytesIO()
        if any(value.dtype.hasobject for value in arrays.values()):
            raise ValueError("Generated archives must not contain pickle-backed object arrays.")
        np.savez_compressed(buffer, **arrays)
        npz_bytes = buffer.getvalue()
        record = {"manifest_sha256": manifest_hash, **entry,
                  "extras": manifest["dgms"][entry["dgm"]]["extras"],
                  "diagnostics": diagnostics, "npz_sha256": sha256(npz_bytes),
                  "arrays": {key: {"shape": list(value.shape), "dtype": value.dtype.str,
                                   "sha256": sha256(np.ascontiguousarray(value).tobytes())}
                             for key, value in arrays.items()}}
        record["record_sha256"] = sha256(canonical_json(record))
        _write_or_verify(root / entry["npz"], npz_bytes)
        _write_or_verify(root / entry["sidecar"], canonical_json(record))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE,
                        help="Trusted local archived fit/design directory.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--replications", type=int, default=2,
                        help="Pilot default 2; production protocol reference 100 (explicit opt-in).")
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary = prepare(**vars(args))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(canonical_json(summary).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
