"""Generate frozen RAND-calibrated data on a nonredundant population basis.

This is a simulation calibration, not an empirical train/test transformation.
The runner must still learn its own basis and scaling on TRAIN only. Original
aliased coefficients are preserved for provenance, not treated as identifiable
support targets. The historical generator and its artifacts remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
import io
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from experiments.revision import design_basis
from experiments.revision import prepare_calibrated_rand as legacy


def canonical_view(original):
    view = design_basis.canonicalize_calibration(original)
    truth = view["truth"]
    if not truth["mapped_support_recovery_available"]:
        raise ValueError("Canonical support has unresolved numerical alias uncertainty; do not freeze this DGM.")
    if not np.array_equal(np.asarray(truth["mapped_slope_support"], dtype=bool),
                          view["beta_canonical"][:, 1:] != 0.0):
        raise ValueError("Mapped support disagrees with the numerical generating coefficients.")
    canonical = dict(original)
    canonical.update(X=view["X_canonical"], beta=view["beta_canonical"],
                     feature_names=view["feature_names_canonical"],
                     keep_idx=np.asarray(view["basis"].retained_original_indices))
    model = copy.deepcopy(original["model"])
    beta = canonical["beta"]
    active = [np.flatnonzero(b[1:] != 0.0) + 1 for b in beta]
    model["active_sets"] = [a.tolist() for a in active]
    model["active_features"] = [[str(canonical["feature_names"][j]) for j in a] for a in active]
    canonical["model"] = model
    return canonical, view


def build_manifest(original, **settings):
    canonical, view = canonical_view(original)
    manifest = legacy.build_manifest(canonical, **settings)
    manifest["schema_version"] = "canonical-rand-1"
    manifest["source_code"] = {
        name: legacy.file_fingerprint(Path(module.__file__))
        for name, module in (("generator", legacy), ("design_basis", design_basis))
    }
    manifest["source_code"]["canonical_wrapper"] = legacy.file_fingerprint(Path(__file__))
    manifest["original_calibration"] = {
        "feature_names": original["feature_names"].tolist(),
        "original_column_indices": original["keep_idx"].tolist(),
        "beta_input_scale": original["beta"].tolist(),
        "beta_fit_scale": original["model"]["betas_fit_scale"],
        "standardizer": original["standardizer"],
    }
    manifest["calibration"] = {
        "n": len(canonical["y"]), "p": canonical["X"].shape[1],
        "feature_names": canonical["feature_names"].tolist(),
        "original_column_indices": canonical["keep_idx"].tolist(),
        "input_scale": "Retained columns of archived design; no new standardization.",
        "population_basis": view["metadata"], "original_truth_mapping": view["truth"],
        "linear_predictor_max_abs_error": float(np.max(np.abs(
            original["X"] @ original["beta"].T - canonical["X"] @ canonical["beta"].T))),
    }
    manifest["evaluation_only_npz_keys"] += [
        "original_X_train", "original_X_test", "original_beta_input_scale", "original_feature_names"]
    manifest["truth_contract"] += (
        " The population-basis coefficients define this DGM; original aliased support is not "
        "an identifiable target. A further TRAIN-only reduction can make additional targets "
        "unavailable. Preserve original truth and evaluate extrapolation separately.")
    return canonical, manifest


def prepare(*, source_dir=legacy.DEFAULT_SOURCE, output_root, n_train=500, n_test=1000,
            replications=1, seed=20261026, dry_run=False):
    original = legacy.load_calibration(Path(source_dir))
    calibration, manifest = build_manifest(original, n_train=n_train, n_test=n_test,
                                            replications=replications, seed=seed)
    contents = legacy.canonical_json(manifest)
    fingerprint = legacy.sha256(contents)
    root = Path(output_root).resolve()
    source = Path(source_dir).resolve()
    if root == source or source in root.parents:
        raise ValueError("Output root must not be inside the calibration source directory.")
    frozen = {"manifest.json": contents, "manifest.sha256": (fingerprint + "\n").encode()}
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        if any(not (root / name).is_file() or (root / name).read_bytes() != data
               for name, data in frozen.items()):
            raise ValueError("Refusing incompatible manifest or unfrozen output root.")
    summary = {"output_root": str(root), "dry_run": bool(dry_run),
               "manifest_sha256": fingerprint, "datasets": len(manifest["simulation_plan"]),
               "original_p": original["X"].shape[1], "canonical_p": calibration["X"].shape[1],
               "verification": original["verification"],
               "linear_predictor_max_abs_error": manifest["calibration"]["linear_predictor_max_abs_error"]}
    if dry_run:
        return summary
    for name, data in frozen.items():
        legacy._write_or_verify(root / name, data)
    for entry in manifest["simulation_plan"]:
        arrays, diagnostics = legacy.generate_replication(calibration, manifest, entry)
        arrays.update(original_beta_input_scale=original["beta"],
                      original_feature_names=original["feature_names"])
        for split in ("train", "test"):
            arrays[f"original_X_{split}"] = original["X"][arrays[f"row_indices_{split}"]]
        if any(value.dtype.hasobject for value in arrays.values()):
            raise ValueError("Generated arrays must not require pickle.")
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        npz_bytes = buffer.getvalue()
        record = {"manifest_sha256": fingerprint, **entry,
                  "truth": manifest["dgms"][entry["dgm"]],
                  "feature_names": manifest["calibration"]["feature_names"],
                  "population_basis": manifest["calibration"]["population_basis"],
                  "original_truth_mapping": manifest["calibration"]["original_truth_mapping"],
                  "diagnostics": diagnostics, "npz_sha256": legacy.sha256(npz_bytes),
                  "arrays": {key: {"shape": list(value.shape), "dtype": value.dtype.str,
                                   "sha256": legacy.sha256(np.ascontiguousarray(value).tobytes())}
                             for key, value in arrays.items()}}
        record["record_sha256"] = legacy.sha256(legacy.canonical_json(record))
        legacy._write_or_verify(root / entry["npz"], npz_bytes)
        legacy._write_or_verify(root / entry["sidecar"], legacy.canonical_json(record))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=legacy.DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--replications", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = prepare(**vars(args))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(legacy.canonical_json(result).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
