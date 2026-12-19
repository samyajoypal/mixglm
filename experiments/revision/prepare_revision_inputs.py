#!/usr/bin/env python3
"""Input adapters for the revision suite; no downloads, fitting or old-data writes.

Empirical inputs MUST be raw local tables. Parkinson uses log(total_UPDRS),
participant-grouped splits and the established DDP/DDA exclusions. RAND uses
the first observed year per participant and row splits, matching the baseline
application. Imputation and category dictionaries are learned on TRAIN only;
the audit runner subsequently learns its TRAIN basis and standardization.
Full fits deliberately duplicate TRAIN as evaluation input for the existing
runner, and are labeled resubstitution, never held-out validation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

VERSION = "revision-inputs-1"
RAND_OUTCOMES = ("outpdol", "drugdol", "suppdol", "mentdol", "inpdol", "meddol",
                 "totadm", "inpmis", "mentvis", "mdvis", "notmdvis", "lnmeddol", "binexp")
DGM_FAMILIES = {"gaussian_t": ["gaussian", "student_t"],
                "gamma_lognormal": ["gamma", "lognormal"], "poisson_nb2": ["poisson", "nb2"]}


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(encoded(parts)).digest()[:8], "big")


def write_once(path, content):
    """Atomic immutable publication, including concurrent-writer protection."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Immutable artifact mismatch: {path}; use a fresh suite root")
    finally:
        tmp.unlink()


def synthetic(spec):
    from mixglm.sim import components as samplers
    from mixglm.sim.design import DesignConfig, make_design
    from mixglm.sim.mixture import SimComponent, sample_mixture
    from mixglm.links.identity import IdentityLink
    from mixglm.links.log import LogLink

    dgm = spec["dgm"]
    if dgm == "gaussian_t":
        beta = np.array([[1., .5, -.7, 1.2, -.4], [-.5, -.8, .9, -1., .6]])
        extras = [{"sigma": 1.}, {"df": 4., "scale": 1.}]
        links = [IdentityLink(), IdentityLink()]
        sampling = [samplers.gaussian_sampler, samplers.student_t_sampler]
        pi = [.6, .4]
    elif dgm == "gamma_lognormal":
        beta = np.array([[-.6, .2, -.15, .15, -.1], [1., -.35, .3, -.25, .2]])
        extras = [{"shape": 30.}, {"sigma": 1.}]
        links = [LogLink(), IdentityLink()]
        sampling = [samplers.gamma_sampler, samplers.lognormal_sampler]
        pi = [.55, .45]
    elif dgm == "poisson_nb2":
        beta = np.array([[2.5, .3, -.3, .3, -.3], [0., -.3, .3, -.3, .3]])
        extras = [{}, {"alpha": 2.}]
        links = [LogLink(), LogLink()]
        sampling = [samplers.poisson_sampler, samplers.nb2_sampler]
        pi = [.6, .4]
    else:
        raise ValueError(f"Unknown synthetic DGM: {dgm}")
    if spec["experiment"] == "support":
        sparse = np.zeros((2, 20))
        sparse[:, 0] = beta[:, 0]
        sparse[0, 1:5], sparse[1, 5:9] = beta[0, 1:], beta[1, 1:]
        beta = sparse
    names = DGM_FAMILIES[dgm]
    components = [SimComponent(name, b, link, ex, sampler)
                  for name, b, link, ex, sampler in zip(names, beta, links, extras, sampling)]
    arrays = {"feature_names": np.array(["Intercept"] + [f"x{j}" for j in range(1, beta.shape[1])])}
    for split, n in (("train", spec["n_train"]), ("test", spec["n_test"])):
        rng = np.random.default_rng(seed_for(VERSION, spec["data_seed"], split))
        X = make_design(DesignConfig(n=n, p=beta.shape[1], rho=.2), rng)
        # Existing count/gamma samplers floor tiny means. Reject such a draw
        # rather than silently change the frozen generating law.
        for component in components:
            if component.link.name == "log" and np.any(X @ component.beta < np.log(1e-12)):
                raise ValueError("Synthetic draw reaches an existing sampler floor")
        sim = sample_mixture(X=X, components=components, pi=np.array(pi), rng=rng)
        arrays.update({f"X_{split}": X, f"y_{split}": sim.y, f"z_{split}": sim.z})
    truth = {"families": names, "beta_input_scale": beta.tolist(), "pi": pi,
             "extras_sampler_scale": extras, "links": [link.name for link in links],
             "slope_support": (beta[:, 1:] != 0).tolist(), "coordinate_policy": "family_locked_input_scale"}
    return arrays, {"truth": truth, "evaluation_role": "independent_simulated_test",
                    "dgm": dgm, "design": "normal AR1 rho=.2; intercept included in p"}


def train_encode(frame, train, test, categorical=()):
    """Return unscaled numeric designs and a reproducible TRAIN-only recipe."""
    import pandas as pd

    columns_train, columns_test, names, recipe = [], [], ["Intercept"], {}
    for name in frame.columns:
        series = frame[name]
        if name in categorical or not pd.api.types.is_numeric_dtype(series):
            values = series.astype("string").fillna("<missing>")
            levels = sorted(values.iloc[train].unique().tolist())
            unknown = ~values.iloc[test].isin(levels)
            recipe[name] = {"kind": "categorical", "levels_train": levels,
                            "reference": levels[0] if levels else None,
                            "unknown_test_count": int(unknown.sum()),
                            "unknown_policy": "all-zero/reference encoding; count retained"}
            for level in levels[1:]:
                columns_train.append((values.iloc[train] == level).to_numpy(dtype=float))
                columns_test.append((values.iloc[test] == level).to_numpy(dtype=float))
                names.append(f"{name}={level}")
        else:
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, copy=True)
            values[~np.isfinite(values)] = np.nan
            observed = values[train][np.isfinite(values[train])]
            median = float(np.median(observed)) if len(observed) else 0.
            recipe[name] = {"kind": "numeric", "median_train": median,
                            "all_missing_train": not bool(len(observed))}
            columns_train.append(np.nan_to_num(values[train], nan=median))
            columns_test.append(np.nan_to_num(values[test], nan=median))
            names.append(str(name))
    if len(set(names)) != len(names):
        raise ValueError("Encoded feature names collide")
    return (np.column_stack([np.ones(len(train)), *columns_train]),
            np.column_stack([np.ones(len(test)), *columns_test]), np.array(names), recipe)


def empirical(spec):
    import pandas as pd
    from experiments.real_data.screen_real_data import split_train_test_indices

    path = Path(spec["raw_path"])
    raw = path.read_bytes()
    if sha256(raw) != spec["raw_sha256"]:
        raise ValueError("Raw input differs from frozen manifest")
    df = pd.read_csv(io.BytesIO(raw))
    if not df.columns.is_unique:
        raise ValueError("Duplicate raw-table columns")
    df = df.drop(columns=[c for c in df if str(c).startswith("Unnamed:") or c == "rownames"])
    if spec["dgm"] == "parkinsons":
        required = {"subject#", "total_UPDRS", "motor_UPDRS"}
        if not required <= set(df):
            raise ValueError(f"Raw Parkinson table requires {sorted(required)}")
        y = pd.to_numeric(df["total_UPDRS"], errors="coerce").to_numpy(float)
        groups = pd.to_numeric(df["subject#"], errors="coerce").to_numpy(float)
        ok = np.isfinite(y) & (y > 0) & np.isfinite(groups)
        row_ids = np.flatnonzero(ok)
        X = df.drop(columns=list(required) + [c for c in ("Jitter:DDP", "Shimmer:DDA") if c in df]).iloc[row_ids]
        y, groups = np.log(y[ok]), groups[ok]
        cats, split_groups = (), groups
        response = "log(total_UPDRS)"
    elif spec["dgm"] == "rand":
        required = {"zper", "year", "notmdvis"}
        if not required <= set(df):
            raise ValueError(f"Raw RAND table requires {sorted(required)}")
        # Select baseline BEFORE response filtering; never substitute a later visit.
        df = df.assign(_source_row=np.arange(len(df)))
        df = df.sort_values(["zper", "year", "_source_row"]).drop_duplicates("zper", keep="first")
        y = pd.to_numeric(df["notmdvis"], errors="coerce").to_numpy(float)
        ok = np.isfinite(y) & (y >= 0) & (y == np.floor(y)) & df["zper"].notna().to_numpy()
        df, y = df.loc[ok], y[ok]
        row_ids = df["_source_row"].to_numpy(int)
        groups = df["zper"].astype(str).to_numpy(dtype=str)
        X = df.drop(columns=[*RAND_OUTCOMES, "zper", "_source_row"], errors="ignore")
        cats, split_groups, response = ("plan", "site", "year"), None, "notmdvis"
    else:
        raise ValueError("Unknown empirical dataset")
    if len(y) < 2:
        raise ValueError("Not enough eligible empirical observations")
    if spec["experiment"] == "fullfit":
        train = test = np.arange(len(y))
        role = "resubstitution_not_heldout"
    else:
        train, test = split_train_test_indices(len(y), test_size=max(1, round(.2 * len(y))),
                                              seed=spec["data_seed"], groups=split_groups)
        role = "participant_grouped_test" if split_groups is not None else "baseline_row_test"
    X_train, X_test, names, recipe = train_encode(X, train, test, cats)
    arrays = {"X_train": X_train, "X_test": X_test, "y_train": y[train], "y_test": y[test],
              "feature_names": names, "row_indices_train": row_ids[train], "row_indices_test": row_ids[test],
              "groups_train": groups[train], "groups_test": groups[test]}
    return arrays, {"evaluation_role": role, "raw_sha256": sha256(raw), "response": response,
                    "preprocessing": recipe, "screening": "none; no saved full-data screened design",
                    "split_seed": spec["data_seed"], "raw_rows_retained": len(y),
                    "split_fraction_target": .2, "truth": None}


def calibrated(spec):
    from experiments.revision import prepare_canonical_rand as canonical

    original = canonical.legacy.load_calibration(Path(spec["calibration_source"]))
    calibration, manifest = canonical.build_manifest(original, n_train=spec["n_train"],
        n_test=spec["n_test"], replications=1, seed=spec["data_seed"])
    entry = next(e for e in manifest["simulation_plan"] if e["dgm"] == spec["dgm"])
    arrays, diagnostics = canonical.legacy.generate_replication(calibration, manifest, entry)
    return arrays, {"calibration_manifest": manifest, "diagnostics": diagnostics,
                    "truth": manifest["dgms"][spec["dgm"]],
                    "evaluation_role": "calibrated_simulation_not_empirical_validation",
                    "original_truth_mapping": manifest["calibration"]["original_truth_mapping"]}


def prepare(spec, output):
    output = Path(output)
    sidecar = output.with_suffix(".json")
    if output.exists() and sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        if metadata["spec"] != spec or metadata["npz_sha256"] != sha256(output.read_bytes()):
            raise ValueError("Prepared input fingerprint mismatch")
        return output
    if spec["experiment"] == "inspired":
        # Parent-owned adapter: raw empirical X, prespecified moderate truth.
        # The generator must return (numeric_arrays, JSON_metadata), including
        # metadata truth and evaluation_role. Never fall back to old calibration.
        from experiments.revision.application_inspired_design import generate_inputs
        arrays, metadata = generate_inputs(spec)
    elif spec["experiment"] == "calibrated":
        arrays, metadata = calibrated(spec)
    elif spec["experiment"] in ("application", "fullfit"):
        arrays, metadata = empirical(spec)
    else:
        arrays, metadata = synthetic(spec)
    buffer = io.BytesIO()
    if any(np.asarray(v).dtype.hasobject for v in arrays.values()):
        raise ValueError("Prepared inputs may not require pickle")
    np.savez_compressed(buffer, **arrays)
    raw = buffer.getvalue()
    write_once(output, raw)
    write_once(sidecar, encoded(dict(metadata, version=VERSION, spec=spec, npz_sha256=sha256(raw))))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Frozen input specification JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(prepare(json.loads(args.spec.read_text()), args.output))


if __name__ == "__main__":
    main()
