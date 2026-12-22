"""RAND baseline observations and checks for the Poisson regression."""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog


SOURCE = Path("scratch/revision_raw_20261026/randhealth.csv")
DIGEST = "d493c2dec910f99ba632b359cfd4a1a1d578d3a1014befa8f4ef5c9b51dcd7fc"
FEATURES = ("xage", "female", "coins", "educdec")
COLUMNS = (*FEATURES, "black", "income", "child", "lfam", "mhi", "disea", "physlm", "ghindx",
           "tookphys", "lpi", "mdeoff", "idp", "hlthg", "hlthf", "hlthp",
           "site=2", "site=3", "site=4", "site=5", "site=6")


def population(path, expected_sha256):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("RAND source differs from its frozen fingerprint")
    frame = pd.read_csv(io.BytesIO(content))
    required = {"zper", "year", "notmdvis", *FEATURES}
    if not required <= set(frame):
        raise ValueError("Original RAND table is missing required variables")
    frame = frame.assign(_source_row=np.arange(len(frame)))
    frame = frame.sort_values(["zper", "year", "_source_row"]).drop_duplicates("zper", keep="first")
    y = pd.to_numeric(frame.notmdvis, errors="coerce").to_numpy(float)
    keep = frame.zper.notna().to_numpy() & np.isfinite(y) & (y >= 0) & (y == np.floor(y))
    frame, y = frame.loc[keep], y[keep]
    raw = frame[list(FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raw[~np.isfinite(raw)] = np.nan
    missing = np.sum(np.isnan(raw), axis=0)
    medians = np.nanmedian(raw, axis=0)
    raw = np.where(np.isnan(raw), medians[None, :], raw)
    center, scale = np.mean(raw, axis=0), np.std(raw, axis=0)
    if np.any(~np.isfinite(raw)) or np.any(scale <= 0):
        raise ValueError("Prespecified covariates are not usable in this population")
    X = np.column_stack([np.ones(len(raw)), (raw - center) / scale])
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Prespecified population design is rank deficient")
    return X, y, frame._source_row.to_numpy(int), {
        "features": list(FEATURES), "median": medians.tolist(), "center": center.tolist(),
        "scale_ddof0": scale.tolist(), "missing_counts": missing.tolist(),
        "population_size": len(y), "source_sha256": expected_sha256,
        "imputation_scope": "full baseline data for the four-predictor regression",
    }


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
