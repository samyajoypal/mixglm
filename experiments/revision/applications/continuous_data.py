"""NHANES 2017-2018: grouped partitions and fold-specific preprocessing."""
from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.revision.applications.common import seed_for
from mixglm.utils.standardize import Standardizer


FILES = {"nhanes": [s+".xpt" for s in ("DEMO", "GHB", "BMX", "BPX", "BIOPRO", "CBC")]}
POSITIVE = ("gamma", "lognormal")


def source(root, name):
    paths = [root/f for f in FILES[name]]
    frames = []
    for f, n in zip(paths, [9254, 6401, 8704, 8704, 6401, 8366]):
        a = pd.read_sas(f, format="xport").set_index("SEQN", verify_integrity=True)
        if len(a) != n or not a.index.isin(range(93703, 102957)).all():
            raise ValueError(f"Unexpected CDC file: {f}")
        frames.append(a.mask(a.abs() < 1e-25, 0.))  # SAS transport zeroes
    d = pd.concat(frames, axis=1)
    d = d.loc[(d.RIDAGEYR >= 20) & d.LBXGH.notna()].copy()
    # No glucose, diabetes status, derived risk score or treatment fields.
    cols = ("RIDAGEYR RIAGENDR INDFMPIR BMXBMI BMXWAIST BMXHT BPXSY1 BPXDI1 BPXPLS "
            "LBXSAL LBXSATSI LBXSGTSI LBXSCR LBXSCH LBXSTR LBXSUA LBXHGB LBXRDW "
            "LBXWBCSI LBXPLTSI")
    logs = "LBXSATSI LBXSGTSI LBXSCR LBXSTR"
    y = d.LBXGH
    group = d.SDMVSTRA*100+d.SDMVPSU
    x = d[cols.split()].copy()
    for c in logs.split():
        x[c] = np.log1p(x[c])
    if len(x.columns) < 15 or group.isna().any() or not np.isfinite(y).all():
        raise ValueError(name)
    if min(y) <= 0:
        raise ValueError(name)
    rng = np.random.default_rng(seed_for("continuous-screen-v1", name))
    units = rng.permutation(group.unique())
    m = int(np.ceil(len(units)/5))
    locked = group.isin(units[:m]).to_numpy()
    units = units[m:]
    index = np.full(len(x), -1)
    for i, block in enumerate(np.array_split(units, 3)):
        index[group.isin(block)] = i
    if not np.array_equal(index < 0, locked) or not locked.any():
        raise ValueError("Invalid partition")
    return x, y.to_numpy(float), group.to_numpy(), index


@lru_cache(maxsize=24)
def prepare(root, name, fold):
    if fold not in (0, 1, 2, 3):
        raise ValueError("Only development folds 0-2 and development fit 3 are available")
    frame, y, groups, idx = source(root, name)
    train = (idx >= 0) & (idx != fold)
    valid = idx == fold
    if np.intersect1d(groups[train], groups[valid]).size:
        raise ValueError("Group leakage")
    a, b = frame.loc[train].copy(), frame.loc[valid].copy()
    median = a.median()
    raw, test = [np.column_stack([np.ones(len(z)), z.fillna(median).to_numpy(float)])
                 for z in (a, b)]
    if not (np.isfinite(raw).all() and np.isfinite(test).all()):
        raise ValueError("Missing or infinite design")
    scaler = Standardizer().fit(raw)
    x = scaler.transform(raw)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Rank-deficient training design")
    held = (scaler.transform(test), y[valid], groups[valid]) if valid.any() else None
    data = dict(response="Glycohaemoglobin (%)", predictors=len(frame.columns),
                columns=["Intercept", *a.columns], locked=int((idx < 0).sum()),
                train_rows=len(a), valid_rows=len(b), train_units=len(np.unique(groups[train])),
                valid_units=len(np.unique(groups[valid])), condition=np.linalg.cond(x),
                missing={k: int(v) for k, v in a.isna().sum().items() if v})
    return x, y[train], held, scaler, data
