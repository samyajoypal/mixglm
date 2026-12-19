"""Inputs to the continuous application screen. No modelling of the lockbox."""
from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.revision.local_pilots.common import seed_for
from mixglm.utils.standardize import Standardizer


FILES = dict(college=["College.csv"], nhefs=["nhefs.csv"], support=["support2.zip"],
             nhanes=[s+".xpt" for s in ("DEMO", "GHB", "BMX", "BPX", "BIOPRO", "CBC")],
             loans=["loans_full_schema.csv"])
POSITIVE = ("gamma", "lognormal")
REAL = ("gaussian", "student_t")
PAIRS = dict(college=POSITIVE, nhefs=REAL, support=POSITIVE, nhanes=POSITIVE, loans=REAL)
OUTCOMES = dict(college="Instructional spending per student ($1000)",
                nhefs="Weight change (kg) from baseline to 1982",
                support="Total hospital charges ($1000)", nhanes="Glycohaemoglobin (%)",
                loans="Natural log of annual income ($1000), individual issued loans")


def source(root, name):
    paths = [root/f for f in FILES[name]]
    if name == "nhanes":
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
    else:
        d = pd.read_csv(paths[0])
        if name == "college":
            d = d.set_index("rownames", verify_integrity=True)
            d["Private"] = d.Private.map({"Yes": 1, "No": 0})
            d.loc[d["Grad.Rate"] > 100, "Grad.Rate"] = np.nan
            cols = ("Private Apps Accept Enroll Top10perc Top25perc F.Undergrad P.Undergrad "
                    "Outstate Room.Board Books Personal PhD Terminal S.F.Ratio perc.alumni Grad.Rate")
            logs = "Apps Accept Enroll F.Undergrad P.Undergrad"
            y = d.Expend/1000
        elif name == "nhefs":
            d = d.set_index("seqn", verify_integrity=True).dropna(subset=["wt82_71"]).copy()
            # Baseline only: neither blood pressure variable was measured at baseline.
            d.loc[d.alcoholfreq == 5, "alcoholfreq"] = np.nan
            cols = ("age sex ht wt71 school income smokeintensity smokeyrs exercise active "
                    "alcoholfreq cholesterol asthma bronch chroniccough nerves")
            logs = ""
            y = d.wt82_71
        elif name == "support":
            d = d.dropna(subset=["charges"]).copy()
            d["sex"] = d.sex.map({"female": 1, "male": 0})
            # Cross-sectional study-day associations, not admission forecasts.
            cols = ("age sex dzclass num.co scoma hday diabetes dementia meanbp wblc hrt resp "
                    "temp pafi alb bili crea sod ph")
            logs = "hday wblc bili crea"
            y = d.charges/1000
        elif name == "loans":
            d = d.loc[(d.application_type == "individual") & (d.annual_income > 0)].copy()
            # Exclude income ratios, verification, loan terms, grades and repayments.
            cols = ("emp_length homeownership delinq_2y earliest_credit_line inquiries_last_12m "
                    "total_credit_lines open_credit_lines total_credit_limit total_credit_utilized "
                    "num_historical_failed_to_pay total_collection_amount_ever current_installment_accounts "
                    "accounts_opened_24m num_active_debit_accounts total_debit_limit num_total_cc_accounts "
                    "num_cc_carrying_balance num_mort_accounts account_never_delinq_percent public_record_bankrupt")
            logs = "total_credit_limit total_credit_utilized total_collection_amount_ever total_debit_limit"
            y = np.log(d.annual_income/1000)
        else:
            raise ValueError(name)
        group = pd.Series(np.arange(len(d)), index=d.index)
    x = d[cols.split()].copy()
    for c in logs.split():
        x[c] = np.log1p(x[c])
    if len(x.columns) < 15 or group.isna().any() or not np.isfinite(y).all():
        raise ValueError(name)
    if PAIRS[name] == POSITIVE and min(y) <= 0:
        raise ValueError(name)
    rng = np.random.default_rng(seed_for("continuous-screen-v1", name))
    units = rng.permutation(group.unique())
    if name == "loans":
        locked = (d.issue_month == "Mar-2018").to_numpy()
        units = units[~np.isin(units, group[locked])]
    else:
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
    for col in ("dzclass", "homeownership"):
        if col in a:
            levels = sorted(a[col].unique())
            if not b[col].isin(levels).all():
                raise ValueError("Unseen level")
            for z in (a, b):
                values = z.pop(col)
                for level in levels[1:]:
                    z[col+"="+level] = (values == level).astype(float)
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
    data = dict(response=OUTCOMES[name], predictors=len(frame.columns),
                columns=["Intercept", *a.columns], locked=int((idx < 0).sum()),
                train_rows=len(a), valid_rows=len(b), train_units=len(np.unique(groups[train])),
                valid_units=len(np.unique(groups[valid])), condition=np.linalg.cond(x),
                missing={k: int(v) for k, v in a.isna().sum().items() if v})
    return x, y[train], held, scaler, data
