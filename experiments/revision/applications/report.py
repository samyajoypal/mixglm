"""Verify application records and independently check the RAND predictions."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import poisson

from experiments.revision.prepare_revision_inputs import sha256


def records(folder):
    raw = (folder/"manifest.json").read_bytes()
    cfg = json.loads(raw)
    for name, digest in cfg["sources"].items():
        if sha256(Path(name).read_bytes()) != digest:
            raise ValueError(f"Changed application source: {name}")
    if len(list(folder.glob("*.json"))) != len(cfg["tasks"])+1:
        raise ValueError(f"Unexpected checkpoint count for {folder}")
    manifest = sha256(raw)
    for task in cfg["tasks"]:
        r = json.loads((folder/(task["id"]+".json")).read_bytes())
        if r["task"] != task or r["manifest"] != manifest:
            raise ValueError(task["id"])
        yield task, r["result"]


def check_scores(fit, held, scaler, columns):
    if held is None:
        if fit["scores"] is not None:
            raise ValueError("Resubstitution reported as test")
        return []
    x, y, ids = held
    original = x*scaler.scale_+scaler.mean_
    pred, log_terms = np.zeros(len(x)), []
    for c in fit["components"]:
        loc = original @ [c["coefficients"][name] for name in columns]
        ex, family = c["extras"], c["family"]
        if family == "poisson":
            loc = np.exp(loc)
            ll = poisson.logpmf(y, loc)
        elif family == "nb2":
            # Use the probability recurrence for nearly Poisson fits.
            alpha = np.exp(ex["log_alpha"])
            z = np.log1p(alpha*np.exp(loc))
            steps = np.arange(1, int(y.max())+1)
            increments = np.log((1+alpha*(steps-1))/steps)
            ll = -z/alpha + y*(loc-z) + np.r_[0., increments.cumsum()][y.astype(int)]
            loc = np.exp(loc)
        else:
            raise ValueError(family)
        pred += c["weight"]*loc
        log_terms.append(ll+np.log(c["weight"]))
    logscore = logsumexp(log_terms, axis=0)
    mse = (y-pred)**2
    if len(np.unique(ids)) == len(y):
        grouped = [logscore.mean(), mse.mean()]
    else:
        grouped = np.mean([[logscore[ids == k].mean(), mse[ids == k].mean()] for k in np.unique(ids)], axis=0)
    values = dict(log_score=logscore.mean(), rmse=np.sqrt(mse.mean()),
                  participant_log_score=grouped[0], participant_rmse=np.sqrt(grouped[1]))
    errors = [abs(float(v)-fit["scores"][k]) for k, v in values.items()]
    if not np.isfinite(errors).all() or max(errors) > 1e-6:
        raise ValueError(f"Held-out prediction discrepancy: {errors}")
    return errors
