"""Paired bootstrap decisions and failure denominators for the joint tests."""
from collections import Counter

from experiments.revision.inference_study.joint_profile import CRITICAL
from experiments.revision.inference_study.report import comparison, rate


def endpoint(fit):
    return "restricted_df" in fit or "unrestricted_df" in fit


def decision(row):
    low, high = row["p_bounds"]
    if high <= .05:
        return True
    if low > .05:
        return False
    return None


def paired(fits):
    common = [r for r in fits if decision(r) is not None]
    lr = [r["lr"] > CRITICAL for r in common]
    boot = [decision(r) for r in common]
    differences = [int(a)-int(b) for a, b in zip(lr, boot)]
    return dict(available=len(fits), unresolved=len(fits)-len(common),
                lr=rate(lr, len(fits)) if fits else None,
                bootstrap=rate(boot, len(fits)) if fits else None,
                wald=rate([r["wald"] > CRITICAL for r in common if "wald" in r], len(fits))
                if fits else None,
                lr_only=differences.count(1), bootstrap_only=differences.count(-1),
                lr_minus_bootstrap=comparison(differences))


def counts(fits):
    return dict(total=len(fits), failed=sum("error" in r for r in fits),
                reasons=dict(Counter(r["error"] for r in fits if "error" in r)),
                endpoint_pairs=sum(endpoint(r) for r in fits if "lr" in r),
                endpoints={k: dict(Counter(r[k] for r in fits if k in r and "lr" in r))
                           for k in ("restricted_df", "unrestricted_df")})


def summarise(rows):
    valid = [r for r in rows if "lr" in r]
    draws = [d for r in valid for d in r["draws"]]
    boot = [decision(r) for r in valid if decision(r) is not None]
    bad = [sum("error" in d for d in r["draws"]) for r in valid]
    return dict(outer=counts(rows), inner=counts(draws),
                bootstrap=rate(boot, len(rows)), lr=rate([r["lr"] > CRITICAL for r in valid], len(rows)),
                wald=rate([r["wald"] > CRITICAL for r in valid if "wald" in r], len(rows)),
                paired=paired(valid), interior=paired([r for r in valid if not endpoint(r)]),
                boundary=paired([r for r in valid if endpoint(r)]),
                reversed=paired([r for r in valid if r["reversed"]]),
                draws_failed_per_parent=dict(Counter(bad)))
