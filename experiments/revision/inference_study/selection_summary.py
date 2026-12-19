"""Verify paired records and summarise timings without refitting any models."""
from collections import Counter

import numpy as np

from experiments.revision.inference_study import profile_report
from experiments.revision.inference_study.fixed import PRIMARY
from experiments.revision.inference_study.paired_selection import merged, rank
from experiments.revision.inference_study.report import comparison, rate
from experiments.revision.inference_study.selection import FRACTIONS


def valid_time(value):
    return set(value) == {"wall", "cpu"} and all(np.isfinite(t) and t > 0 for t in value.values())


def check(result, task, design):
    arms = result["arms"]
    b, p = arms["baseline"], arms["profile"]
    trial = result["trial"]
    for arm in (b, p):
        if not valid_time(arm["time"]) or ("issue" not in arm and not arm["decisions"]):
            raise ValueError("Invalid arm outcome")
        if "full" in arm:
            values = arm["starts"]["full"]
            if len(values) != PRIMARY or max(v for v in values if v is not None) != arm["full_ll"]:
                raise ValueError("Incorrect full fit")
            if not valid_time(arm["full_time"]):
                raise ValueError("Invalid full fit timing")
    if "full" in p and "full" in b and abs(p["full_ll"]-b["full_ll"]) > 1e-6:
        raise ValueError("Inconsistent initial likelihoods between arms")
    if p["decisions"] != trial.get("decisions", {}):
        raise ValueError("Profile decisions differ")
    if "initial_ll" in trial:
        full = "1"*38
        if abs(trial["initial_ll"][full]-p["full_ll"]) > 1e-6:
            raise ValueError("Different initial profile likelihood")
        for field in ("initial_ll", "exchanged_ll", "ll"):
            if not np.isfinite(list(trial[field].values())).all():
                raise ValueError("Non-finite profile fit")
    expected = dict(p["decisions"])
    if "pool_time" in b:
        if not valid_time(b["pool_time"]) or any(
                not b["full_time"][k] <= b["pool_time"][k] <= b["time"][k] for k in ("wall", "cpu")):
            raise ValueError("Invalid nested timing")
        masks = {"1"*38, "0"*38}
        for label in ("ordinary", "scaled"):
            rows = b["paths"][label]
            if tuple(v["fraction"] for v in rows) != FRACTIONS or not all(any(v["success"]) for v in rows):
                raise ValueError("Missing path fit")
            masks.update(r["mask"] for r in rows)
        if masks != set(b["pool"]) or not all(np.isfinite(ll) and
                ll >= b["refits"][m]["feasible"]-1e-6 for m, ll in b["pool"].items()):
            raise ValueError("Invalid pooled likelihood")
        expected.update(rank(b["pool"], task["n"], "pool"))
        if "augmentation" in b:
            previous = merged(b["pool"], b["augmentation"]["refits"])
            expected.update(rank(previous, task["n"], "previous"))
            if "ll" in trial:
                union = merged(previous, trial["ll"])
                if result["combined_ll"] != union:
                    raise ValueError("Incorrect candidate union")
                expected.update(rank(union, task["n"], "union"))
    if expected != result["decisions"] or b["decisions"] != {
            k: v for k, v in expected.items() if k.startswith(("pool_", "previous_"))}:
        raise ValueError("Inconsistent decisions")
    return profile_report.verify(result, task, design)


def distribution(values):
    if not values:
        return dict(n=0)
    q = np.quantile(values, [.25, .5, .75, .95])
    return dict(**comparison(values), q25=float(q[0]), median=float(q[1]),
                q75=float(q[2]), q95=float(q[3]))


def timing(rows, reference, clock, first=None):
    field = "pool_time" if reference == "pool" else "time"
    pairs = []
    for row in rows:
        result = row["result"]
        if first and row["task"]["order"][0] != first:
            continue
        if not {reference+"_bic", "profile_bic"} <= result["decisions"].keys():
            continue
        a = result["arms"]
        pairs.append((a["baseline"][field][clock], a["profile"]["time"][clock]))
    if not pairs:
        return dict(n=0)
    left, right = zip(*pairs)
    ratios = [a/b for a, b in pairs]
    logratio = comparison(np.log(ratios))
    return dict(n=len(pairs), reference=distribution(left), profile=distribution(right),
                difference=distribution([a-b for a, b in pairs]),
                speedup=distribution(ratios), log_ratio=logratio,
                geometric_speedup=float(np.exp(logratio["mean"])))


def cell(rows, scores):
    results = [r["result"] for r in rows]
    out = profile_report.summarise(results, scores)
    out.pop("elapsed")
    out.pop("issues")
    out["arms"] = {}
    for name in ("baseline", "profile"):
        arms = [r["arms"][name] for r in results]
        out["arms"][name] = dict(
            failures=Counter(a["issue"] for a in arms if "issue" in a),
            full_boundary=sum(a.get("boundary", False) for a in arms),
            full_start_failures=sum(v is None for a in arms for v in a["starts"].get("full", [])),
            all_wall=distribution([a["time"]["wall"] for a in arms]),
            all_cpu=distribution([a["time"]["cpu"] for a in arms]))
    baseline = [r["arms"]["baseline"] for r in results]
    out["arms"]["baseline"].update(
        path_attempt_failures=sum(not ok for a in baseline for path in a.get("paths", {}).values()
                                  for v in path for ok in v["success"]),
        other_start_failures=sum(v is None for a in baseline for label, ll in a["starts"].items()
                                 if label != "full" for v in ll),
        warm_refit_failures=sum(not d["warm"] for a in baseline for d in a.get("refits", {}).values()),
        augmentation_failures=sum(len(a.get("augmentation", {}).get("failed", [])) for a in baseline))
    for key in ("pool_bic", "previous_bic", "profile_bic", "pool_ebic", "previous_ebic", "profile_ebic"):
        subset = [s[key] for s in scores if key in s]
        method = out["methods"].setdefault(key, dict(available=0, exact=0, per_planned=0.))
        method["exact_rate"] = rate([v["exact"] for v in subset], len(rows))
        method["first_sensitivity"] = comparison([v["first_tp"]/4 for v in subset])
        if rows[0]["task"]["scenario"] != "null_second":
            method["second_sensitivity"] = comparison([v["second_tp"]/4 for v in subset])
        else:
            method["spurious_second"] = rate([v["second_active"] for v in subset], len(rows))
    for a, b in [("pool_bic", "profile_bic"), ("pool_ebic", "profile_ebic"),
                 ("previous_ebic", "profile_ebic"), ("previous_bic", "profile_bic"),
                 ("previous_bic", "profile_ebic"), ("profile_bic", "profile_ebic")]:
        pair = out["paired"].setdefault(b+"_minus_"+a, {})
        pair["planned_exact_change"] = comparison([
            int(r.get(b, {}).get("exact", False))-int(r.get(a, {}).get("exact", False)) for r in scores])
        both = [r for r in scores if a in r and b in r]
        pair["exact"] = comparison([int(r[b]["exact"])-int(r[a]["exact"]) for r in both])
        pair["corrected"] = sum(r[b]["exact"] and not r[a]["exact"] for r in both)
        pair["lost"] = sum(r[a]["exact"] and not r[b]["exact"] for r in both)
    out["timings"] = {
        ref: {c: {order or "both": timing(rows, ref, c, order) for order in (None, "baseline", "profile")}
              for c in ("wall", "cpu")} for ref in ("pool", "previous")}
    return out
