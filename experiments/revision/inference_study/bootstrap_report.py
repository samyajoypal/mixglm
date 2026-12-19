"""Verify the frozen bootstrap pilot and compare decisions on common samples."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.revision.inference_study.bootstrap_pilot import check_record, verify
from experiments.revision.inference_study.joint_profile import C, CRITICAL, NULL
from experiments.revision.inference_study.report import comparison, rate
from experiments.revision.prepare_revision_inputs import encoded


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


def report(root):
    frozen, digest = verify(root, local=True)
    groups = defaultdict(list)
    times = []
    checksum = hashlib.sha256()
    if len(list(root.glob("part-*/*.json"))) != len(frozen["tasks"]):
        raise ValueError("Unexpected checkpoint count")
    for i, task in enumerate(frozen["tasks"]):
        path = root/f"part-{i%frozen['shards']:03d}"/(task["id"]+".json")
        raw = path.read_bytes()
        checksum.update(raw)
        row = json.loads(raw)
        check_record(row, task, digest)
        r = row["result"]
        if "lr" in r:
            gap = r["unrestricted"]["ll"] - r["restricted"]["ll"]
            if gap < -1e-6 or abs(r["lr"]-2*max(0., gap)) > 1e-9:
                raise ValueError("Nesting error")
            if max(abs(C @ r["restricted"]["theta"]-NULL)) > 1e-9:
                raise ValueError("Incorrect joint null")
        groups[task["n"], task["h"]].append(r)
        times.append(row["seconds"])
    cells = [dict(n=n, h=h, **summarise(rows)) for (n, h), rows in sorted(groups.items())]
    return dict(manifest=digest, records_sha256=checksum.hexdigest(), runtime=frozen["runtime"],
                records=len(times), total_seconds=sum(times), median_seconds=float(np.median(times)),
                draws=frozen["draws"], cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = report(args.root)
    args.output.write_bytes(encoded(summary))
    for cell in summary["cells"]:
        print(cell["n"], cell["h"], cell["bootstrap"]["count"], cell["bootstrap"]["n"],
              cell["paired"]["lr"]["count"], cell["inner"]["failed"])
