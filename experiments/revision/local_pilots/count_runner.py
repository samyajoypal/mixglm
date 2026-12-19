"""Run or resume frozen RAND tasks using the count-specific exchange.

The initial driver dispatched the mixed pair to a continuous-only scale
conversion. Its 24 other tasks need no change. Record the correction in
the six affected results and a separate immutable provenance file.
"""
import argparse
from pathlib import Path

from experiments.revision.local_pilots import frozen_applications as f


def count_exchange(comps, state, mask):
    if tuple(c.family.name for c in comps) != f.PAIRS["rand"]:
        raise ValueError("Expected the frozen count pair")
    yield from f.c.profile.exchanges(comps, state, mask)


def experiment(job):
    if tuple(job["families"]) != f.PAIRS["rand"]:
        return f.fit_rand(job)
    # This worker handles only one task at a time. Preserve the frozen search
    # and replace only the family exchange dispatch for this invocation.
    original = f.c.exchanges
    try:
        f.c.exchanges = count_exchange
        result = f.fit_rand(job)
    finally:
        f.c.exchanges = original
    return dict(result, count_exchange_source=f.sha256(Path(__file__).read_bytes()))


def main(root, workers):
    cfg = f.check(root)
    base = root/f.VERSION
    digest = f.sha256(Path(__file__).read_bytes())
    extension = dict(freeze=f.sha256((base/"freeze.json").read_bytes()),
                     source=digest, exchange="profile.exchanges -> profile_search.exchange",
                     tasks=[j["id"] for j in cfg["rand_jobs"] if tuple(j["families"]) == f.PAIRS["rand"]])
    f.write_once(base/"count_exchange.json", f.encoded(extension))
    f.c.run(base/"rand", cfg["rand_jobs"], experiment, workers, [base/"freeze.json", f.__file__])
    for task, result in f.report.records(base/"rand"):
        if task["id"] in extension["tasks"] and result["count_exchange_source"] != digest:
            raise ValueError("Wrong count routing")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    main(args.folder, args.workers)
