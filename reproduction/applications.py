"""Prepare only the two study datasets; fitting requires an explicit action."""
import argparse
from pathlib import Path

from experiments.revision.applications import frozen_applications as f


ROOT = Path("scratch/revision_local_20261219")
RAND = f.baseline.DIGEST


def survey_tasks():
    c = f.c
    for starts in (8, 32):
        for expanded in (False, True):
            folder = c.SCREEN + ("_expanded" if expanded else "") + ("_starts" if starts == 32 else "")
            jobs = [t for t in c.jobs(ROOT, starts, expanded)
                    if len(t["families"]) == (1 if starts == 8 else 2)]
            yield ROOT / folder, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rand-input", "check", "survey"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "rand-input":
        f.baseline.population(f.baseline.SOURCE, RAND)
        return
    x, y, *_ = f.rand_data(ROOT, 5)
    xr, yr, *_ = f.survey(ROOT)
    print(f"RAND: {len(y)} records, {x.shape[1]} columns including intercept")
    print(f"NHANES: {len(yr)} reserved records, {xr.shape[1]} columns including intercept")
    if args.action == "check":
        return
    inputs = [ROOT / file for file in f.c.data.FILES["nhanes"]]
    sources = [Path(__file__), *sorted(Path("src/mixglm").rglob("*.py")),
               *sorted(Path("experiments/revision").rglob("*.py"))]
    for folder, jobs in survey_tasks():
        f.c.run(folder, jobs, f.c.experiment, args.workers, inputs + sources)
    f.freeze(ROOT)


if __name__ == "__main__":
    main()
