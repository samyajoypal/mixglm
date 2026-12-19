"""Prepare only the two study datasets; fitting requires an explicit action."""
import argparse
from pathlib import Path

from experiments.revision.local_pilots import frozen_applications as f


ROOT = Path("scratch/revision_local_20261219")
RAND = "d493c2dec910f99ba632b359cfd4a1a1d578d3a1014befa8f4ef5c9b51dcd7fc"


def prepare_rand():
    # The original task reader gets the seed and input checksum from this file.
    # Reconstruct just the one required task, never replace an existing manifest.
    path = f.c.app.MANIFEST
    task = dict(dgm="rand", id="fullfit-rand-nall-r0000",
                data_seed=6953178354715856675, experiment="fullfit")
    source = dict(path="inputs/randhealth.csv", sha256=RAND)
    if not path.exists():
        f.write_once(path, f.encoded(dict(sources=dict(rand=source),
                                        tasks=dict(production=[task]))))
    spec = f.rand_task(ROOT)["spec"]
    if (spec["data_seed"] != task["data_seed"] or spec["raw_sha256"] != RAND
            or f.sha256(Path(spec["raw_path"]).read_bytes()) != RAND):
        raise ValueError("Unexpected RAND release or task")


def survey_tasks():
    c = f.c
    for starts in (8, 32):
        for expanded in (False, True):
            folder = c.SCREEN + ("_expanded" if expanded else "") + ("_starts" if starts == 32 else "")
            jobs = [t for t in c.jobs(ROOT, starts, expanded)
                    if t["name"] == "nhanes" and (starts == 8 or len(t["families"]) == 2)]
            yield ROOT / folder, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rand-input", "check", "survey"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    prepare_rand()
    if args.action == "rand-input":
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
