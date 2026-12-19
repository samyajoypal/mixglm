from pathlib import Path
import json

import numpy as np

from experiments.revision.application_inspired_design import population


WORK = Path("scratch/rand_matched_20261218")
HERE = WORK


def inputs():
    manifest = json.loads(Path("reproducibility/20261117/records/production/manifest.json").read_text())
    X, y, _, meta = population("scratch/revision_raw_20261026/randhealth.csv",
                               manifest["sources"]["rand"]["sha256"])
    assert len(y) == 5912 and meta["missing_counts"] == [0, 0, 0, 4]
    return X, y, meta


if __name__ == "__main__":
    X, y, meta = inputs()
    WORK.mkdir(exist_ok=True, mode=0o700)
    np.savetxt(WORK / "design.csv", np.column_stack((y, X[:, 1:])), delimiter=",",
               header="y,age,female,coins,education", comments="", fmt="%.17g")
    print(meta)
