from pathlib import Path

import numpy as np

from experiments.revision.applications.rand_data import SOURCE, DIGEST, population


WORK = Path("scratch/rand_matched_20261218")
HERE = WORK


def inputs():
    X, y, _, meta = population(SOURCE, DIGEST)
    assert len(y) == 5912 and meta["missing_counts"] == [0, 0, 0, 4]
    return X, y, meta


if __name__ == "__main__":
    X, y, meta = inputs()
    WORK.mkdir(exist_ok=True, mode=0o700)
    np.savetxt(WORK / "design.csv", np.column_stack((y, X[:, 1:])), delimiter=",",
               header="y,age,female,coins,education", comments="", fmt="%.17g")
    print(meta)
