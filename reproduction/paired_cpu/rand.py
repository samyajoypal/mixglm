"""Time the five matched RAND training folds in a fresh private directory."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from reproduction.paired_cpu.run import pin, confirm
from reproduction.rand import matched_cv as cv
from reproduction.software.report import read


def main():
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    os.environ.update(WITH_FLEX="1", WITH_FCR="1")
    meta = pin()
    cv.write_once(root/"python.json",cv.encoded(meta))
    cv.BASE = root/"matched_cv"
    rows = []
    for i in range(5):
        confirm(meta["cpu"])
        row = cv.run(i)
        confirm(meta["cpu"])
        subprocess.run(["Rscript","--vanilla","reproduction/paired_cpu/rand.R",
                        str(root),str(i)],check=True)
        confirm(meta["cpu"])
        train,test,split = cv.data(i)
        assert split==row["split"]
        row["cpu_id"] = meta["cpu"]
        for key,file in [("gamlss2","rs"),("count","count"),("flex","flex")]:
            v = read(cv.BASE/str(i)/(file+".json"))
            if v.get("error"):
                row[key] = v
                continue
            assert v["initial_error"]<1e-8
            theta = np.array(v["theta"])
            rec = cv.assess(train,theta,v["ll"])
            row[key] = dict(cpu_seconds=v["cpu"],converged=v["converged"],
                            common_loglik=rec["common_loglik"],residual=rec["residual"],
                            stationary=rec["stationary"],initial_error=v["initial_error"])
            if v["converged"] and rec["stationary"]:
                row[key].update(cv.score(test,theta))
        cv.write_once(cv.BASE/str(i)/"results.json",cv.encoded(row))
        rows.append(row)
    assert sum(r["n"] for r in rows)==5912
    cv.write_once(root/"summary.json",cv.encoded(dict(folds=rows)))


if __name__=="__main__":
    os.umask(0o077)
    with threadpool_limits(1):
        main()
