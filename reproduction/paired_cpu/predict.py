"""Recreate independent training/test inputs for prediction-only comparisons."""
from pathlib import Path
import sys
import numpy as np
from reproduction.software import grid as g, report


def main():
    g.ROOT = Path(sys.argv[1])
    for cell in (7,27,47):
        for j in range(10):
            folder = g.prepare(cell,j,False)
            cfg = report.read(folder/"task.json")
            _,_,_,sc = g.dataset(cfg)
            xt,yt,_,st = g.dataset(cfg,True)
            xt = sc.transform(xt * st.scale_ + st.mean_)
            np.savetxt(folder/"test.csv",np.column_stack([yt,xt[:,1:]]),delimiter=",",
                       header="y,x1,x2,x3,x4",comments="",fmt="%.17g")


if __name__=="__main__":
    main()
