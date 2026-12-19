"""Post hoc stationarity sensitivity. No new starts and no replacement of native fits."""
import json

import numpy as np

from benchmark import fast_score, score_hessian
from fit import assess, summarise
from inputs import HERE, inputs
from model import RandModel

X, y, meta = inputs()
m = RandModel(X, y, meta["scale_ddof0"][0])
fits = json.loads((HERE/"fits.json").read_text())
rows = []
for index, pair in enumerate(fits["paired_starts"]):
    row = {}
    for package in ("mixglm","gamlss"):
        start = pair[package]
        t = np.array(start["theta"])
        start_D = m.age@t
        history = []
        for i in range(3):
            I = score_hessian(m,t)
            np.linalg.cholesky(I)
            t += np.linalg.solve(I,fast_score(m,t))
            history.append(m.loglik(t))
        after = assess(m,t,m.loglik(t))
        row[package] = dict(after, seed=start["seed"], native_converged=start["native_converged"],
                            initial_D=start_D, change_in_D=m.age@t-start_D,
                            change_in_loglik=m.loglik(t)-start["common_loglik"], trajectory=history)
    rows.append(row)
selected = {key:summarise(m, rows, key, fits["separation"], external=True) for key in ("mixglm","gamlss")}
out = dict(method="External: three common Newton updates using the central-difference score Jacobian",
           updates=rows, selected=selected)
print(selected)
(HERE/"sensitivity.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
