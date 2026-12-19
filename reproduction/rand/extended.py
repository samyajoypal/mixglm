"""Additional native R iteration allowance; do not overwrite primary fits."""
from fit import RandModel, HERE, WORK, assess, inputs, json, np, summarise

X, y, meta = inputs()
m = RandModel(X, y, meta["scale_ddof0"][0])
fits = json.loads((HERE/"fits.json").read_text())
rows = []
for p in fits["paired_starts"]:
    seed = p["gamlss"]["seed"]
    r = json.loads((WORK/"extended"/f"{seed}.json").read_text())
    np.testing.assert_allclose(r["initial"], p["initial"], atol=1e-14, rtol=0.)
    r.update(assess(m, np.array(r["theta"]), r["native_loglik"]))
    r["native_converged"] = all(r["components_converged"]) and r["last_deviance_change"] <= 1e-8
    print(seed, r["native_converged"], r["iterations"], r["residual"])
    rows.append(dict(gamlss=r))
out = dict(starts=rows, selected=summarise(m,rows,"gamlss",fits["separation"]))
print(out["selected"])
(HERE/"extended.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
