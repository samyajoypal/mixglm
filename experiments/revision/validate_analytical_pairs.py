"""Numerical derivative audit, not a fitting, identification or coverage experiment."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np

from experiments.revision.validate_full_louis import observed_hessian
from experiments.simulations.validate_louis_derivatives import CASES
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.families.transformed_location import TRANSFORMED
from mixglm.identifiability import audit_family_tuple
from mixglm.inference.analytic_blocks import ANALYTIC_FAMILIES
from mixglm.inference.louis import (_build_index, _pack_theta, _unpack_theta,
                                    louis_observed_information)
from mixglm.inference.count_pair import count_pair_louis
from mixglm.inference.vectorized import vectorized_louis
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec


def validate_pair(names, x, y, offset, extras):
    fam = [FAMILIES.create(name) for name in names]
    comps = [ComponentSpec(f, LINKS.create(f.default_link_name)) for f in fam]
    idx = _build_index(comps, x.shape[1])
    p = np.array([.37,.63])
    beta = np.array([[.12,-.16],[-.18,.21]])
    t = _pack_theta(pi=p, betas=beta, extras=extras, components=comps, idx=idx)

    def parts(v):
        weights, b, nuisance = _unpack_theta(v, components=comps, idx=idx)
        return [np.log(weights[k])+comp.family.loglik_component(
            y, comp.link.inverse(x@b[k]+offset), nuisance[k]) for k,comp in enumerate(comps)]

    def loglik(v):
        return np.logaddexp(*parts(v)).sum()

    a,b = parts(t)
    tau = np.exp(np.column_stack((a,b))-np.logaddexp(a,b)[:,None])
    args = dict(y=y, X=x, components=comps, pi=p, betas=beta, extras=extras, offset=offset)
    info = louis_observed_information(**args, tau=tau, ridge=0., derivative_method="analytic")
    vec = vectorized_louis(**args, batch_size=7)
    np.testing.assert_allclose(vec.info,info.info,rtol=1e-9,atol=1e-9)
    np.testing.assert_allclose(vec.loglik,loglik(t),rtol=1e-12)
    increments = np.eye(len(t))*1e-5
    score = np.array([(loglik(t+d)-loglik(t-d))/2e-5 for d in increments])
    np.testing.assert_allclose(vec.score,score,rtol=1e-5,atol=1e-6)
    assert sum(info.derivative_sources.values()) == 2*len(y)
    assert all(source.endswith(":analytic") for source in info.derivative_sources)
    err = []
    for step in (3e-4,1e-4):
        ref = -observed_hessian(loglik, t, step)
        err.append(float(np.max(abs(vec.info-ref))/max(1.,np.max(abs(ref)))))
    fast = None
    if set(names) <= {"poisson","nb2","gp1","gp2"}:
        batch = count_pair_louis(**args)
        fast = float(np.max(abs(info.info-batch.info)))
        np.testing.assert_allclose(info.info,batch.info,rtol=1e-9,atol=1e-9)
    return dict(pair=names, normalised_max_error=err, fast_abs_error=fast,
                vectorized_scalar_abs_error=float(np.max(abs(vec.info-info.info))),
                structural_flag=audit_family_tuple(names).status,
                passed=bool(np.all(np.array(err)<1e-3)))


def run():
    register_defaults()
    register_links()
    groups = {}
    extras = {name:params for name,_,_,_,params in CASES}
    extras.update({name:dict(log_sigma=np.log(.38 if name=="log_moyal" else .7))
                   for name in TRANSFORMED})
    extras.update({name:dict(log_alpha=np.log(.45)) for name in ("gp1","gp2")})
    assert set(extras)==ANALYTIC_FAMILIES
    for name in sorted(ANALYTIC_FAMILIES):
        kind = FAMILIES.create(name).support.kind
        groups.setdefault("binary" if name=="bernoulli" else kind,[]).append(name)
    rng = np.random.default_rng(20261218)
    n = 20
    x = np.column_stack((np.ones(n),rng.uniform(-1,1,n)))
    offset = rng.uniform(-.08,.08,n)
    test = {"real":rng.normal(0,.5,n), "positive":np.exp(rng.uniform(-.5,.5,n)),
            "nonnegative_int":np.tile([0.,1.,0.,3.,5.],4),
            "binary":np.tile([0.,1.],10), "unit_interval":rng.uniform(.2,.8,n)}
    rows = []
    for kind, members in groups.items():
        for pair in combinations_with_replacement(members,2):
            rows.append(validate_pair(pair,x,test[kind],offset,[extras[k] for k in pair]))
    return dict(seed=20261218,n=n,groups=groups,steps=[.0003,.0001],tolerance=.001,
                count=len(rows), passed=sum(r["passed"] for r in rows), rows=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = run()
    parser.parse_args().output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["groups"],result["count"],result["passed"])
    print(max(result["rows"],key=lambda r:max(r["normalised_max_error"])))
    assert result["count"]==result["passed"]
