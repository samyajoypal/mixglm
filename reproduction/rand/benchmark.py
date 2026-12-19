"""Cold inputs excluded; each timed operation returns information and covariance."""
import json
import platform
import time

import numpy as np
import scipy
from scipy.special import expit, digamma
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.revision.validate_full_louis import observed_hessian
from inputs import HERE, inputs
from model import RandModel
from mixglm.inference.count_pair import count_pair_louis


def fast_score(m, t):
    # Independent score using the size parametrisation, at interior values only.
    nb, po, a, b = m.parts(t)
    z = expit(nb-po)
    mu, r = np.exp(a), np.exp(-t[6])
    u = r*(digamma(r)-digamma(r+m.y)+np.log1p(mu/r)+(m.y-mu)/(mu+r))
    return np.r_[np.sum(z-expit(t[0])), m.x.T @ (z*(m.y-mu)*r/(mu+r)),
                 z @ u, m.x.T @ ((1-z)*(m.y-np.exp(b)))]


def score_hessian(m, t, step=1e-5):
    h = step*np.maximum(1.,abs(t))
    J = np.array([(fast_score(m,t+v)-fast_score(m,t-v))/(2*delta)
                  for v,delta in zip(np.diag(h),h)])
    return -(J+J.T)/2


def invert(info):
    return info, np.linalg.inv(info)


def compare(m, t, repetitions=15, *, joint=None):
    np.testing.assert_allclose(fast_score(m,t), m.score(t), rtol=1e-8, atol=1e-9)
    def reusable():
        res = count_pair_louis(y=m.y, X=m.x, components=m.components, **m.state(t))
        return res.info,res.cov
    methods = dict(original_louis=lambda: m.original(t),
                   vectorised_louis=lambda: invert(m.vectorised(t)),
                   count_pair_louis=reusable,
                   likelihood_fd=lambda: invert(-observed_hessian(m.loglik,t,3e-4)),
                   score_fd=lambda: invert(score_hessian(m,t)))
    if joint is not None:
        def general():
            res = joint()
            return res.info, res.cov
        methods["general_louis"] = general
    # Preflight and warm up each implementation before timing.
    matrices = {key: f() for key, f in methods.items()}
    I, V = matrices["original_louis"]
    checks = {}
    for step in (1e-3,1e-4):
        matrices[f"likelihood_fd_{step}"] = invert(-observed_hessian(m.loglik,t,step))
    for key, (H,C) in matrices.items():
        np.linalg.cholesky(H)
        err = np.max(abs(H-I))/max(1.,np.max(abs(H)))
        checks[key] = dict(relative_max_difference=err, relative_cov_frobenius=np.linalg.norm(C-V)/np.linalg.norm(V),
                           se=np.sqrt(m.age@C@m.age))
        assert err < (1e-10 if "louis" in key else 1e-3)
    samples = {key: [] for key in methods}
    rng = np.random.default_rng(20261218)
    for _ in range(repetitions):
        for key in rng.permutation(list(methods)):
            f = methods[key]
            start = time.perf_counter_ns()
            f()
            samples[key].append((time.perf_counter_ns()-start)/1e6)
    stats = {k: dict(zip(("q1","median","q3"),np.percentile(v,[25,50,75]))) for k,v in samples.items()}
    return dict(n=len(m.y), dimensions=len(t), relative_step=3e-4, score_step=1e-5,
                matrix_checks=checks, milliseconds=stats, raw_ms=samples,
                system=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            threads=[(b["internal_api"],b["num_threads"]) for b in threadpool_info()]))


if __name__ == "__main__":
    X, y, meta = inputs()
    m = RandModel(X, y, meta["scale_ddof0"][0])
    chosen = json.loads((HERE/"fits.json").read_text())["selected"]["mixglm"]
    assert not chosen["withheld"]
    with threadpool_limits(limits=1):
        report = compare(m,np.array(chosen["theta"]))
    (HERE/"benchmark_extended.json").write_text(json.dumps(report,indent=2, allow_nan=False)+"\n")
    print(report["matrix_checks"],report["milliseconds"])
