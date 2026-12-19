"""Fixed-point CPU benchmarks. No model selection, training or simulation refits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy import special
from threadpoolctl import threadpool_info

from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.inference.louis import _build_index, _pack_theta
from mixglm.inference.vectorized import vectorized_louis
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec


PAIRS = (("poisson","nb2"), ("gaussian","student_t"), ("gamma","lognormal"))
GRID = [(n,p,k) for n in (300,1500,6000) for p in (3,9) for k in (2,3)]
GRID += [(1500,3,k) for k in (1,5,8)] + [(1500,15,3)]
SEED = 20261218


def fixture(pair, n, p, k):
    register_defaults()
    register_links()
    rng = np.random.default_rng([SEED, PAIRS.index(pair), n, p, k])
    x = np.column_stack((np.ones(n),rng.normal(size=(n,p-1))))
    weights = np.arange(2,k+2,dtype=float)
    weights /= weights.sum()
    beta = rng.normal(0,.35/np.sqrt(p),(k,p))
    beta[:,0] = np.linspace(-1,1,k) if k>1 else .2
    names = [pair[j%2] for j in range(k)]
    z = rng.choice(k,n,p=weights)
    y = np.empty(n)
    extras, components = [], []
    for j,name in enumerate(names):
        fam = FAMILIES.create(name)
        components.append(ComponentSpec(fam,LINKS.create(fam.default_link_name)))
        pick = z==j
        eta = x[pick] @ beta[j]
        scale = .65+.02*j
        extra = {}
        if name=="poisson":
            y[pick] = rng.poisson(np.exp(eta))
        elif name=="nb2":
            extra = dict(log_alpha=np.log(scale))
            y[pick] = rng.negative_binomial(1/scale,1/(1+scale*np.exp(eta)))
        elif name=="gaussian":
            extra = dict(log_sigma2=2*np.log(scale))
            y[pick] = rng.normal(eta,scale)
        elif name=="student_t":
            extra = dict(log_sigma=np.log(scale),log_nu_m2=np.log(5.))
            y[pick] = eta + scale*rng.standard_t(7,len(eta))
        elif name=="gamma":
            extra = dict(log_shape=np.log(3.))
            y[pick] = rng.gamma(3.,np.exp(eta)/3.)
        else:
            extra = dict(log_sigma=np.log(scale))
            y[pick] = rng.lognormal(eta,scale)
        extras.append(extra)
    idx = _build_index(components,p)
    pars = dict(components=components,pi=weights,betas=beta,extras=extras)
    theta = _pack_theta(**pars,idx=idx)
    return dict(y=y,X=x,**pars),theta,idx,names


def evaluator(names,idx,xp,sp):
    """Same independent, fully normalised likelihood for NumPy and JAX."""
    def evaluate(t,x,y,score=False):
        parts, deriv = [], []
        logits = xp.concatenate([t[:len(names)-1],xp.zeros(1)])
        logpi = logits-sp.logsumexp(logits)
        for j,name in enumerate(names):
            eta = x @ t[idx.beta_slices[j]]
            a = t[idx.extra_slices[j]]
            if name=="poisson":
                mu = xp.exp(eta)
                ll = y*eta-mu-sp.gammaln(y+1)
                if score:
                    deriv.append((y-mu,))
            elif name=="nb2":
                r = xp.exp(-a[0])
                q = xp.logaddexp(0.,eta+a[0])
                ll = sp.gammaln(y+r)-sp.gammaln(r)-sp.gammaln(y+1)+y*(eta+a[0])-(y+r)*q
                if score:
                    mu = xp.exp(eta)
                    g = r*(y-mu)/(mu+r)
                    deriv.append((g,r*(sp.digamma(r)-sp.digamma(y+r)+q)+g))
            elif name in ("gaussian","lognormal"):
                gauss = name=="gaussian"
                v = a[0] if gauss else 2*a[0]
                u = y-eta if gauss else xp.log(y)-eta
                b = u*xp.exp(-v)
                ll = -.5*(xp.log(2*xp.pi)+v+u*b)
                if not gauss:
                    ll -= xp.log(y)
                if score:
                    deriv.append((b,(.5 if gauss else 1.)*(u*b-1)))
            elif name=="gamma":
                shape = xp.exp(a[0])
                r = y*xp.exp(-eta)
                ll = (shape-1)*xp.log(y)-shape*r+shape*(a[0]-eta)-sp.gammaln(shape)
                if score:
                    deriv.append((shape*(r-1),shape*(xp.log(y)-r+a[0]+1-eta-sp.digamma(shape))))
            elif name=="student_t":
                nu = 2+xp.exp(a[1])
                z = (y-eta)*xp.exp(-a[0])
                q = xp.log1p(z*z/nu)
                ll = (sp.gammaln((nu+1)/2)-sp.gammaln(nu/2)-.5*xp.log(nu*xp.pi)
                      -a[0]-.5*(nu+1)*q)
                if score:
                    v = (nu+1)*z/(nu+z*z)
                    deriv.append((v*xp.exp(-a[0]),v*z-1,.5*(nu-2)*(
                        sp.digamma((nu+1)/2)-sp.digamma(nu/2)+(v*z-1)/nu-q)))
            parts.append(ll+logpi[j])
        parts = xp.stack(parts)
        marginal = sp.logsumexp(parts,axis=0)
        if not score:
            return marginal.sum()
        tau = xp.exp(parts-marginal)
        result = [tau[:-1].sum(axis=1)-len(y)*xp.exp(logpi[:-1])]
        for w,g in zip(tau,deriv):
            result.extend((x.T @ (w*g[0]),xp.array([w @ a for a in g[1:]])))
        return xp.concatenate(result)
    return evaluate


def difference(f,t,step,gradient=False):
    h = step*np.maximum(1.,abs(t))
    eye = np.diag(h)
    if gradient:
        H = np.array([(f(t+v)-f(t-v))/(2*a) for a,v in zip(h,eye)])
        return -(H+H.T)/2
    H = np.empty_like(eye)
    f0 = f(t)
    for i,a in enumerate(eye):
        H[i,i] = (2*f0-f(t+a)-f(t-a))/h[i]**2
        for j,b in enumerate(eye[:i]):
            H[i,j] = H[j,i] = (f(t+a-b)+f(t-a+b)-f(t+a+b)-f(t-a-b))/(4*h[i]*h[j])
    return H


def timed(f):
    start = time.perf_counter_ns()
    value = f()
    return value,(time.perf_counter_ns()-start)/1e6


def run(pair,n,p,k,repeats):
    import jax
    import jax.numpy as jnp
    import jax.scipy.special as jsp
    args,t,idx,names = fixture(pair,n,p,k)
    x,y = args["X"],args["y"]
    like = evaluator(names,idx,np,special)
    auto = jax.jit(jax.hessian(evaluator(names,idx,jnp,jsp)))
    device = tuple(jax.device_put(v).block_until_ready() for v in (t,x,y))
    funcs = dict(louis=lambda:vectorized_louis(**args,information_only=True).info,
                 jax=lambda:-np.asarray(auto(*device).block_until_ready()),
                 score_fd=lambda:difference(lambda v:like(v,x,y,True),t,1e-5,True),
                 scalar_fd=lambda:difference(lambda v:like(v,x,y),t,3e-4))
    result = vectorized_louis(**args,information_only=True)
    np.testing.assert_allclose(result.loglik,like(t,x,y),rtol=1e-11,atol=1e-8)
    np.testing.assert_allclose(result.score,like(t,x,y,True),rtol=1e-8,atol=1e-8)
    errors,first,raw = {},{},{}
    for key,f in funcs.items():
        V,first[key] = timed(f)
        errors[key] = float(np.max(abs(V-result.info))/max(1.,np.max(abs(result.info))))
        raw[key] = []
    rng = np.random.default_rng([SEED,n,p,k])
    for _ in range(repeats):
        for key in rng.permutation(list(funcs)):
            _,ms = timed(funcs[key])
            raw[key].append(ms)
    return dict(n=n,p=p,k=k,names=names,d=len(t),first_ms=first,raw_ms=raw,
                median_ms={key:np.median(val) for key,val in raw.items()},
                errors=errors,passed=bool(errors["jax"]<1e-8 and errors["score_fd"]<1e-6
                                         and errors["scalar_fd"]<1e-3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--repeats",type=int,default=5)
    a = parser.parse_args()
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    import jax
    jax.config.update("jax_enable_x64",True)
    assert jax.default_backend()=="cpu"
    a.out.mkdir(parents=True,exist_ok=True)
    settings = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                    jax=jax.__version__,cpu=platform.processor(),node=platform.node(),seed=SEED,
                    threads=[(b["internal_api"],b["num_threads"]) for b in threadpool_info()],
                    repeats=a.repeats,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(settings,flush=True)
    for pair in PAIRS:
        for n,p,k in ([(100,3,3)] if a.smoke else GRID):
            file = a.out / f"{pair[0]}-{n}-{p}-{k}.json"
            if file.exists():
                prev = json.loads(file.read_text())
                if prev["settings"]!=json.loads(json.dumps(settings)):
                    raise ValueError(f"Incompatible existing output: {file}")
                continue
            data = run(pair,n,p,k,a.repeats)
            print(file,data["passed"],data["errors"],data["median_ms"],flush=True)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(settings=settings,**data),allow_nan=False)+"\n")
            tmp.replace(file)
