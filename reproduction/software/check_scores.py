"""Cross-check each accepted training likelihood and independent test score with SciPy."""
import numpy as np
from scipy.special import expit, gammaln
from scipy.stats import norm, t, gamma, lognorm, poisson, nbinom
from reproduction.software.grid import ROOT, dataset
from reproduction.software.report import read, passed


def likelihood(x,y,name,theta):
    p = x.shape[1]
    a = x@theta[1:1+p]
    offset = 1+p+(name!="poisson_nb2")
    b = x@theta[offset:offset+p]
    if name=="gaussian_t":
        v = norm.logpdf(y,a,np.exp(theta[p+1]/2))
        w = t.logpdf(y,2+np.exp(theta[-1]),loc=b,scale=np.exp(theta[-2]))
    elif name=="gamma_lognormal":
        k = np.exp(theta[p+1])
        v = gamma.logpdf(y,k,scale=np.exp(a)/k)
        w = lognorm.logpdf(y,np.exp(theta[-1]),scale=np.exp(b))
    else:
        size = np.exp(-theta[-1])
        v = poisson.logpmf(y,np.exp(a))
        if size < 1e6:
            w = nbinom.logpmf(y,size,expit(-b-theta[-1]))
        else:
            # Near the Poisson limit, subtracting two log-gamma terms loses digits.
            rising = np.r_[0.,np.cumsum(np.log1p(np.arange(int(y.max()))/size))]
            w = (rising[y.astype(int)] + y*b - gammaln(1+y)
                 - (size+y)*np.log1p(np.exp(b)/size))
    return np.logaddexp(v-np.logaddexp(0.,-theta[0]),w-np.logaddexp(0.,theta[0]))


def verify(folder):
    row = read(folder/"result.json")
    x,y,_,sc = dataset(row)
    u,v,_,ts = dataset(row,True)
    u = sc.transform(u*ts.scale_+ts.mean_)
    for key,file in [("mixglm","mixglm.json"),("gamlss","R.json"),("gamlss2","rs.json")]:
        if not passed(row,key):
            continue
        model = read(folder/file)
        if key=="mixglm":
            a,b = model["betas"]
            first,last = model["extras"]
            theta = np.r_[np.log(model["pi"][0]/model["pi"][1]),a,list(first.values()),b,
                           [last["log_sigma"],last["log_nu_m2"]] if "log_nu_m2" in last else list(last.values())]
        else:
            theta = np.array(model["theta"])
        ll = likelihood(x,y,row["name"],theta).sum()
        score = likelihood(u,v,row["name"],theta).mean()
        yield abs(ll-row[key]["ll"]), abs(score-row[key]["log_score"])


if __name__=="__main__":
    errors = np.array([v for p in (ROOT/"study").glob("*/result.json") for v in verify(p.parent)])
    print(len(errors),"fits; largest discrepancies in log likelihood and mean test score:",errors.max(axis=0))
    assert np.all(errors.max(axis=0)<[1e-4,1e-6])
