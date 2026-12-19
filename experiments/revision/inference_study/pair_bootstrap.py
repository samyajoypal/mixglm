"""Two-restriction parametric bootstrap for the positive and count designs."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

from experiments.revision.inference_study.bootstrap_lr import LOGIT_MAX, rank_bounds
from experiments.revision.inference_study.fixed import FLOOR, generate
from experiments.revision.inference_study.joint_profile import adequate, squared_distance
from mixglm.families._count_numerics import _rising_sums
from mixglm.inference import vectorized_louis
from mixglm.inference.louis import _build_index
from mixglm.inference.vectorized import _recession_issue


TARGET = {"gamma_lognormal": (.5, -.5), "poisson_nb2": (.6, -.6)}


class Pair:
    """Fixed observed design, in the unstandardised Louis coordinates."""

    def __init__(self, dgm, x, comps):
        if [c.family.name for c in comps] != dgm.split("_") or dgm not in TARGET:
            raise ValueError("Unexpected component order")
        self.x, self.comps = x, comps
        self.count = dgm == "poisson_nb2"
        self.target = np.array(TARGET[dgm])
        idx = _build_index(comps, x.shape[1])
        self.beta, self.extra = idx.beta_slices, idx.extra_slices
        self.eye = np.eye(len(idx.names))
        first, second = [np.arange(s.start+1, s.start+3) for s in self.beta]
        self.c = self.eye[first] - self.eye[second]
        self.anchor = self.c.T @ self.target / 2
        # Replace each pair of slopes by its orthonormal sum direction.
        self.tangent = np.delete(self.eye, second, axis=1)
        self.tangent[:, first] = (self.eye[first]+self.eye[second]).T/np.sqrt(2)
        self.bounds = [(-LOGIT_MAX, LOGIT_MAX)]
        for comp in comps:
            self.bounds.extend([(None, None)]*x.shape[1])
            self.bounds.extend(comp.family.bounds_extra()[k] for k in comp.family.extra_param_names)
        if self.count:
            # q = log(1 + alpha) has a nonvanishing derivative at the Poisson limit.
            self.bounds[-1] = tuple(np.log1p(np.exp(self.bounds[-1])))
        self.restricted_bounds = [b for i, b in enumerate(self.bounds) if i not in second]

    def params(self, theta):
        return dict(pi=expit(np.array([theta[0], -theta[0]])),
                    betas=[theta[s] for s in self.beta],
                    extras=[dict(zip(c.family.extra_param_names, theta[s], strict=True))
                            for c, s in zip(self.comps, self.extra)])

    def starts(self, y):
        order = np.argsort(y, kind="stable")
        groups = np.array_split(order, 2)
        z = np.log(y+.5) if self.count else np.log(y)
        lines, scales = [], []
        for rows in groups:
            design = self.x[rows]
            coef = np.linalg.lstsq(design, z[rows], rcond=None)[0]
            scales.append(np.clip(np.std(z[rows]-design @ coef), .1, 2.))
            if self.count:
                coef[0] += np.log(max(.1, y[rows].mean())/np.exp(design @ coef).mean())
            lines.append(coef)
        for i in (0, 1):
            point = np.zeros(len(self.eye))
            point[self.beta[0]], point[self.beta[1]] = lines[i], lines[1-i]
            if self.count:
                point[-1] = np.log(2.)
            else:
                point[self.extra[0]] = -2*np.log(scales[i])
                point[self.extra[1]] = np.log(scales[1-i])
            yield point
        if self.count:
            # A broad NB2 start avoids tying its initial slopes to the low
            # response half, which can miss a competing dispersed solution.
            broad = np.zeros(len(self.eye))
            broad[self.beta[0]] = lines[1]
            broad[self.beta[1].start] = np.log(max(.1, y.mean()))
            broad[-1] = np.log(2.)
            yield broad

    def objective(self, y):
        """Joint average negative likelihood and gradient; cache y-only terms."""
        x, (s0, s1) = self.x, self.beta
        if self.count:
            counts = y.astype(np.int64)
            factorial = gammaln(y+1)
            maximum = counts.max()
            j = np.arange(min(maximum, 65536), dtype=float)
        else:
            logy = np.log(y)

        def value(t):
            a, b = x @ t[s0], x @ t[s1]
            g = np.empty_like(t)
            if self.count:
                # NB2: sum log(1+j*alpha) and its alpha derivative.
                # Avoid cancellation near the Poisson limit.
                alpha = np.expm1(t[-1])
                if maximum <= len(j):
                    u = j*alpha
                    rising = np.concatenate(([0.], np.cumsum(np.log1p(u))))[counts]
                    drising = np.concatenate(([0.], np.cumsum(j/(1+u))))[counts]
                else:
                    rising, drising, _ = _rising_sums(y, np.full_like(y, alpha))
                    drising /= alpha
                mu, m = np.exp(a), np.exp(b)
                z = m*alpha
                logden = np.log1p(z)
                den = 1+z
                dd = (logden-z/den)/(alpha*alpha)
                small = z < .001
                if small.any():
                    v = z[small]
                    dd[small] = m[small]**2*(.5+v*(-2/3+v*(.75+v*(-.8+v*5/6))))
                l0 = y*a-mu-factorial
                l1 = rising+y*(b-logden)-logden/alpha-factorial
                u0, u1 = y-mu, (y-m)/den
                nuisance = (1+alpha)*(drising+dd-y*m/den)
            else:
                k = np.exp(t[s0.stop])
                r, z = logy-a, logy-b
                v = np.expm1(r)
                z2 = z*z*np.exp(-2*t[-1])
                l0 = k*(t[s0.stop]+r-1-v)-gammaln(k)-logy
                l1 = -.5*(np.log(2*np.pi)+z2)-t[-1]-logy
                u0, u1 = k*v, z*np.exp(-2*t[-1])
                nuisance = z2-1
            l0 -= np.logaddexp(0., -t[0])
            l1 -= np.logaddexp(0., t[0])
            tau = expit(l0-l1)
            w = expit(l1-l0)
            g[0] = tau.sum()-len(y)*expit(t[0])
            g[s0], g[s1] = x.T @ (tau*u0), x.T @ (w*u1)
            if not self.count:
                g[s0.stop] = k*(tau @ (t[s0.stop]-digamma(k)+r-v))
            g[-1] = w @ nuisance
            return -np.logaddexp(l0, l1).mean(), -g/len(y)

        return value

    def solve(self, objective, starts, restricted):
        basis = self.tangent if restricted else self.eye
        offset = self.anchor if restricted else 0.
        bounds = self.restricted_bounds if restricted else self.bounds

        def value(z):
            with np.errstate(over="ignore", invalid="ignore"):
                f, g = objective(offset+basis @ z)
            if not np.isfinite(f) or not np.isfinite(g).all():
                return np.inf, np.zeros_like(z)
            return f, basis.T @ g

        candidates = []
        for start in starts:
            ans = minimize(value, basis.T @ start, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(ftol=1e-15, gtol=1e-9, maxiter=500, maxls=50, maxcor=20))
            if np.isfinite(ans.fun):
                candidates.append((float(ans.fun), offset+basis @ ans.x))
        return min(candidates, key=lambda a: a[0], default=(np.inf, None))

    def public(self, point):
        theta = point.copy()
        if self.count:
            theta[-1] = np.log(np.expm1(point[-1]))
        return theta

    def certify(self, y, theta, loss, restricted, face):
        params = self.params(theta)
        for comp, beta in zip(self.comps, params["betas"]):
            eta = self.x @ beta
            if comp.link.name == "log" and (eta.min() <= np.log(1e-12) or eta.max() >= 700):
                return "log-link domain", None
        v = vectorized_louis(X=self.x, y=y, components=self.comps, min_pi=FLOOR,
                             information_only=True, **params)
        if abs(v.loglik+len(y)*loss) > 1e-6 or (restricted and
                np.max(abs(self.c @ theta-self.target)) > 1e-9):
            raise ValueError("Inconsistent likelihood or restriction")
        for issue in v.issues:
            if issue != "not stationary" and not (face and "log_alpha" in issue):
                return issue, v
        basis = self.tangent if restricted else self.eye
        if face:
            basis = basis[:, :-1]
        u = basis.T @ v.score
        if (np.max(abs(u))/len(y) > 1e-6 or
                abs(v.score[0])/(2*len(y)*params["pi"].prod()) > 1e-6):
            return "score", v
        info = basis.T @ v.info @ basis
        if not adequate(info):
            return "curvature", v
        if u @ np.linalg.solve(info, u) > 1e-4:
            return "scaled score", v
        return None, v

    def fit(self, y, save=False):
        if not np.isfinite(y).all() or (not self.count and np.any(y <= 1e-300)):
            return dict(error="response domain")
        if self.count:
            issue = _recession_issue(self.x, y, "nonnegative_int")
            if issue:
                return dict(error=issue)
        objective = self.objective(y)
        starts = list(self.starts(y))
        result = {}
        for name in ("restricted", "unrestricted"):
            restricted = name == "restricted"
            loss, t = self.solve(objective, starts, restricted)
            if t is None:
                return dict(error=name+": no finite solution")
            face = self.count and t[-1] == self.bounds[-1][0]
            if face:
                result[name+"_alpha"] = "lower"
                if objective(t)[1][-1] < -1e-6:
                    return dict(error=name+": dispersion direction")
            theta = self.public(t)
            issue, v = self.certify(y, theta, loss, restricted, face)
            if save:
                result[name] = dict(theta=theta.tolist(), ll=-loss*len(y))
            if issue:
                result["error"] = name+": "+issue
                return result
            if restricted:
                ll0 = v.loglik
                starts.insert(0, t)
        if v.loglik < ll0-1e-6:
            return dict(error="nesting")
        result["lr"] = 2*max(0., v.loglik-ll0)
        if save and not face:
            cov = self.c @ np.linalg.solve(v.info, self.c.T)
            result["wald"] = squared_distance(self.c @ theta, cov, self.target)
        return result

    def simulate(self, theta, rng):
        if np.max(abs(self.c @ theta-self.target)) > 1e-9:
            raise ValueError("Bootstrap parent violates the joint null")
        first = rng.random(len(self.x)) < expit(theta[0])
        a = np.exp(self.x[first] @ theta[self.beta[0]])
        b = self.x[~first] @ theta[self.beta[1]]
        y = np.empty(len(first))
        if self.count:
            size = np.exp(-theta[-1])
            y[first] = rng.poisson(a)
            # Gamma-Poisson mixing avoids loss of precision in p near one.
            y[~first] = rng.poisson(rng.gamma(size, np.exp(b)/size))
        else:
            shape = np.exp(theta[self.beta[0].stop])
            y[first] = rng.gamma(shape, a/shape)
            y[~first] = rng.lognormal(b, np.exp(theta[-1]))
        return y


def experiment(task, draws):
    dg = task["dgm"]
    std, y, comps, scaler, truth = generate(dg, task["n"], task["h"], task["seed"])
    model = Pair(dg, std*scaler.scale_+scaler.mean_, comps)
    beta = np.array(truth["beta_input_scale"])
    expected = model.target+task["h"]/(2*np.sqrt(task["n"]))
    if not np.allclose((beta[0]-beta[1])[1:3], expected, atol=1e-12, rtol=0.):
        raise ValueError("Wrong simulated alternative")
    fit = model.fit(y, save=True)
    if "lr" not in fit:
        return fit
    estimated = np.stack(model.params(np.array(fit["unrestricted"]["theta"]))["betas"])
    fit["reversed"] = bool(np.linalg.norm(estimated-beta[::-1]) < np.linalg.norm(estimated-beta))
    parent = np.array(fit["restricted"]["theta"])
    fit["draws"] = [model.fit(model.simulate(parent, np.random.default_rng(s)))
                    for s in np.random.SeedSequence(task["boot_seed"]).spawn(draws)]
    fit["p_bounds"] = rank_bounds(fit["lr"], fit["draws"])
    return fit
