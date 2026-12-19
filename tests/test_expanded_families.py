import unittest
import numpy as np
from scipy import integrate, special, stats

from mixglm.em.pem import fit_pem
from mixglm.families.base import FamilyParams
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.families.transformed_location import TRANSFORMED
from mixglm.identifiability import audit_family_tuple
from mixglm.inference import count_pair_louis, louis_observed_information
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec
from mixglm.selection.model_space import families_by_support


def spec(name):
    family = FAMILIES.create(name)
    return ComponentSpec(family, LINKS.create(family.default_link_name))


class ExpandedFamilies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_defaults()
        register_links()

    def test_logdensities_means_and_scores(self):
        for name, (kind, kernel) in TRANSFORMED.items():
            with self.subTest(name=name):
                f = spec(name).family
                dist = getattr(stats, "norm" if kernel=="normal" else kernel)
                mu = np.array([-.45,.2,.6])
                x = np.array([-.4,.17,.81])
                s = .25
                y, jac = x, 0.
                if kind=="positive":
                    y, jac = np.exp(x), -x
                elif kind=="unit_interval":
                    y = special.expit(x)
                    jac = -np.log(y*(1-y))
                extra = dict(log_sigma=np.log(s))
                ref = dist.logpdf(x,loc=mu,scale=s) + jac
                np.testing.assert_allclose(f.loglik_component(y,mu,extra),ref,atol=1e-12)
                transform = {"real":lambda a:a, "positive":np.exp, "unit_interval":special.expit}[kind]
                expected, _ = integrate.quad_vec(lambda z:transform(mu+s*z)*dist.pdf(z),-80.,160.)
                np.testing.assert_allclose(f.mean_from_mu(mu,extra),expected,rtol=2e-9,atol=1e-10)
                if kind=="unit_interval":
                    with self.assertRaises(ValueError):
                        f.transform_response(np.array([0.,.5,1.]))
                self.check_scores(f,y,mu,extra)

    def check_scores(self,f,y,mu,extra):
        from mixglm.em.mstep import _analytic_scores
        comp = spec(f.name)
        eta = np.log(mu) if f.default_link_name=="log" else mu
        key, = f.extra_param_names
        h = 1e-5
        def ll(d, e):
            return f.loglik_component(y,comp.link.inverse(eta+d),{key:extra[key]+e})
        b, e = _analytic_scores(y=y,eta=eta,comp=comp,extra=extra)
        np.testing.assert_allclose(b,(ll(h,0)-ll(-h,0))/(2*h),rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(e[:,0],(ll(0,h)-ll(0,-h))/(2*h),rtol=1e-7,atol=1e-8)

    def test_gp_moments_and_scores(self):
        for p in (1,2):
            f = spec(f"gp{p}").family
            extra = dict(log_alpha=np.log(.35))
            y = np.arange(1000.)
            mu = np.full_like(y,1.3)
            prob = np.exp(f.loglik_component(y,mu,extra))
            np.testing.assert_allclose([prob.sum(), y@prob, (y-1.3)**2@prob],
                [1.,1.3,1.3*(1+.35*1.3**(p-1))**2],rtol=1e-10)
            self.check_scores(f,y[:10],np.linspace(.2,2,10),extra)
            with self.assertRaises(ValueError):
                f.logpdf_or_logpmf(np.array([1.5]),FamilyParams(np.array([1.]),extra))

    def test_gp_statsmodels(self):
        try:
            from statsmodels.distributions.discrete import genpoisson_p
        except ImportError:
            self.skipTest("Independent statsmodels GP check requires statsmodels")
        for p in (1,2):
            y = np.array([0.,1.,2.,9.])
            mu = np.array([.8,.3,1.5,4.])
            actual = spec(f"gp{p}").family.loglik_component(y,mu,dict(log_alpha=np.log(.37)))
            np.testing.assert_allclose(actual,genpoisson_p.logpmf(y,mu,.37,p),atol=1e-12)

    def test_smoke_fits(self):
        rng = np.random.default_rng(20261218)
        x = np.column_stack((np.ones(300),rng.normal(size=300)))
        for name in [*TRANSFORMED,"gp1","gp2"]:
            with self.subTest(name=name):
                c = spec(name)
                loc = .3 + .25*x[:,1]
                if name in TRANSFORMED:
                    kind,kernel = TRANSFORMED[name]
                    dist = getattr(stats,"norm" if kernel=="normal" else kernel)
                    t = loc+.28*dist.rvs(size=len(x),random_state=rng)
                    y = {"positive":np.exp,"unit_interval":special.expit,"real":lambda a:a}[kind](t)
                else:
                    y = rng.negative_binomial(2,2/(2+np.exp(loc))).astype(float)
                fit = fit_pem(y=y,X=x,components=[c],n_starts=1,init="quantile_glm",
                              seed=17,stationarity_tol=1e-5,joint_polish=True)
                self.assertTrue(fit.converged)
                self.assertTrue(np.isfinite(fit.loglik))

    def test_paired_fits(self):
        rng = np.random.default_rng(1805)
        x = np.column_stack((np.ones(400),rng.uniform(-1,1,400)))
        for name in [*TRANSFORMED,"gp1","gp2"]:
            with self.subTest(name=name):
                if name in TRANSFORMED:
                    kind,kernel = TRANSFORMED[name]
                    dist = getattr(stats,"norm" if kernel=="normal" else kernel)
                    left = -1.5 + .2*x[:200,1] + .23*dist.rvs(size=200,random_state=rng)
                    right = 1.5 - .3*x[200:,1] + .25*rng.normal(size=200)
                    transform = {"positive":np.exp, "real":lambda a:a, "unit_interval":special.expit}[kind]
                    other = {"positive":"lognormal","real":"gaussian","unit_interval":"logit_normal"}[kind]
                    y = transform(np.r_[left,right])
                else:
                    y = np.r_[rng.negative_binomial(3,.7,200),rng.poisson(16,200)].astype(float)
                    other = "poisson"
                pair = [spec(name), spec(other)]
                fit = fit_pem(y=y,X=x,components=pair,n_starts=1,init="quantile_glm",
                              seed=17,stationarity_tol=1e-5,joint_polish=True)
                self.assertTrue(fit.converged)
                self.assertTrue(np.isfinite(fit.loglik))
                np.testing.assert_allclose(fit.responsibilities.sum(axis=1),1.,atol=1e-10)

    def test_overlap_warnings(self):
        self.assertIn("logit_normal", families_by_support(np.array([.3,.7])).family_names)
        self.assertNotIn("logit_normal", families_by_support(np.array([0.,.7])).family_names)
        for pair in (("gp1","gp2"),("gamma","weibull"),("exponential","weibull"),("beta","logit_logistic")):
            self.assertEqual(audit_family_tuple(pair).status,"needs_restrictions")

    def test_pair_covariance_and_guards(self):
        rng = np.random.default_rng(950)
        x = np.column_stack((np.ones(4000), rng.normal(size=4000)))
        y = np.where(rng.random(len(x)) < .55, rng.poisson(np.exp(2+.2*x[:,1])),
                     rng.negative_binomial(2,2/(2+np.exp(-.4-.2*x[:,1])))).astype(float)
        args = dict(y=y,X=x,pi=np.array([.55,.45]),betas=np.array([[2.,.2],[-.4,-.2]]),
                    components=[spec("poisson"),spec("nb2")],extras=[{},dict(log_alpha=np.log(.5))])
        lp = np.column_stack([np.log(w)+c.family.loglik_component(y,np.exp(x@b),e)
             for w,b,c,e in zip(args["pi"],args["betas"],args["components"],args["extras"])])
        fast = count_pair_louis(**args)
        slow = louis_observed_information(**args, tau=special.softmax(lp,axis=1),ridge=0.,derivative_method="analytic")
        self.assertIsNotNone(fast.cov)
        np.testing.assert_allclose(fast.cov,slow.cov,rtol=1e-9,atol=1e-11)
        self.assertEqual(fast.param_names,slow.param_names)
        args["pi"] = np.array([1e-7,1-1e-7])
        with self.assertRaises(ValueError):
            count_pair_louis(**args)
        args.update(pi=np.array([.5,.5]),components=[spec("poisson")]*2,
                    extras=[{},{}],betas=np.zeros((2,2)))
        self.assertIsNone(count_pair_louis(**args).cov)
