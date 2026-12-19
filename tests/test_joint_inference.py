from dataclasses import replace
import unittest

import numpy as np
from scipy import special, stats

from experiments.revision.benchmark_joint_information import fixture, PAIRS
from mixglm.families.registry import FAMILIES, register_defaults
from mixglm.inference import (joint_information_from_model, linear_wald,
                              nonlinear_wald, vectorized_louis, louis_observed_information)
from mixglm.inference.analytic_blocks import ANALYTIC_FAMILIES
from mixglm.links.registry import LINKS, register_defaults as register_links
from mixglm.model.component import ComponentSpec
from mixglm.model.mixture_glm import MixtureGLM


class JointInference(unittest.TestCase):
    def test_separation_and_rescaled_nonstationarity(self):
        register_defaults()
        register_links()
        x = np.column_stack((np.ones(100), np.tile([-1., 1.], 50)))
        def result(name, y, beta, design=x):
            family = FAMILIES.create(name)
            comp = ComponentSpec(family, LINKS.create(family.default_link_name))
            return vectorized_louis(y=y, X=design, components=[comp], pi=[1.],
                                    betas=[beta], extras=[{}])

        binary = result("bernoulli", (x[:, 1]+1)/2, [0., 16.])
        self.assertIn("binary separation", binary.issues)
        zero = result("poisson", np.zeros(100), [-16., 0.])
        self.assertIn("count recession direction", zero.issues)
        counts = result("poisson", (x[:, 1]+1)/2, [-8., 8.])
        self.assertIn("count recession direction", counts.issues)
        singular = result("poisson", x[:, 1]+1, [0., 0.], x*[1., 1e-7])
        self.assertIn("non-positive or ill-conditioned information", singular.issues)
        small = result("poisson", x[:, 1]+1, [0., 0.], x*[1., 5e-6])
        self.assertLess(small.stationarity, 1e-5)
        self.assertGreater(small.newton_decrement, 1.)
        self.assertIn("large information-scaled score", small.issues)
        for r in (zero, counts, binary, small, singular):
            with self.assertRaises(ValueError):
                linear_wald(r, [1., 0.])

    def test_stable_translation(self):
        args, *_ = fixture(PAIRS[1], 200, 3, 1)
        x, y = args["X"], args["y"]
        z = x.copy()
        z[:, 1] += 1e8
        def at(design, value):
            model = MixtureGLM(args["components"]).fit(y, design, n_starts=1, seed=2,
                                                      joint_polish=True, stationarity_tol=1e-6)
            r = joint_information_from_model(model=model, y=y, X=design)
            return linear_wald(r, [1., value, 0., 0.])
        original, shifted = at(x, 0.), at(z, 1e8)
        np.testing.assert_allclose(shifted.se, original.se, rtol=1e-7)
        self.assertAlmostEqual(shifted.pvalue, original.pvalue, places=7)

    def test_unoccupied_tails_and_active_floor(self):
        register_defaults()
        register_links()
        x = np.ones((4, 1))
        comps = [ComponentSpec(FAMILIES.create(n), LINKS.create("identity"))
                 for n in ("gumbel_l", "gaussian")]
        with np.errstate(over="raise", invalid="raise"):
            r = vectorized_louis(X=x, y=np.array([0., .01, 4., 9.]), components=comps,
                                 pi=[.3, .7], min_pi=.3, betas=[[0.], [4.]],
                                 extras=[{"log_sigma": np.log(.01)}, {"log_sigma2": 0.}])
        self.assertTrue(np.isfinite(r.info).all())
        self.assertIn("active mixing-weight constraint", r.issues)

    def test_strict_fits_for_additional_score_blocks(self):
        register_defaults()
        register_links()
        rng = np.random.default_rng(108)
        n = 400
        x = np.column_stack((np.ones(n), rng.normal(size=n)))
        mu = np.exp(.1+.2*x[:, 1])
        responses = dict(beta=rng.beta(3, 5, n), bernoulli=rng.binomial(1, .4, n),
                         exponential=rng.exponential(mu), geometric=rng.geometric(1/(1+mu))-1)
        for name, y in responses.items():
            with self.subTest(name=name):
                f = FAMILIES.create(name)
                c = ComponentSpec(f, LINKS.create(f.default_link_name))
                model = MixtureGLM([c]).fit(y, x, seed=5, n_starts=1, joint_polish=True,
                                            stationarity_tol=1e-6)
                result = joint_information_from_model(model=model, y=y, X=x)
                self.assertFalse(result.issues)
                self.assertLess(result.stationarity, 1e-6)
                self.assertTrue(np.isfinite(linear_wald(result, {"beta[0][1]": 1}).pvalue))

    def test_all_blocks_in_large_mixtures(self):
        register_defaults()
        register_links()
        rng = np.random.default_rng(42)
        groups = {}
        for name in sorted(ANALYTIC_FAMILIES):
            f = FAMILIES.create(name)
            kind = "binary" if name == "bernoulli" else f.support.kind
            groups.setdefault(kind, []).append(ComponentSpec(f, LINKS.create(f.default_link_name)))
        self.assertEqual(len(ANALYTIC_FAMILIES), 32)
        n = 20
        x = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
        responses = dict(real=rng.normal(size=n), positive=np.exp(rng.uniform(-.6, .6, n)),
                         binary=np.arange(n) % 2, unit_interval=rng.uniform(.25, .75, n),
                         nonnegative_int=np.arange(n) % 6)
        offset = rng.uniform(-.04, .04, n)
        for kind, members in groups.items():
            with self.subTest(kind=kind):
                comps = members if len(members) >= 3 else members*3
                y, k = responses[kind].astype(float), len(comps)
                pi = rng.dirichlet(np.ones(k))
                beta = rng.normal(0, .1, (k, 3))
                ex = [c.family.initialize_extra(y, np.ones(n)) for c in comps]
                parts = np.column_stack([
                    np.log(pi[j]) + c.family.loglik_component(
                        y, c.link.inverse(x @ beta[j] + offset), ex[j])
                    for j, c in enumerate(comps)])
                args = dict(y=y, X=x, components=comps, pi=pi, betas=beta, extras=ex, offset=offset)
                ref = louis_observed_information(**args, tau=special.softmax(parts, axis=1),
                                                 ridge=0., derivative_method="analytic")
                a = vectorized_louis(**args, batch_size=7)
                np.testing.assert_allclose(a.info, ref.info, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(a.loglik, special.logsumexp(parts, axis=1).sum())
                self.assertEqual(sum(a.derivative_sources.values()), n*k)
                self.assertEqual(a.param_names, ref.param_names)
                b = vectorized_louis(**args, information_only=True)
                np.testing.assert_allclose(a.info, b.info, atol=1e-10)
                np.testing.assert_allclose(a.score, b.score, atol=1e-10)
                if kind in ("binary", "nonnegative_int"):
                    self.assertIn("known nonidentifiability", a.issues)

    def test_input_guards(self):
        args, *_ = fixture(PAIRS[0], 24, 3, 3)
        for update in (dict(pi=[.2, .5, .2]), dict(batch_size=0), dict(y=args["y"]+.1),
                       dict(offset=np.zeros(25)), dict(betas=np.zeros((3, 2)))):
            with self.assertRaises(ValueError):
                vectorized_louis(**{**args, **update})
        c, *rest = args["components"]
        class CustomPoisson(type(c.family)):
            pass
        with self.assertRaises(NotImplementedError):
            vectorized_louis(**dict(args, components=[replace(c, family=CustomPoisson()), *rest]))
        with self.assertRaises(NotImplementedError):
            vectorized_louis(**dict(args, components=[replace(c, link=LINKS.create("identity")), *rest]))
        with self.assertRaises(ValueError):
            vectorized_louis(**dict(args, components=[replace(c, coef_mask=(1, 0, 1)), *rest]))

    def test_model_offset_scale_and_contrasts(self):
        args, *_ = fixture(PAIRS[1], 200, 3, 1)
        x = args["X"]
        x[:, 1] = 10*x[:, 1]+20
        off = np.sin(np.arange(len(x)))
        y = args["y"]+off
        m = MixtureGLM(args["components"]).fit(y, x, offset=off, n_starts=1, seed=1,
                                             stationarity_tol=1e-6, joint_polish=True)
        with self.assertRaisesRegex(ValueError, "offset"):
            joint_information_from_model(model=m, y=y, X=x)
        with self.assertRaisesRegex(ValueError, "likelihood"):
            joint_information_from_model(model=m, y=y+1, X=x, offset=off)
        r = joint_information_from_model(model=m, y=y, X=x, offset=off)
        b = np.linalg.lstsq(x, y-off, rcond=None)[0]
        v = np.mean((y-off-x@b)**2) * np.linalg.inv(x.T@x)
        np.testing.assert_allclose(r.theta_hat[:3], b, atol=1e-6)
        np.testing.assert_allclose(r.cov[:3, :3], v, atol=1e-7)
        np.testing.assert_allclose(r.info@r.cov, np.eye(4), atol=1e-10)
        test = linear_wald(r, {"beta[0][1]": 1})
        self.assertAlmostEqual(test.pvalue, 2*stats.norm.sf(abs(b[1])/np.sqrt(v[1, 1])), places=5)
        c = np.eye(4)[:2]
        test = linear_wald(r, c)
        self.assertEqual(test.df, 2)
        self.assertAlmostEqual(test.statistic, b[:2] @ np.linalg.solve(v[:2, :2], b[:2]), places=5)
        scaled = linear_wald(r, c * np.array([[1e-9], [1e9]]))
        self.assertAlmostEqual(scaled.pvalue, test.pvalue)
        g = nonlinear_wald(r, lambda t: np.exp(t[1]), lambda t: np.exp(t[1])*c[1], 1.)
        self.assertAlmostEqual(g.se[0], np.exp(b[1])*np.sqrt(v[1, 1]), places=6)
        for contrast in (np.zeros(4), [1, 2], [c[0], c[0]], {"unknown": 1}, c*np.nan):
            with self.assertRaises(ValueError):
                linear_wald(r, contrast)
        for invalid in (replace(r, issues=("not stationary",)), replace(r, cov=None),
                        replace(r, restrictions=("beta_order_alias",))):
            with self.assertRaises(ValueError):
                linear_wald(invalid, c)

    def test_mixture_cross_covariance(self):
        args, *_ = fixture(PAIRS[1], 2000, 3, 2)
        m = MixtureGLM(args["components"]).fit(args["y"], args["X"], seed=101, n_starts=2,
                                             joint_polish=True, stationarity_tol=1e-6)
        r = joint_information_from_model(model=m, y=args["y"], X=args["X"])
        test = linear_wald(r, {"beta[0][1]": 1., "beta[1][1]": -1.})
        i, j = (r.param_names.index(f"beta[{k}][1]") for k in range(2))
        self.assertGreater(abs(r.cov[i, j]), 1e-9)
        self.assertAlmostEqual(test.se[0]**2, r.cov[i, i]+r.cov[j, j]-2*r.cov[i, j])
