import unittest
from unittest.mock import patch

import numpy as np

from mixglm.em import mstep
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.gamma import GammaFamily
from mixglm.families.inverse_gaussian import InverseGaussianFamily
from mixglm.families.lognormal import LogNormalFamily
from mixglm.families.skew_normal import SkewNormalFamily
from mixglm.families.student_t import StudentTFamily
from mixglm.inference import analytic_blocks
from mixglm.links.identity import IdentityLink
from mixglm.links.log import LogLink
from mixglm.model.component import ComponentSpec
from mixglm.optim.finite_diff import finite_diff_grad


class ContinuousScoreVectorizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9824)
        self.X = np.column_stack([np.ones(31), rng.normal(size=(31, 3))])
        self.beta = np.array([0.2, -0.1, 0.15, -0.25])
        self.offset = rng.normal(scale=0.1, size=31)
        self.eta = self.X @ self.beta + self.offset
        self.real = rng.normal(size=31)
        self.positive = np.exp(0.8 * self.real)
        self.weights = rng.uniform(size=31)
        self.weights[::5] = 0.0

    def cases(self):
        return (
            (GaussianFamily(), IdentityLink(), self.real, {"log_sigma2": 0.4}),
            (StudentTFamily(), IdentityLink(), self.real,
             {"log_sigma": 0.2, "log_nu_m2": 1.3}),
            (LogNormalFamily(), IdentityLink(), self.positive, {"log_sigma": -0.3}),
            (GammaFamily(), LogLink(), self.positive, {"log_shape": 0.6}),
            (InverseGaussianFamily(), LogLink(), self.positive, {"log_lambda": 0.7}),
            (SkewNormalFamily(), IdentityLink(), self.real,
             {"log_scale": 0.2, "shape": -1.4}),
        )

    def assert_scalar_match(self, case, *, eta=None, y=None):
        family, link, default_y, extra = case
        y = default_y if y is None else np.asarray(y, dtype=float)
        eta = self.eta if eta is None else np.asarray(eta, dtype=float)
        comp = ComponentSpec(family, link)
        blocks = [analytic_blocks.component_derivatives(
            y=float(yi), eta=float(ei), family=family, link=link, extra=extra,
            method="analytic") for yi, ei in zip(y, eta)]
        expected_eta = np.array([block.score_eta for block in blocks])
        expected_extra = np.stack([block.score_extra for block in blocks])
        with patch.object(analytic_blocks, "component_derivatives",
                          side_effect=AssertionError("scalar score loop")), patch.object(
            mstep.special, "polygamma", side_effect=AssertionError("Hessian evaluation")
        ):
            for nuisance in (False, True):
                actual_eta, actual_extra = mstep._analytic_scores(
                    y=y, eta=eta, comp=comp, extra=extra, nuisance=nuisance)
                np.testing.assert_allclose(actual_eta, expected_eta, rtol=2e-13, atol=2e-13)
                np.testing.assert_allclose(actual_extra, expected_extra, rtol=2e-13, atol=2e-13)

    def test_gaussian_matches_scalar(self):
        self.assert_scalar_match(self.cases()[0])

    def test_student_t_matches_scalar(self):
        self.assert_scalar_match(self.cases()[1])

    def test_lognormal_matches_scalar(self):
        self.assert_scalar_match(self.cases()[2])

    def test_gamma_matches_scalar(self):
        self.assert_scalar_match(self.cases()[3])

    def test_inverse_gaussian_matches_scalar(self):
        self.assert_scalar_match(self.cases()[4])

    def test_skew_normal_matches_scalar_in_both_tails_and_at_zero_shape(self):
        z = np.array([-100.0, -40.0, -12.0, -1.0, 0.0, 1.0, 12.0, 40.0, 100.0])
        eta = np.linspace(-0.3, 0.4, len(z))
        for shape in (-2.0, 0.0, 2.0):
            with self.subTest(shape=shape):
                case = (SkewNormalFamily(), IdentityLink(), None,
                        {"log_scale": 0.2, "shape": shape})
                self.assert_scalar_match(case, eta=eta, y=eta + np.exp(0.2) * z)

    def test_weighted_gradients_match_scalar_aggregation_and_objective(self):
        for family, link, y, extra in self.cases():
            with self.subTest(family=family.name):
                comp = ComponentSpec(family, link)
                blocks = [analytic_blocks.component_derivatives(
                    y=float(yi), eta=float(ei), family=family, link=link, extra=extra)
                    for yi, ei in zip(y, self.eta)]
                eta_score = np.array([block.score_eta for block in blocks])
                extra_score = np.stack([block.score_extra for block in blocks])
                options = dict(X=self.X, y=y, weights=self.weights, comp=comp,
                               beta=self.beta, extra=extra, offset=self.offset)
                beta_gradient = mstep._analytic_coefficient_gradient(**options)
                extra_gradient = mstep._analytic_extra_gradient(**options)
                np.testing.assert_allclose(beta_gradient,
                    -self.X.T @ (self.weights * eta_score), rtol=2e-13, atol=2e-13)
                np.testing.assert_allclose(extra_gradient,
                    -self.weights @ extra_score, rtol=2e-13, atol=2e-13)
                beta_fd = finite_diff_grad(lambda b: family.component_nll(
                    y, link.inverse(self.X @ b + self.offset), extra, self.weights), self.beta)
                names = family.extra_param_names
                extra_fd = finite_diff_grad(lambda v: family.component_nll(
                    y, link.inverse(self.eta), dict(zip(names, v)), self.weights),
                    np.array([extra[name] for name in names]))
                np.testing.assert_allclose(beta_gradient, beta_fd, rtol=3e-6, atol=2e-7)
                np.testing.assert_allclose(extra_gradient, extra_fd, rtol=3e-6, atol=2e-7)

    def test_domain_and_exact_type_guards_are_unchanged(self):
        for family, link, y, extra in self.cases():
            with self.subTest(family=family.name):
                clipped_extra = dict(extra)
                clipped_extra[family.extra_param_names[0]] = -40.0
                with self.assertRaisesRegex(NotImplementedError, "clipped_domain"):
                    mstep._analytic_scores(y=y, eta=self.eta,
                                          comp=ComponentSpec(family, link), extra=clipped_extra)
                subclass = type("UnauditedFamily", (type(family),), {})()
                with self.assertRaisesRegex(NotImplementedError, "unsupported_derivative"):
                    mstep._analytic_scores(y=y, eta=self.eta,
                                          comp=ComponentSpec(subclass, link), extra=extra)
                wrong_link = LogLink() if type(link) is IdentityLink else IdentityLink()
                with self.assertRaisesRegex(NotImplementedError, "unsupported_derivative"):
                    mstep._analytic_scores(y=y, eta=self.eta,
                                          comp=ComponentSpec(family, wrong_link), extra=extra)

    def test_empty_and_large_batches_never_call_scalar_blocks(self):
        for family, link, y, extra in self.cases():
            for size in (0, 5875):
                with self.subTest(family=family.name, size=size), patch.object(
                    analytic_blocks, "component_derivatives",
                    side_effect=AssertionError("scalar score loop")
                ), patch.object(mstep, "finite_diff_grad", side_effect=AssertionError("FD")):
                    score, extra_score = mstep._analytic_scores(
                        y=np.resize(y, size), eta=np.resize(self.eta, size),
                        comp=ComponentSpec(family, link), extra=extra)
                    self.assertEqual(score.shape, (size,))
                    self.assertEqual(extra_score.shape, (size, len(extra)))
                    self.assertTrue(np.all(np.isfinite(score)))
                    self.assertTrue(np.all(np.isfinite(extra_score)))


if __name__ == "__main__":
    unittest.main()
