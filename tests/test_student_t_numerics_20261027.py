"""Density precision and unchanged Student-t score checks, without fitting."""

from decimal import Decimal, localcontext
import unittest

import numpy as np
from scipy import special, stats

from mixglm.em import mstep
from mixglm.families.student_t import StudentTFamily
from mixglm.inference.analytic_blocks import component_derivatives
from mixglm.links.identity import IdentityLink
from mixglm.model.component import ComponentSpec

try:
    import mpmath
except ImportError:
    mpmath = None


PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406")
BERNOULLI = ((1, 6), (-1, 30), (1, 42), (-1, 30), (5, 66),
             (-691, 2730), (7, 6), (-3617, 510))


def decimal_reference(nu, z=0.0, sigma=1.0):
    """70-digit reference, only for nu >= 1e5 (no production approximation).

    Stirling's log-gamma remainder after these eight terms is bounded by the
    next term, less than 3e-81 at x >= 50000. The common log(2*pi)/2 cancels.
    Differentiating the same expansion provides an independent nu-score check.
    """
    with localcontext() as ctx:
        ctx.prec = 70
        nu, z, sigma = Decimal(float(nu)), Decimal(float(z)), Decimal(float(sigma))
        if nu < 100000:
            raise ValueError("reference is restricted to large degrees of freedom")

        def loggamma(x):
            return ((x - Decimal("0.5")) * x.ln() - x
                    + sum(Decimal(a) / Decimal(b * 2 * k * (2 * k - 1)) / x ** (2 * k - 1)
                          for k, (a, b) in enumerate(BERNOULLI, 1)))

        def digamma(x):
            return (x.ln() - 1 / (2 * x)
                    - sum(Decimal(a) / Decimal(b * 2 * k) / x ** (2 * k)
                          for k, (a, b) in enumerate(BERNOULLI, 1)))

        a, b = nu / 2, (nu + 1) / 2
        u = z * z
        logpdf = loggamma(b) - loggamma(a) - (nu * PI).ln() / 2 - sigma.ln()
        logpdf -= (nu + 1) * (1 + u / nu).ln() / 2
        score = (digamma(b) - digamma(a)) / 2 - 1 / (2 * nu)
        score -= (1 + u / nu).ln() / 2
        score += (nu + 1) * u / (2 * nu * (nu + u))
        return float(logpdf), float((nu - 2) * score)


class StudentTNumericsTests(unittest.TestCase):
    def setUp(self):
        self.family = StudentTFamily()
        self.comp = ComponentSpec(self.family, IdentityLink())

    def parameters(self, nu, sigma=1.0):
        extra = {"log_sigma": np.log(sigma), "log_nu_m2": np.log(nu - 2)}
        sigma, nu = self.family._sigma_nu(extra)
        return extra, sigma, nu

    def test_ordinary_range_matches_original_formula(self):
        z = np.array([-20.0, -3.0, -0.5, 0.0, 1.0, 8.0])
        mu = np.linspace(-0.7, 1.0, len(z))
        for requested in (2.00000001, 2.01, 3.0, 7.5, 30.0, 100.0):
            for scale in (0.2, 1.0, 5.0):
                extra, sigma, nu = self.parameters(requested, scale)
                y = mu + sigma * z
                expected = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)
                            - 0.5 * np.log(nu * np.pi) - np.log(sigma)
                            - 0.5 * (nu + 1) * np.log1p(((y - mu) / sigma) ** 2 / nu))
                with self.subTest(nu=nu, sigma=sigma):
                    np.testing.assert_allclose(self.family.loglik_component(y, mu, extra),
                                               expected, rtol=2e-14, atol=2e-14)

    def test_full_parameter_range_matches_scipy_student_t(self):
        z = np.array([-100.0, -8.0, -1.0, 0.0, 0.5, 3.0, 100.0])
        mu = np.linspace(-2, 2, len(z))
        for requested in (2.00000001, 3.0, 30.0, 1000.0, 20000.0, 20001.0,
                          100000.0, 999999.0, 1000002.0):
            for scale in (1e-8, 0.7, 1e8):
                extra, sigma, nu = self.parameters(requested, scale)
                y = mu + sigma * z
                with self.subTest(nu=nu, sigma=sigma):
                    np.testing.assert_allclose(self.family.loglik_component(y, mu, extra),
                                               stats.t.logpdf(y, nu, loc=mu, scale=sigma),
                                               rtol=2e-14, atol=2e-14)

    def test_large_nu_normalization_matches_decimal_reference(self):
        for requested in np.r_[100001.0, np.linspace(999900.0, 1000002.0, 103)]:
            extra, sigma, nu = self.parameters(requested)
            with self.subTest(nu=nu):
                actual = self.family.loglik_component(np.zeros(1), np.zeros(1), extra)[0]
                self.assertLess(abs(actual - decimal_reference(nu)[0]), 2e-15)

    def test_large_nu_tails_and_scale_match_decimal_reference_not_normal(self):
        z = np.array([-20.0, -8.0, -2.0, -0.5, 0.0, 0.5, 1.0, 8.0, 20.0])
        for requested in (100001.0, 999999.0, 1000002.0):
            for scale in (0.3, 1.0, 2.5):
                extra, sigma, nu = self.parameters(requested, scale)
                y = sigma * z
                expected = [decimal_reference(nu, zi, sigma)[0] for zi in y / sigma]
                with self.subTest(nu=nu, sigma=sigma):
                    actual = self.family.loglik_component(y, np.zeros_like(y), extra)
                    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=2e-15)
                    self.assertGreater(abs(actual[-1] - stats.norm.logpdf(y[-1], scale=sigma)), 0.03)

    def test_local_log_nu_changes_are_smooth(self):
        h = 1e-6
        for requested in (999900.0, 999999.0, 1000000.0):
            extra, _, nu = self.parameters(requested)
            values = []
            for delta in (-h, 0.0, h):
                perturbed = dict(extra, log_nu_m2=extra["log_nu_m2"] + delta)
                values.append(self.family.loglik_component(np.zeros(1), np.zeros(1), perturbed)[0])
            with self.subTest(nu=nu):
                expected = decimal_reference(nu)[1]
                self.assertGreater(values[2], values[1])
                self.assertGreater(values[1], values[0])
                self.assertLess(abs((values[2] - values[0]) / (2 * h) - expected), 2e-9)
                self.assertLess(abs(values[2] - 2 * values[1] + values[0]), 3e-15)

    def test_large_nu_existing_analytic_scores_match_high_precision(self):
        z = np.array([-20.0, -8.0, -2.0, -0.5, 0.0, 0.5, 1.0, 8.0, 20.0])
        for requested in np.linspace(999900.0, 1000002.0, 17):
            extra, _, nu = self.parameters(requested)
            _, scores = mstep._analytic_scores(y=z, eta=np.zeros(len(z)), comp=self.comp, extra=extra)
            expected = [decimal_reference(nu, zi)[1] for zi in z]
            with self.subTest(nu=nu):
                # Existing digamma subtraction has ~1e-9 error here; no solver
                # tolerance or production derivative is changed by this test.
                np.testing.assert_allclose(scores[:, 1], expected, rtol=0, atol=2e-9)
                scalar = [component_derivatives(y=float(zi), eta=0.0, family=self.family,
                                                link=IdentityLink(), extra=extra).score_extra[1]
                          for zi in z]
                np.testing.assert_allclose(scalar, scores[:, 1], rtol=0, atol=2e-13)

    def test_weighted_objective_nu_gradient_ordinary_and_near_upper_bound(self):
        y = np.array([-8.0, -2.0, -0.1, 0.0, 0.5, 1.0, 3.0, 8.0])
        X = np.column_stack((np.ones(len(y)), np.linspace(-1, 1, len(y))))
        beta = np.array([0.1, -0.2])
        offset = np.linspace(-0.1, 0.1, len(y))
        weights = np.array([0.0, 0.2, 0.1, 0.7, 1.0, 0.0, 0.3, 0.1])
        mu = X @ beta + offset
        for requested in (3.0, 10.0, 100.0, 999900.0, 1000000.0):
            extra, _, nu = self.parameters(requested, 1.3)
            gradient = mstep._analytic_extra_gradient(X=X, y=y, weights=weights,
                comp=self.comp, beta=beta, extra=extra, offset=offset) / len(y)
            for index, name in enumerate(self.family.extra_param_names):
                h = 1e-5 if nu < 1e5 else 1e-6
                plus, minus = dict(extra), dict(extra)
                plus[name] += h
                minus[name] -= h
                fd = (self.family.component_nll(y, mu, plus, weights)
                      - self.family.component_nll(y, mu, minus, weights)) / (2 * h * len(y))
                with self.subTest(nu=nu, name=name):
                    self.assertLess(abs(fd - gradient[index]), 3e-9)

    def test_bounds_and_transforms_unchanged(self):
        bounds = self.family.bounds_extra()
        self.assertEqual(bounds, {"log_sigma": (np.log(1e-8), np.log(1e8)),
                                  "log_nu_m2": (np.log(1e-8), np.log(1e6))})
        extra = {"log_sigma": 0.4, "log_nu_m2": np.log(1e6)}
        self.assertEqual(self.family.inverse_transform_extra(self.family.transform_extra(extra)), extra)

    @unittest.skipIf(mpmath is None, "optional mpmath is not installed")
    def test_density_and_nu_score_against_mpmath(self):
        with mpmath.workdps(70):
            for requested in (2.01, 10.0, 100.0, 999999.0, 1000002.0):
                extra, sigma, nu = self.parameters(requested, 1.3)
                for z in (0.0, 0.5, 8.0):
                    y = sigma * z
                    v, s, u = mpmath.mpf(nu), mpmath.mpf(sigma), (mpmath.mpf(y) / sigma) ** 2

                    def logpdf(df):
                        return (mpmath.loggamma((df + 1) / 2) - mpmath.loggamma(df / 2)
                                - mpmath.log(df * mpmath.pi) / 2 - mpmath.log(s)
                                - (df + 1) * mpmath.log1p(u / df) / 2)

                    with self.subTest(nu=nu, z=z):
                        actual = self.family.loglik_component(np.array([y]), np.zeros(1), extra)[0]
                        self.assertLess(abs(actual - float(logpdf(v))), 4e-14)
                        _, score = mstep._analytic_scores(y=np.array([y]), eta=np.zeros(1),
                                                         comp=self.comp, extra=extra)
                        expected = float((v - 2) * mpmath.diff(logpdf, v))
                        self.assertLess(abs(score[0, 1] - expected), 2e-9)


if __name__ == "__main__":
    unittest.main()
