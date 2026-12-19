import math
import unittest
from decimal import Decimal, localcontext

import numpy as np
from scipy import stats

from mixglm.families._count_numerics import (
    nb2_logpmf, nb2_loglink_derivatives, poisson_logpmf,
)
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.zip import ZIPoissonFamily
from mixglm.families.zinb import ZINB2Family
from mixglm.families.poisson import PoissonFamily
from mixglm.inference.analytic_blocks import component_derivatives
from mixglm.inference.analytic_blocks import _nb2_core, _zip, _zinb
from mixglm.links.log import LogLink


def decimal_reference(y, mu, alpha):
    with localcontext() as ctx:
        ctx.prec = 90
        m, a, d = Decimal(str(mu)), Decimal(str(alpha)), Decimal
        x = a * m
        q = x / (1 + x)
        v = 1 / (1 + x)
        L = (1 + x).ln()
        A = sum(((1 + a * j).ln() for j in range(y)), d(0))
        B = sum((a * j / (1 + a * j) for j in range(y)), d(0))
        C = sum((a * j / (1 + a * j) ** 2 for j in range(y)), d(0))
        ll = A - d(math.factorial(y)).ln() + y * m.ln() - (y + 1 / a) * L
        se = (y - m) * v
        return tuple(float(z) for z in (
            ll, se, -m * (1 + a * y) * v * v,
            B + (L - q) / a - y * q,
            C + (q * q - L + q) / a - y * q * v, -se * q,
        ))


class StableCountTests(unittest.TestCase):
    def test_decimal_likelihood_and_all_nb2_derivatives(self):
        for y in (0, 1, 2, 17, 106):
            for mu in (1e-20, .1, 3., 200.):
                for alpha in (1e-12, 1e-8, .001, .2, 5., 1e6):
                    with self.subTest(y=y, mu=mu, alpha=alpha):
                        expected = decimal_reference(y, mu, alpha)
                        actual = (nb2_logpmf(y, mu, alpha), *nb2_loglink_derivatives(y, mu, alpha))
                        np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=2e-10)

    def test_ordinary_range_matches_scipy(self):
        y = np.arange(101)
        for alpha in (.01, .2, 1., 5.):
            np.testing.assert_allclose(
                nb2_logpmf(y, 3.2, alpha),
                stats.nbinom.logpmf(y, 1 / alpha, 1 / (1 + alpha * 3.2)),
                atol=3e-12, rtol=1e-12,
            )

    def test_poisson_limit(self):
        y = np.arange(20)
        np.testing.assert_allclose(nb2_logpmf(y, 3., 1e-12), poisson_logpmf(y, 3.), atol=2e-10)

    def test_no_mean_floor_and_direct_eta_blocks(self):
        for family, extra in (
            (PoissonFamily(), {}),
            (NegativeBinomial2Family(), {"log_alpha": math.log(1e-12)}),
            (ZIPoissonFamily(), {"logit_theta": -.8}),
            (ZINB2Family(), {"log_alpha": math.log(1e-12), "logit_theta": -.8}),
        ):
            for eta in (-690., -80., -30., 2.):
                block = component_derivatives(y=1., eta=eta, family=family, link=LogLink(), extra=extra)
                h = 1e-4
                fn = lambda e: float(family.loglik_component(np.array([1.]), np.exp([e]), extra)[0])
                self.assertAlmostEqual(block.score_eta, (fn(eta + h) - fn(eta - h)) / (2 * h), places=7)
                self.assertTrue(np.isfinite(block.hess_eta_eta))
                self.assertTrue(np.all(np.isfinite(block.hess_extra_extra)))

    def test_extreme_inflation_is_not_clipped(self):
        for family, extra in ((ZIPoissonFamily(), {}), (ZINB2Family(), {"log_alpha": 0.})):
            extra = dict(extra, logit_theta=100.)
            ll = family.loglik_component(np.array([0., 1.]), np.array([2., 2.]), extra)
            self.assertLess(ll[1], -100.)
            self.assertAlmostEqual(ll[0], 0.)
            self.assertLess(family.mean_from_mu(np.array([2.]), extra)[0], 1e-40)

    def test_broadcast_and_invalid_domains(self):
        self.assertEqual(nb2_logpmf(np.array([[0], [1]]), np.array([.1, 1., 3.]), .2).shape, (2, 3))
        for y, mu, a in ((.5, 1, 1), (-1, 1, 1), (0, 0, 1), (0, 1, 0)):
            with self.assertRaises(ValueError):
                nb2_logpmf(y, mu, a)

    def test_large_count_tail_and_geometric_identity(self):
        y = np.array([65535., 65536., 65537., 1000000.])
        expected = -np.log1p(y) - y * np.log1p(1 / y)
        np.testing.assert_allclose(nb2_logpmf(y, y, 1.), expected, atol=5e-8, rtol=0)
        for alpha in (1e-12, .01, 4.):
            blocks = nb2_loglink_derivatives(y, y, alpha)
            self.assertTrue(np.all(np.isfinite(blocks)))
            np.testing.assert_array_equal(blocks[0], np.zeros_like(y))

    def test_no_overflow_outside_fitting_box(self):
        actual = (nb2_logpmf(3, 1., 1e308), *nb2_loglink_derivatives(3, 1., 1e308))
        self.assertTrue(np.all(np.isfinite(actual)))
        self.assertLess(actual[0], 0)

    def test_small_mean_mu_coordinate_curvature(self):
        self.assertAlmostEqual(_nb2_core(0, 1e-30, math.log(.4))[1], .4)
        self.assertAlmostEqual(_zip(0, 1e-30, {"logit_theta": 0.}).hess_mu_mu, .25)
        self.assertAlmostEqual(_zip(0, 1e-200, {"logit_theta": 0.}).hess_mu_mu, .25)
        self.assertAlmostEqual(_zinb(0, 1e-30, {"log_alpha": math.log(.4), "logit_theta": 0.}).hess_mu_mu, .45)


if __name__ == "__main__":
    unittest.main()
