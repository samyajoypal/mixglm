import unittest
from dataclasses import FrozenInstanceError
from itertools import combinations_with_replacement

import numpy as np

from mixglm.families.base import FamilyParams
from mixglm.families.bernoulli import BernoulliFamily
from mixglm.families.beta import BetaFamily
from mixglm.families.exponential import ExponentialFamily
from mixglm.families.gamma import GammaFamily
from mixglm.families.gaussian import GaussianFamily
from mixglm.families.geometric import GeometricFamily
from mixglm.families.negative_binomial import NegativeBinomial2Family
from mixglm.families.poisson import PoissonFamily
from mixglm.families.skew_normal import SkewNormalFamily
from mixglm.families.zinb import ZINB2Family
from mixglm.families.zip import ZIPoissonFamily
from mixglm.identifiability import RULE_VERSION, audit_family_tuple


class FamilyTupleAuditTests(unittest.TestCase):
    def test_unflagged_tuples_are_unverified_not_certified(self):
        for names in (("poisson",), ("gaussian", "gaussian"),
                      ("poisson", "nb2"), ("custom_family",)):
            with self.subTest(names=names):
                audit = audit_family_tuple(names)
                self.assertEqual(audit.status, "unverified")
                self.assertFalse(audit.structurally_risky)
                self.assertEqual(audit.issues, ())

    def test_single_inflated_family_has_no_intrinsic_failure_flag(self):
        for name in ("zip", "zinb"):
            with self.subTest(name=name):
                audit = audit_family_tuple((name,))
                self.assertEqual(audit.status, "unverified")
                self.assertEqual(audit.issues, ())

    def test_exact_base_inflated_pairs_in_both_orders(self):
        for names, code in (
            (("poisson", "zip"), "poisson_zip_role_exchange"),
            (("nb2", "zinb"), "nb2_zinb_role_exchange"),
        ):
            for ordered in (names, names[::-1]):
                with self.subTest(names=ordered):
                    audit = audit_family_tuple(ordered)
                    self.assertEqual(audit.status, "known_nonidentifiable")
                    self.assertTrue(audit.structurally_risky)
                    self.assertEqual(len(audit.issues), 1)
                    self.assertEqual(audit.issues[0].code, code)
                    self.assertEqual(audit.issues[0].component_indices, (0, 1))
                    self.assertIn("every x", audit.issues[0].description)

    def test_one_inflated_with_other_base_does_not_inherit_exact_verdict(self):
        for names in (("poisson", "zinb"), ("nb2", "zip"),
                      ("geometric", "zinb"), ("gamma", "zip"),
                      ("zip", "poisson_like")):
            with self.subTest(names=names):
                audit = audit_family_tuple(names)
                self.assertEqual(audit.status, "needs_restrictions")
                self.assertTrue(audit.structurally_risky)
                self.assertEqual(len(audit.issues), 1)
                self.assertEqual(audit.issues[0].code, "zero_inflated_mixture")
                self.assertIn("not proof", audit.issues[0].description)

    def test_every_multi_component_inflated_tuple_is_flagged(self):
        families = ("poisson", "nb2", "zip", "zinb", "geometric", "gaussian")
        for size in (2, 3):
            for names in combinations_with_replacement(families, size):
                if "zip" in names or "zinb" in names:
                    with self.subTest(names=names):
                        self.assertTrue(audit_family_tuple(names).structurally_risky)

    def test_two_inflated_components_have_continuous_reallocation(self):
        for names in (("zip", "zip"), ("zip", "zinb"), ("zinb", "zinb"),
                      ("zip", "zinb", "zip")):
            with self.subTest(names=names):
                audit = audit_family_tuple(names)
                self.assertEqual(audit.status, "known_nonidentifiable")
                self.assertEqual(len(audit.issues), 1)
                self.assertEqual(audit.issues[0].code, "zero_mass_reallocation")
                self.assertEqual(audit.issues[0].component_indices,
                                 tuple(range(len(names))))

    def test_alias_submodels_are_qualified_warnings_in_both_orders(self):
        pairs = (
            (("gamma", "exponential"), "gamma_exponential_overlap", "log_shape=0"),
            (("nb2", "geometric"), "nb2_geometric_overlap", "log_alpha=0"),
            (("gaussian", "skew_normal"), "gaussian_skew_normal_overlap", "shape=0"),
        )
        for names, code, condition in pairs:
            for ordered in (names, names[::-1]):
                with self.subTest(names=ordered):
                    audit = audit_family_tuple(ordered)
                    self.assertEqual(audit.status, "needs_restrictions")
                    self.assertEqual(len(audit.issues), 1)
                    self.assertEqual(audit.issues[0].code, code)
                    self.assertIn(condition, audit.issues[0].description)
                    self.assertIn("submodel", audit.issues[0].description)

    def test_alias_families_alone_do_not_trigger_pair_rules(self):
        for name in ("gamma", "exponential", "nb2", "geometric",
                     "gaussian", "skew_normal", "bernoulli"):
            with self.subTest(name=name):
                self.assertEqual(audit_family_tuple((name,)).status, "unverified")

    def test_repeated_bernoulli_needs_design_conditions(self):
        audit = audit_family_tuple(("bernoulli", "poisson", "bernoulli"))
        self.assertEqual(audit.status, "known_nonidentifiable")
        self.assertEqual(audit.issues[0].code, "repeated_bernoulli")
        self.assertEqual(audit.issues[0].component_indices, (0, 2))
        self.assertIn("Intercept-only", audit.issues[0].description)
        self.assertIn("particular design", audit.issues[0].description)

    def test_all_findings_and_original_indices_survive_in_larger_tuple(self):
        names = ("zip", "gamma", "poisson", "exponential", "zinb",
                 "bernoulli", "bernoulli", "nb2")
        audit = audit_family_tuple(names)
        self.assertEqual(audit.family_names, names)
        self.assertEqual(audit.status, "known_nonidentifiable")
        findings = {issue.code: issue.component_indices for issue in audit.issues}
        self.assertEqual(findings, {
            "zero_mass_reallocation": (0, 4),
            "poisson_zip_role_exchange": (0, 2),
            "gamma_exponential_overlap": (1, 3),
            "nb2_zinb_role_exchange": (4, 7),
            "repeated_bernoulli": (5, 6),
        })

    def test_case_whitespace_and_documented_name_shorthands(self):
        audit = audit_family_tuple([" P ", "ZIP", "SkewNormal", "ZINB2"])
        self.assertEqual(audit.family_names, ("poisson", "zip", "skew_normal", "zinb"))
        self.assertEqual(audit.status, "known_nonidentifiable")

    def test_invalid_inputs_are_rejected(self):
        for names in ("poisson", b"zip", ("poisson", None), (1,),
                      (PoissonFamily(),)):
            with self.subTest(names=names), self.assertRaises(TypeError):
                audit_family_tuple(names)
        for names in ((), [], ("",), ("  ",)):
            with self.subTest(names=names), self.assertRaises(ValueError):
                audit_family_tuple(names)

    def test_result_is_versioned_deterministic_and_immutable(self):
        names = ["poisson", "zip"]
        audit = audit_family_tuple(names)
        self.assertEqual(RULE_VERSION, "1.2")
        self.assertEqual(audit.rule_version, RULE_VERSION)
        self.assertEqual(audit, audit_family_tuple(names))
        names[0] = "gamma"
        self.assertEqual(audit.family_names, ("poisson", "zip"))
        with self.assertRaises(FrozenInstanceError):
            audit.rule_version = "changed"
        with self.assertRaises(FrozenInstanceError):
            audit.issues[0].description = "changed"


class ExactFamilyIdentityTests(unittest.TestCase):
    def setUp(self):
        # Each changing covariate gets zero and positive responses, not just a
        # single observed response or a comparison of conditional means.
        x = np.repeat(np.array([-2.0, -1.0, -0.2, 0.5, 1.4, 2.3]), 61)
        self.y = np.tile(np.arange(61), 6)
        self.X = np.column_stack((np.ones_like(x), x))
        self.mu1 = np.exp(self.X @ np.array([0.25, 0.45]))
        self.mu2 = np.exp(self.X @ np.array([1.1, -0.3]))

    @staticmethod
    def density(family, y, mu, extra):
        return np.exp(family.logpdf_or_logpmf(y, FamilyParams(mu=mu, extra=extra)))

    @staticmethod
    def inflated_extra(theta, extra):
        return dict(extra, logit_theta=float(np.log(theta / (1.0 - theta))))

    def assert_role_exchange(self, base, inflated, extra1, extra2):
        a, b, theta = 0.35, 0.65, 0.4
        new_a = b * (1.0 - theta)
        new_b = a + b * theta
        new_theta = b * theta / new_b
        self.assertAlmostEqual(new_a + new_b, a + b)
        self.assertTrue(0.0 < new_theta < 1.0)
        self.assertNotAlmostEqual(theta, new_theta)
        self.assertFalse(np.allclose([a, b], [new_a, new_b]))
        self.assertFalse(np.allclose([b, a], [new_a, new_b]))
        self.assertGreater(np.ptp(self.mu1), 1.0)
        self.assertGreater(np.ptp(self.mu2), 1.0)

        old_base = self.density(base, self.y, self.mu1, extra1)
        old_inflated = self.density(
            inflated, self.y, self.mu2, self.inflated_extra(theta, extra2))
        new_base = self.density(base, self.y, self.mu2, extra2)
        new_inflated = self.density(
            inflated, self.y, self.mu1, self.inflated_extra(new_theta, extra1))
        old = a * old_base + b * old_inflated
        new = new_a * new_base + new_b * new_inflated

        self.assertGreater(np.max(np.abs(old_base - new_base)), 0.01)
        self.assertGreater(np.max(np.abs(old_inflated - new_inflated)), 0.01)
        for mask in (self.y == 0, self.y > 0):
            np.testing.assert_allclose(old[mask], new[mask], rtol=2e-13, atol=1e-15)

        # The exact pair also survives with a positive-weight spectator.
        spectator = self.density(PoissonFamily(), self.y, 1.3 * self.mu1, {})
        np.testing.assert_allclose(
            0.7 * old + 0.3 * spectator, 0.7 * new + 0.3 * spectator,
            rtol=2e-13, atol=1e-15)

    def test_poisson_zip_exact_role_exchange_with_changing_x(self):
        self.assert_role_exchange(PoissonFamily(), ZIPoissonFamily(), {}, {})

    def test_nb2_zinb_exact_role_exchange_with_distinct_dispersions(self):
        self.assert_role_exchange(
            NegativeBinomial2Family(), ZINB2Family(),
            {"log_alpha": float(np.log(0.35))},
            {"log_alpha": float(np.log(1.6))})

    def test_two_inflated_components_continuously_reallocate_zero_mass(self):
        pairs = (
            (ZIPoissonFamily(), ZIPoissonFamily(), {}, {}),
            (ZIPoissonFamily(), ZINB2Family(), {}, {"log_alpha": np.log(1.6)}),
            (ZINB2Family(), ZINB2Family(),
             {"log_alpha": np.log(0.35)}, {"log_alpha": np.log(1.6)}),
        )
        pi = np.array([0.45, 0.55])
        theta = np.array([0.3, 0.5])
        effective = pi * (1.0 - theta)
        for family1, family2, extra1, extra2 in pairs:
            original = (
                pi[0] * self.density(family1, self.y, self.mu1,
                                     self.inflated_extra(theta[0], extra1))
                + pi[1] * self.density(family2, self.y, self.mu2,
                                       self.inflated_extra(theta[1], extra2)))
            for shift in (-0.10, -0.04, 0.06, 0.18, 0.24):
                with self.subTest(pair=(family1.name, family2.name), shift=shift):
                    moved_pi = pi + np.array([shift, -shift])
                    moved_theta = 1.0 - effective / moved_pi
                    self.assertTrue(np.all(moved_pi > 0))
                    self.assertTrue(np.all((moved_theta > 0) & (moved_theta < 1)))
                    self.assertFalse(np.allclose(theta, moved_theta))
                    self.assertFalse(np.allclose(pi[::-1], moved_pi))
                    self.assertAlmostEqual(moved_pi.sum(), pi.sum())
                    self.assertAlmostEqual(moved_pi @ moved_theta, pi @ theta)
                    np.testing.assert_allclose(moved_pi * (1 - moved_theta), effective)
                    moved = (
                        moved_pi[0] * self.density(
                            family1, self.y, self.mu1,
                            self.inflated_extra(moved_theta[0], extra1))
                        + moved_pi[1] * self.density(
                            family2, self.y, self.mu2,
                            self.inflated_extra(moved_theta[1], extra2)))
                    np.testing.assert_allclose(original, moved, rtol=2e-13, atol=1e-15)

    def test_single_inflated_component_cannot_use_weight_reallocation(self):
        for family, extra in ((ZIPoissonFamily(), {}),
                              (ZINB2Family(), {"log_alpha": np.log(0.7)})):
            with self.subTest(family=family.name):
                before = self.density(family, self.y, self.mu1,
                                      self.inflated_extra(0.2, extra))
                after = self.density(family, self.y, self.mu1,
                                     self.inflated_extra(0.4, extra))
                self.assertGreater(np.max(np.abs(before - after)), 0.01)
                # With pi fixed to one, fixing pi*(1-theta) also fixes theta.
                self.assertAlmostEqual(1.0 - (1.0 * (1.0 - 0.2)) / 1.0, 0.2)

    def test_role_exchange_does_not_extend_to_different_base_families(self):
        pairs = (
            (PoissonFamily(), ZINB2Family(), {}, {"log_alpha": np.log(0.7)}),
            (NegativeBinomial2Family(), ZIPoissonFamily(),
             {"log_alpha": np.log(0.7)}, {}),
        )
        a, b, theta = 0.35, 0.65, 0.4
        new_a, new_b = b * (1 - theta), a + b * theta
        new_theta = b * theta / new_b
        for base, inflated, extra1, extra2 in pairs:
            with self.subTest(pair=(base.name, inflated.name)):
                before = (
                    a * self.density(base, self.y, self.mu1, extra1)
                    + b * self.density(inflated, self.y, self.mu2,
                                       self.inflated_extra(theta, extra2)))
                after = (
                    new_a * self.density(base, self.y, self.mu2, extra1)
                    + new_b * self.density(inflated, self.y, self.mu1,
                                           self.inflated_extra(new_theta, extra2)))
                self.assertGreater(np.max(np.abs(before - after)), 0.01)

    def test_exact_overlapping_subfamilies_allow_weight_splitting(self):
        cases = (
            (GammaFamily(), ExponentialFamily(), {"log_shape": 0.0}, {},
             np.linspace(0.1, 12.0, self.y.size), self.mu1),
            (NegativeBinomial2Family(), GeometricFamily(), {"log_alpha": 0.0}, {},
             self.y, self.mu1),
            (GaussianFamily(), SkewNormalFamily(), {"log_sigma2": np.log(2.25)},
             {"log_scale": np.log(1.5), "shape": 0.0},
             np.linspace(-4.0, 7.0, self.y.size), self.X @ np.array([0.2, 0.6])),
        )
        for family1, family2, extra1, extra2, y, mu in cases:
            with self.subTest(pair=(family1.name, family2.name)):
                first = self.density(family1, y, mu, extra1)
                second = self.density(family2, y, mu, extra2)
                np.testing.assert_allclose(first, second, rtol=2e-13, atol=1e-15)
                np.testing.assert_allclose(
                    0.3 * first + 0.7 * second, 0.6 * first + 0.4 * second,
                    rtol=2e-13, atol=1e-15)

    def test_repeated_bernoulli_intercept_only_counterexample(self):
        family = BernoulliFamily()
        y = np.array([0, 1])

        def mixture(p1, p2):
            return (0.4 * self.density(family, y, np.full(2, p1), {})
                    + 0.6 * self.density(family, y, np.full(2, p2), {}))

        np.testing.assert_allclose(mixture(0.2, 0.7), mixture(0.35, 0.6),
                                   rtol=2e-13, atol=1e-15)

    def test_overlaps_do_not_assert_equality_away_from_alias_conditions(self):
        cases = (
            (GammaFamily(), ExponentialFamily(), {"log_shape": np.log(2.0)}, {},
             np.linspace(0.1, 12.0, self.y.size)),
            (NegativeBinomial2Family(), GeometricFamily(),
             {"log_alpha": np.log(0.35)}, {}, self.y),
            (GaussianFamily(), SkewNormalFamily(), {"log_sigma2": np.log(2.25)},
             {"log_scale": np.log(1.5), "shape": 2.0},
             np.linspace(-4.0, 7.0, self.y.size)),
        )
        for family1, family2, extra1, extra2, y in cases:
            with self.subTest(pair=(family1.name, family2.name)):
                first = self.density(family1, y, self.mu1, extra1)
                second = self.density(family2, y, self.mu1, extra2)
                self.assertGreater(np.max(np.abs(first - second)), 0.01)

    def test_opposite_logistic_regressions_with_full_rank_design(self):
        y = np.tile([0, 1], 50)
        X = np.column_stack((np.ones(100), np.linspace(-3, 3, 100)))
        self.assertEqual(np.linalg.matrix_rank(X), 2)
        for beta in (np.array([0.3, 0.7]), np.array([-0.8, 1.2])):
            p = 1 / (1 + np.exp(-(X @ beta)))
            mixture = 0.5 * (
                self.density(BernoulliFamily(), y, p, {})
                + self.density(BernoulliFamily(), y, 1 - p, {}))
            np.testing.assert_allclose(mixture, 0.5, atol=1e-15)

    def test_nonzero_opposite_skew_shapes_give_same_regression_law(self):
        y = np.linspace(-5, 7, 200)
        mu = 0.4 + 0.2 * np.sin(y)
        target = self.density(GaussianFamily(), y, mu, {"log_sigma2": 0.0})
        for shape in (0.5, 3.0):
            mixture = sum(
                0.5 * self.density(SkewNormalFamily(), y, mu,
                                  {"log_scale": 0.0, "shape": sign * shape})
                for sign in (-1, 1))
            np.testing.assert_allclose(mixture, target, rtol=2e-13, atol=1e-15)
        audit = audit_family_tuple(("skew_normal", "skew_normal"))
        self.assertEqual(audit.status, "known_nonidentifiable")

    def test_beta_one_versus_two_distinct_atoms(self):
        y = np.linspace(0.01, 0.99, 150)
        family = BetaFamily()
        a, b = 2.3, 4.1

        def beta_density(alpha, beta):
            return self.density(
                family, y, np.full(y.size, alpha / (alpha + beta)),
                {"log_phi": np.log(alpha + beta)})

        mixture = (a * beta_density(a + 1, b)
                   + b * beta_density(a, b + 1)) / (a + b)
        np.testing.assert_allclose(mixture, beta_density(a, b),
                                   rtol=2e-13, atol=1e-15)
        audit = audit_family_tuple(("beta", "beta"))
        self.assertEqual(audit.status, "needs_restrictions")
        self.assertEqual(audit.issues[0].code, "beta_order_alias")


if __name__ == "__main__":
    unittest.main()
