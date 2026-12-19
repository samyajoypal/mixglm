import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from scipy.stats import gamma, lognorm, nbinom, poisson

from experiments.revision.inference_study import pair_study as study
from experiments.revision.inference_study.bootstrap_pilot import plan as pilot_plan
from experiments.revision.inference_study.bootstrap_validation import plan as validation_plan
from experiments.revision.inference_study.fixed import generate
from experiments.revision.inference_study.pair_bootstrap import Pair, TARGET, experiment
from experiments.revision.inference_study.run import GROUPS, tasks
from mixglm.inference import vectorized_louis


def example(name, seed=9421, n=200):
    z, y, comps, scaler, _ = generate(name, n, 0, seed)
    return Pair(name, z*scaler.scale_+scaler.mean_, comps), y


class PairBootstrap(unittest.TestCase):
    def test_derivatives_and_density(self):
        for name in TARGET:
            p, y = example(name)
            objective = p.objective(y)
            point = next(p.starts(y))
            point[0] = -.45
            point[-1] = np.log1p(1.7) if p.count else -.1
            theta = p.public(point)
            f, g = objective(point)
            a, b = [p.x @ theta[s] for s in p.beta]
            if p.count:
                alpha = np.exp(theta[-1])
                l0 = poisson.logpmf(y, np.exp(a))
                l1 = nbinom.logpmf(y, 1/alpha, 1/(1+alpha*np.exp(b)))
            else:
                shape = np.exp(theta[6])
                l0 = gamma.logpdf(y, shape, scale=np.exp(a)/shape)
                l1 = lognorm.logpdf(y, np.exp(theta[-1]), scale=np.exp(b))
            expected = np.logaddexp(l0+np.log(expit(theta[0])), l1+np.log(expit(-theta[0])))
            self.assertAlmostEqual(f, -expected.mean(), places=10)
            v = vectorized_louis(X=p.x, y=y, components=p.comps,
                                 information_only=True, **p.params(theta))
            expected_gradient = -v.score/len(y)
            if p.count:
                expected_gradient[-1] *= (1+alpha)/alpha
            np.testing.assert_allclose(g, expected_gradient, atol=1e-10)
            deltas = 1e-5*p.eye
            numeric = [(objective(point+d)[0]-objective(point-d)[0])/2e-5 for d in deltas]
            np.testing.assert_allclose(g, numeric, atol=1e-7)

    def test_count_limit_and_direction(self):
        p, y = example("poisson_nb2")
        t = next(p.starts(y))
        t[-1] = p.bounds[-1][0]
        a, b = [np.exp(p.x @ t[s]) for s in p.beta]
        log0, log1 = poisson.logpmf(y, a), poisson.logpmf(y, b)
        expected = np.mean(expit(log1-log0)*((y-b)**2-y)/2)
        f, g = p.objective(y)(t)
        self.assertAlmostEqual(g[-1], -expected, places=7)
        self.assertAlmostEqual(f, -np.mean(np.logaddexp(log0, log1)-np.log(2)), places=8)

    def test_simulation_uses_estimated_parent_and_null(self):
        for name in TARGET:
            p, _ = example(name)
            np.testing.assert_allclose(p.c @ p.anchor, p.target)
            np.testing.assert_allclose(p.c @ p.tangent, 0.)
            np.testing.assert_allclose(p.tangent.T @ p.tangent, np.eye(len(p.eye)-2))
            parent = p.anchor.copy()
            parent[0] = .7
            parent[1] = .37
            parent[p.beta[1].start] = -.3
            parent[-1] = -.15
            if not p.count:
                parent[6] = 1.4
            rng = np.random.default_rng(692)
            y = np.empty(len(p.x))
            group = rng.random(len(p.x)) < expit(parent[0])
            mu = np.exp(p.x[group] @ parent[p.beta[0]])
            b = p.x[~group] @ parent[p.beta[1]]
            if p.count:
                y[group] = rng.poisson(mu)
                y[~group] = rng.poisson(rng.gamma(np.exp(.15), np.exp(b)/np.exp(.15)))
            else:
                y[group] = rng.gamma(np.exp(1.4), mu/np.exp(1.4))
                y[~group] = rng.lognormal(b, np.exp(-.15))
            np.testing.assert_allclose(p.simulate(parent, np.random.default_rng(692)), y)
            with self.assertRaises(ValueError):
                p.simulate(parent+p.eye[2], rng)

    def test_seeds_disjoint_and_balanced(self):
        seen = {t["seed"] for g in GROUPS for pilot in (True, False) for t in tasks(g, pilot)}
        for data in (pilot_plan(), validation_plan()):
            seen.update(t[k] for t in data["tasks"] for k in ("seed", "boot_seed"))
        for name in TARGET:
            for pilot in (True, False):
                plan = study.plan(name, pilot)
                rows = plan["tasks"]
                self.assertEqual(len(rows), 90 if pilot else 9000)
                self.assertEqual(plan["draws"], 99 if pilot else 499)
                self.assertEqual(len({t["id"] for t in rows}), len(rows))
                for t in rows:
                    for k in ("seed", "boot_seed"):
                        self.assertNotIn(t[k], seen)
                        seen.add(t[k])
                for i in range(plan["shards"]):
                    part = rows[i::plan["shards"]]
                    self.assertEqual(study.Counter(r["n"] for r in part),
                                     {n: 5 if pilot else 20 for n in (200, 500, 1000)})

    def test_end_to_end_and_restart(self):
        for name in TARGET:
            t = dict(id="test", dgm=name, n=200, h=4, seed=424512, boot_seed=64431)
            frozen = dict(tasks=[t], draws=3, shards=1, dgm=name, pilot=True, runtime={})
            with TemporaryDirectory() as tmp, patch("builtins.print"):
                root = Path(tmp)
                with self.assertRaises(ValueError):
                    study.report(root, frozen, "test")
                study.worker(root, frozen, "test", 0)
                with patch.object(study, "experiment", side_effect=AssertionError):
                    study.worker(root, frozen, "test", 0)
                cell = study.report(root, frozen, "test")["cells"][0]
                self.assertEqual(cell["inner"]["total"], 3)
                file = root/"part-000"/"test.json"
                row = json.loads(file.read_bytes())
                self.assertEqual(row["result"], experiment(t, 3))
                with self.assertRaises(ValueError):
                    study.check(row, t, "mismatch", 3)
                row["result"]["restricted"]["theta"][2] += .15
                with self.assertRaises(ValueError):
                    study.check(row, t, "test", 3)

    def test_boundary_and_unknown_draws(self):
        fits = [dict(lr=7, p_bounds=[.05, .052], draws=[dict(error="score")],
                     restricted_alpha="lower", reversed=False, wald=9),
                dict(lr=8, p_bounds=[.01, .01], draws=[], reversed=True,
                     unrestricted_alpha="lower"),
                dict(lr=2, p_bounds=[.2, .2], draws=[], reversed=False, wald=8),
                dict(error="score")]
        s = study.summarise(fits)
        self.assertEqual(s["paired"]["unresolved"], 1)
        self.assertEqual(s["interior"]["available"], 1)
        self.assertEqual(s["boundary"]["available"], 2)
        self.assertEqual(s["outer"]["endpoint_pairs"], 2)
        self.assertEqual(s["bootstrap"]["missing_bounds"], [.25, .75])
