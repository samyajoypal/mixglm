import copy
import json
import unittest
from pathlib import Path

from experiments.simulations.recover_scenario_b_slopes import (
    corrected_row, possible_intercept_counts, recover_saved_row,
)


class SlopeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.row = {"example_id": 1, "active_size": 10, "selected_size": 40,
                    "tp": 10, "fp": 30, "fn": 0, "tn": 0, "mse": .01}

    def test_all_signals_selected_certifies_both_intercepts(self):
        self.assertEqual(possible_intercept_counts(self.row), [2])
        row = recover_saved_row(self.row)
        self.assertEqual(row["selected_size"], 38)
        self.assertEqual(row["tp"], 8)
        self.assertEqual(row["fdr"], 30 / 38)
        self.assertEqual(row["tpr"], 1)

    def test_small_error_certifies_intercepts_despite_missing_slope(self):
        self.row.update(fn=1, tp=9, selected_size=39, mse=.007)
        self.assertEqual(possible_intercept_counts(self.row), [2])
        self.assertEqual(recover_saved_row(self.row)["tpr"], 7 / 8)

    def test_ambiguity_is_not_silently_subtracted(self):
        self.row.update(fn=1, tp=9, selected_size=39, mse=.1)
        self.assertEqual(possible_intercept_counts(self.row), [1, 2])
        with self.assertRaises(ValueError):
            recover_saved_row(self.row)

    def test_missing_intercept_is_removed_from_false_negatives(self):
        self.row.update(fn=1, tp=9, selected_size=39)
        row = corrected_row(self.row, 1)
        self.assertEqual((row["tp"], row["fn"], row["selected_size"]), (8, 0, 38))

    def test_replay_certificate_and_tamper_detection(self):
        path = Path(__file__).resolve().parents[1] / (
            "experiments/simulations/scenario_b_replay_certificates.json")
        for certificate in json.loads(path.read_text()).values():
            recovered = recover_saved_row(certificate["original"], certificate)
            self.assertEqual(recovered["active_size"], 8)
            damaged = copy.deepcopy(certificate)
            damaged["betas_hat"][0][0] = 0
            with self.assertRaises(ValueError):
                recover_saved_row(certificate["original"], damaged)


if __name__ == "__main__":
    unittest.main()
