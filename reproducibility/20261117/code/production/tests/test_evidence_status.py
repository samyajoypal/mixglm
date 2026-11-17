import unittest

import pandas as pd

from experiments.paper_figures.freeze_csda_results import inference_evidence_tables


class EvidenceStatusTests(unittest.TestCase):
    def test_withdrawn_rows_cannot_reenter_retained_table(self):
        legacy = pd.DataFrame({"example_id": [1, 4, 1],
                               "method": ["louis", "louis", "numeric"],
                               "Coverage": [.95, .95, .95]})
        original = legacy.copy(deep=True)
        gamma = pd.DataFrame({"example_id": [2], "Coverage": [.94], "Mean_Abs_Bias": [.04]})
        retained, withdrawn = inference_evidence_tables(legacy, gamma)
        self.assertEqual(retained["example_id"].tolist(), [2])
        self.assertEqual(withdrawn["example_id"].tolist(), [1, 4])
        self.assertTrue(withdrawn["evidence_status"].eq("withdrawn").all())
        self.assertTrue(withdrawn["withdrawal_reason"].str.len().gt(0).all())
        pd.testing.assert_frame_equal(original, legacy)
        self.assertNotIn("evidence_status", gamma)
        self.assertEqual(retained["MAE"].tolist(), [.04])
        self.assertIn("ten regression", retained["summary_coordinates"].iloc[0])

    def test_unexpected_retained_source_fails_closed(self):
        legacy = pd.DataFrame({"example_id": [], "method": []})
        for ids in ([], [1], [2, 4]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                inference_evidence_tables(legacy, pd.DataFrame({"example_id": ids}))
