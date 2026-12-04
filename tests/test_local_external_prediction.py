import importlib.util
import unittest

from reproduction.external_prediction_model import ap_ladder, average_precision, fit_logistic, probability
from reproduction.external_prediction import label_stable, signatures


class ExternalPredictionTests(unittest.TestCase):
    def test_average_precision_ties_and_cluster_weights(self):
        rows = [
            {"family": "f", "label": 1, "predictions": {"m": 0.5}},
            {"family": "g", "label": 0, "predictions": {"m": 0.5}},
            {"family": "g", "label": 1, "predictions": {"m": 0.3}},
        ]
        ladder = ap_ladder(rows, "m")
        self.assertAlmostEqual(average_precision(ladder, {"f": 1, "g": 1}), (0.5 + 2 / 3) / 2)
        self.assertEqual(average_precision(ladder, {"g": 2}), 0.5)
        self.assertIsNone(average_precision(ladder, {}))
        reversed_ladder = ap_ladder(list(reversed(rows)), "m")
        self.assertEqual(average_precision(ladder, {"f": 1, "g": 1}),
                         average_precision(reversed_ladder, {"f": 1, "g": 1}))

    def test_reversed_pairs_and_masked_lexical_skeleton(self):
        sample = {"good": "Was the box empty?", "bad": "Were the box empty?"}
        reverse = {"good": sample["bad"], "bad": sample["good"]}
        similar = {"good": "Was the room cold?", "bad": "Were the room cold?"}
        self.assertEqual(signatures(sample)[1], signatures(reverse)[1])
        self.assertNotEqual(signatures(sample)[1], signatures(similar)[1])
        self.assertEqual(signatures(sample)[2], signatures(similar)[2])

    def test_label_stability_requires_both_layouts_for_both_margins(self):
        correct = {"margin": 0.5, "alternate_margin": 0.4}
        wrong = {"margin": -0.2, "alternate_margin": -0.1}
        self.assertTrue(label_stable(correct, wrong))
        self.assertFalse(label_stable(correct, {**wrong, "alternate_margin": 0.1}))
        self.assertFalse(label_stable({**correct, "alternate_margin": 0.0}, wrong))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
    def test_ridge_fit_can_handle_a_group_without_positives(self):
        data = [{"label": label, "features": {"m": float(i)}} for i, label in enumerate((1, 1, 0, 0))]
        model = fit_logistic(data, ("m",), 0.5)
        self.assertGreater(probability(model, data[0]), probability(model, data[3]))
        sparse_model = fit_logistic(data[2:], ("m",), 0.5 / 3.0)
        self.assertAlmostEqual(probability(sparse_model, data[3]), 0.5 / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
