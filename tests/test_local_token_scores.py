import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from reproduction.downstream_local_intervention import layout_scores
from reproduction.local_token_scores import (
    ScoreNoise, TokenSequenceScore, region_totals, score_fixed_sequences, score_noise, score_token_sequences,
)
from tgat_phase1.downstream import score_sequences


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class LocalTokenScoreTests(unittest.TestCase):
    def test_tokens_and_totals_match_the_historical_protocol(self):
        import torch

        class ToyModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache):
                if use_cache:
                    raise AssertionError("Scorer should disable the KV cache")
                prior = (input_ids * attention_mask).cumsum(dim=1)
                logits = torch.nn.functional.one_hot((prior + 1) % 7, 7).float() * 3
                return SimpleNamespace(logits=logits.to(torch.bfloat16))

        model = ToyModel()
        eos = 1
        paths = [[2, 3, 4], [2], [5, 1], [2, 4, 4], [5] * 174]
        for batch_size in (1, 8):
            with self.subTest(batch_size=batch_size):
                expected = score_sequences(model, paths, eos, "cpu", batch_size)
                scores = score_token_sequences(model, paths, eos, "cpu", batch_size)
                self.assertEqual([score.total for score in scores], expected)
                for path, score in zip(paths, scores, strict=True):
                    self.assertEqual(len(score.logps), len(path))
                    self.assertAlmostEqual(math.fsum(score.logps), score.total, places=12)
                    inputs = torch.tensor([[eos, *path[:-1]]])
                    logits = model(inputs, torch.ones_like(inputs), use_cache=False).logits.float()
                    expected_logps = torch.log_softmax(logits, dim=-1)[0, torch.arange(len(path)), path]
                    torch.testing.assert_close(torch.tensor(score.logps), expected_logps)

    def test_rejects_out_of_budget_paths(self):
        for path in ([], [1] * 513):
            with self.assertRaisesRegex(ValueError, "complete-sentence scoring"):
                score_token_sequences(None, [path], 0, "cpu", 1)

    def test_fixed_batches_preserve_causal_prefix_and_pad_final_batch(self):
        import torch

        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, input_ids, attention_mask, use_cache):
                self.calls.append((input_ids.tolist(), attention_mask.tolist()))
                prior = (input_ids * attention_mask).cumsum(dim=1)
                return SimpleNamespace(logits=torch.nn.functional.one_hot((prior + 1) % 7, 7).float() * 3)

        model = RecordingModel()
        baseline = [[2, 3, 4], [4], [2, 3, 5, 6]]
        intervention = [[2, 3, 5, 6], [4], [2, 3, 4]]
        original, changed = (score_fixed_sequences(model, paths, 1, "cpu", width=5, batch_size=2)
                             for paths in (baseline, intervention))
        self.assertEqual([len(score.logps) for score in original], [3, 1, 4])
        self.assertEqual([len(score.logps) for score in changed], [4, 1, 3])
        self.assertEqual(original[1], changed[1])
        for index in (0, 2):
            self.assertEqual(original[index].logps[:2], changed[index].logps[:2])
            self.assertNotEqual(original[index].total, changed[index].total)
        self.assertEqual(len(model.calls), 4)
        for inputs, masks in model.calls:
            self.assertEqual([len(row) for row in inputs], [5, 5])
            self.assertEqual([len(row) for row in masks], [5, 5])
        self.assertEqual(model.calls[0][0][0], [1, 2, 3, 1, 1])
        self.assertEqual(model.calls[0][1][0], [1, 1, 1, 0, 0])
        for inputs, masks in model.calls[1::2]:
            self.assertEqual(inputs[0], inputs[1])
            self.assertEqual(masks[0], masks[1])

    def test_rejects_out_of_budget_fixed_batches(self):
        with self.assertRaisesRegex(ValueError, "scoring budget"):
            score_fixed_sequences(None, [[1]], 0, "cpu", width=33, batch_size=16)
        with self.assertRaisesRegex(ValueError, "fixed scoring width"):
            score_fixed_sequences(None, [[1, 2]], 0, "cpu", width=1, batch_size=1)


class ScoreDiagnosticsTests(unittest.TestCase):
    def test_singleton_layout_reuses_identical_paths_without_reordering_slots(self):
        row = {"dataset": "test", "lang": "eng_Latn", "phenomenon": "test", "id": "0",
               "paths": {"good": {"A": {"ids": [2]}, "T": {"ids": [2, 3]}},
                         "bad": {"A": {"ids": [5]}, "T": {"ids": [5]}}}}
        key = ("test", "eng_Latn", "test", "0")
        with patch("reproduction.downstream_local_intervention.score_fixed_sequences",
                   side_effect=lambda _model, paths, _eos, _device, **_layout: [tuple(path) for path in paths]) as scorer:
            result = layout_scores([row], None, 1, "cpu", width=8, batch_size=1)
        scorer.assert_called_once_with(None, [(2,), (5,), (2, 3)], 1, "cpu", width=8, batch_size=1)
        self.assertEqual(list(result), [(key, "good", "A"), (key, "bad", "A"), (key, "good", "T"), (key, "bad", "T")])
        self.assertEqual(result[key, "bad", "A"], result[key, "bad", "T"])

    def test_region_accounting_with_empty_prefix_and_suffix(self):
        score = TokenSequenceScore((-1.5, -0.5, -3.0), -5.0)
        self.assertEqual(region_totals(score, 0, 2), (0.0, -2.0, -3.0))
        self.assertEqual(region_totals(score, 1, 3), (-1.5, -3.5, 0.0))
        with self.assertRaisesRegex(ValueError, "nonempty token span"):
            region_totals(score, 1, 1)

    def test_batch_noise_is_measured_on_same_paths_and_pairs(self):
        reference = [TokenSequenceScore((-1.0, -2.0), -3.0), TokenSequenceScore((-2.0,), -2.0)]
        comparison = [TokenSequenceScore((-1.25, -2.0), -3.25), TokenSequenceScore((-1.5,), -1.5)]
        self.assertEqual(score_noise(reference, comparison), ScoreNoise(0.5, 0.5, 0.75))
        with self.assertRaisesRegex(ValueError, "complete good/bad pairs"):
            score_noise(reference, comparison[:1])


if __name__ == "__main__":
    unittest.main()
