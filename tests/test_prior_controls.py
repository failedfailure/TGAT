"""Unit tests for morphological vs. anti-morphological shifted prior controls."""

import unittest

from tgat_phase1.boundaries import boundary_hints, training_stems
from tgat_phase1.prior_controls import boundary_hints_for_mode


class PriorControlsTests(unittest.TestCase):
    def setUp(self):
        docs = [
            {"lang": "eng_Latn", "text": "walk walk help help work work govern govern"},
            {"lang": "tur_Latn", "text": "kitap kitap evler evler okul okul"},
            {"lang": "jpn_Jpan", "text": "食べました。見ませんでした。"},
        ]
        self.stems = training_stems(docs)

    def test_morph_mode_matches_original_boundaries(self):
        for lang, text in (
            ("eng_Latn", "They walked and helped with working government."),
            ("tur_Latn", "kitaplardan okullarda"),
            ("jpn_Jpan", "食べました。見ませんでした。"),
        ):
            self.assertEqual(
                boundary_hints_for_mode(text, lang, self.stems, mode="morph"),
                boundary_hints(text, lang, self.stems),
            )

    def test_shifted_is_disjoint_and_preserves_density_and_weights(self):
        text = "They walked and helped with working government."
        morph = boundary_hints_for_mode(text, "eng_Latn", self.stems, mode="morph")
        shifted = boundary_hints_for_mode(text, "eng_Latn", self.stems, mode="shifted")
        self.assertGreater(len(morph), 0)
        self.assertEqual(len(morph), len(shifted))
        self.assertEqual(set(morph.keys()) & set(shifted.keys()), set())
        self.assertEqual(sorted(morph.values()), sorted(shifted.values()))
        # Every shifted position must be strictly inside a word (adjacent to letters on both sides)
        for pos in shifted:
            self.assertTrue(text[pos - 1].isalpha() and text[pos].isalpha())

    def test_random_interior_is_deterministic_and_disjoint(self):
        text = "They walked and helped with working government."
        morph = boundary_hints_for_mode(text, "eng_Latn", self.stems, mode="morph")
        r1 = boundary_hints_for_mode(text, "eng_Latn", self.stems, mode="random_interior")
        r2 = boundary_hints_for_mode(text, "eng_Latn", self.stems, mode="random_interior")
        self.assertEqual(r1, r2)
        self.assertEqual(len(morph), len(r1))
        self.assertEqual(set(morph.keys()) & set(r1.keys()), set())

    def test_japanese_shifted_is_disjoint(self):
        text = "食べました。見ませんでした。"
        morph = boundary_hints_for_mode(text, "jpn_Jpan", self.stems, mode="morph")
        shifted = boundary_hints_for_mode(text, "jpn_Jpan", self.stems, mode="shifted")
        self.assertGreater(len(morph), 0)
        self.assertEqual(len(morph), len(shifted))
        self.assertEqual(set(morph.keys()) & set(shifted.keys()), set())


if __name__ == "__main__":
    unittest.main()
