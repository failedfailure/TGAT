import unittest

from reproduction.local_intervention_paths import TokenPath, local_paths, matched_control, validate_span


class InterventionPathTests(unittest.TestCase):
    def test_mixed_path_roundtrips_split_unicode_bytes(self):
        pieces = [b'A', b' ', b'\xc3', b'\xa9', ' é'.encode(), b'z', b' z']
        text = 'A é z'
        native = TokenPath.from_text(text, (0, 1, 2, 3, 6), pieces)
        bpe = TokenPath.from_text(text, (0, 4, 1, 5), pieces)
        paths = local_paths(text, (native, bpe), (1, 4), pieces)
        self.assertEqual(paths['A']['ids'], (0, 1, 2, 3, 6))
        self.assertEqual(paths['T'], {'ids': (0, 4, 6), 'target': (1, 2)})
        self.assertEqual(paths['O']['ids'], (0, 1, 2, 3, 1, 5))
        self.assertEqual(paths['F']['ids'], (0, 4, 1, 5))
        self.assertIsNone(local_paths(text, (native, bpe), (2, 4), pieces))
        self.assertEqual(local_paths(text, (bpe, bpe), (1, 4), pieces)['T'], paths['F'])

    def test_annotation_rejects_unicode_fragment_and_missing_preceding_space(self):
        text = 'A été.'
        site = {'lexical_span': [2, 7], 'splice_span': [1, 7], 'edit_span': [4, 5], 'target_word': 'été'}
        self.assertEqual(validate_span(text, site), (1, 7))
        with self.assertRaisesRegex(ValueError, 'splits a UTF-8 character'):
            validate_span(text, {**site, 'edit_span': [3, 5]})
        with self.assertRaisesRegex(ValueError, 'whitespace rule'):
            validate_span(text, {**site, 'splice_span': [2, 7]})

    def test_control_aligns_unchanged_context_after_different_length_targets(self):
        pair = {'good': 'The cats purr today.', 'bad': 'The cats purrs today.'}
        pieces = [b'The', b' cats', b' ', b'purr', b'purrs', b' today', b'today', b'.', b' purr', b' purrs']
        routes = {}
        for side, verb, alternate in (('good', 3, 8), ('bad', 4, 9)):
            text = pair[side]
            routes[side] = (TokenPath.from_text(text, (0, 1, 2, verb, 2, 6, 7), pieces),
                            TokenPath.from_text(text, (0, 1, alternate, 5, 7), pieces))
        control = matched_control(pair, {'good': (8, 13), 'bad': (8, 14)}, routes, pieces, 512)
        self.assertEqual(control['span'], {'good': (13, 19), 'bad': (14, 20)})
        self.assertEqual(control['paths']['good']['ids'], (0, 1, 2, 3, 5, 7))


if __name__ == '__main__':
    unittest.main()
