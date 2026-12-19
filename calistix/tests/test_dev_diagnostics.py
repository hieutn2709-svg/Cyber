"""Guard against inflated shared-span counts and unsafe offset projections."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bert_shadow import projection
from overlap_screen import containment, summarize, matched


class OffsetTests(unittest.TestCase):
    def test_shadow_preserves_source_and_special_tokens(self):
        raw = [(0, 0), (1, 4), (0, 0)]
        result = projection("\x08abc\u200d", raw)
        self.assertEqual(result, [(0, 0), (0, 5), (0, 0)])
        self.assertEqual(raw[1], (1, 4))

    def test_inner_controls_do_not_bridge_tokens(self):
        for ch in ("\x08", "\u200d"):
            original = [(0, 1), (2, 3)]
            self.assertEqual(projection("x" + ch + "y", original), original)

    def test_no_stealing_or_ambiguous_claims(self):
        raw = [(0, 1), (1, 2), (2, 3)]
        self.assertEqual(projection("\x08b\u200d", raw), raw)
        with self.assertRaises(ValueError):
            projection("\x08b", [(1, 2), (1, 2)])


class OverlapTests(unittest.TestCase):
    def test_full_text_not_just_prefix_or_duplicate_row(self):
        p = {"text": "abçd"}
        targets = [p, {"text": "xabçe"}, {"text": "abçdabçd"}]
        self.assertEqual([span for _, _, span in containment([p], targets, 3)],
                         [(0, 4), (4, 8)])

    def test_whole_span_one_match_no_double_count(self):
        row = {"source": "s", "sent_id": 1, "entities": [(3, 5, "a"), (1, 8, "b")]}
        counts = summarize([row], {"s:1": [(0, 6), (3, 9)]})
        self.assertEqual(counts["gold_inside_single_match"], 1)

    def test_casefold_preserves_dev_character_positions(self):
        dev = {"source": "s", "sent_id": 2, "text": "x Straße\t  y!"}
        self.assertEqual(matched([{"text": "STRASSE Y!"}], [dev], 2),
                         {"s:2": [(2, len(dev["text"]))]})


if __name__ == "__main__":
    unittest.main()
