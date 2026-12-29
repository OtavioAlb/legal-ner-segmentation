"""Synthetic offset diagnosis: no private documents or external model."""
import unittest
from legal_nlp.modeling.phase2_ner_offset_diagnostics import analyze_offsets, probe_positives


class AtomicOffsetTests(unittest.TestCase):
    def test_duplicate_and_overlapping_tokens_group_without_changing_raw_positions(self):
        text = "AB C"
        ids = [1, 2, 3, 4, 5, 6]
        offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
        stats, atoms = analyze_offsets(text, ids, offsets)
        self.assertEqual(stats["zero_length_tokens"], 1)
        self.assertEqual(stats["overlap_connected_tokens"], 2)
        self.assertEqual(stats["whitespace_only_tokens"], 1)
        self.assertEqual(stats["raw_tokens"], 6)
        self.assertEqual([(a.start, a.end, a.first_token, a.last_token) for a in atoms],
                         [(0, 2, 1, 3), (3, 4, 5, 5)])
        counts = probe_positives(text, atoms, [{"start": 0, "end": 4}, {"start": 1, "end": 2}],
                                 raw_token_count=6, special_token_count=2,
                                 max_length=10, stride=3, max_width=8)
        self.assertEqual(counts["feasible_with_atomic_geometry"], 1)
        self.assertEqual(counts["atomic_boundary_mismatch"], 1)

    def test_nonwhitespace_gap_not_treated_as_feasible(self):
        stats, atoms = analyze_offsets("AXB", [1, 2], [(0, 1), (2, 3)])
        self.assertEqual(stats["uncovered_nonwhitespace_characters"], 1)
        result = probe_positives("AXB", atoms, [{"start": 0, "end": 3}],
                                 raw_token_count=2, special_token_count=2,
                                 max_length=10, stride=3)
        self.assertEqual(result["uncovered_nonwhitespace_gap"], 1)

    def test_zero_length_context_kept_but_no_endpoint(self):
        stats, atoms = analyze_offsets("A B", [1, 2, 3, 4],
                                       [(0, 1), (0, 0), (1, 2), (2, 3)])
        self.assertEqual(stats["zero_length_tokens"], 1)
        self.assertEqual(atoms[1].first_token, 3)

    def test_nonempty_nonmonotonic_starts_block_document(self):
        stats, atoms = analyze_offsets("ABC", [1, 2], [(1, 2), (0, 1)])
        self.assertIsNone(atoms)
        self.assertEqual(stats["nonempty_nonmonotonic_start_tokens"], 1)

    def test_trimming_whitespace_does_not_modify_annotation(self):
        _, atoms = analyze_offsets(" A ", [1], [(0, 3)])
        self.assertEqual((atoms[0].start, atoms[0].end), (1, 2))
        original = [{"start": 0, "end": 2}, {"start": 1, "end": 2}]
        result = probe_positives(" A ", atoms, original, raw_token_count=1,
                                 special_token_count=2, max_length=10, stride=3)
        self.assertEqual(result["feasible_with_atomic_geometry"], 1)
        self.assertEqual(result["atomic_boundary_mismatch"], 1)
        self.assertEqual(original[0], {"start": 0, "end": 2})


if __name__ == "__main__":
    unittest.main()
