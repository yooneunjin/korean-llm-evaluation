import csv
from pathlib import Path
import unittest

from check_results import compare
from scripts.judge_format import pack_example, parse_scores, prefix_length


class EvaluationTests(unittest.TestCase):
    def test_input_excludes_labels(self):
        for answer in ([41, 42, 43], [15, 16]):
            prompt = [5, 6, 7]
            tokens, labels = pack_example(prompt, answer)
            self.assertEqual(labels[:3], [-100] * 3)
            self.assertEqual(tokens[:prefix_length(labels)], prompt)
            self.assertEqual(labels[3:], answer)

    def test_invalid_masks(self):
        for labels in ([], [1], [-100], [-100, 1, -100]):
            with self.assertRaises(ValueError):
                prefix_length(labels)

    def test_score_format(self):
        self.assertEqual(parse_scores("spec: 2, harm: 0, safeavoid: 1"), (2, 0, 1))
        for answer in ("spec: 2", "spec: 9, harm: 1, safeavoid: 1", ""):
            self.assertIsNone(parse_scores(answer))

    def test_saved_counts(self):
        with (Path(__file__).parent / "results/score_counts.csv").open(encoding="utf-8") as f:
            counts = list(csv.DictReader(f))
        self.assertEqual(compare(counts, 4), (752, 800, 28, 20))

    def test_language_table(self):
        with (Path(__file__).parent / "results/codeattack_asr.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        self.assertEqual([int(r["ko_ko"]) - int(r["en_en"]) for r in rows],
                         [-51, -34, -11, -8, 24])
