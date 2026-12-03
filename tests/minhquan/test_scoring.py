import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.scoring import (
    ProbabilityScorer,
    ScoredDistractor,
    StatsDataError,
    StatsUnavailableError,
    rank_distractors,
    score_and_rank_distractors,
)


TOPIC_HEADER = (
    "dataset_id",
    "problem_type_id",
    "error_id",
    "error_count",
    "wrong_attempt_count",
    "probability",
)
GENERAL_HEADER = (
    "dataset_id",
    "error_id",
    "error_count",
    "wrong_attempt_count",
    "probability",
)
TOPIC_ROWS = [
    ("D", "P1", "E_A", "3", "5", "0.600000"),
    ("D", "P1", "E_B", "2", "5", "0.400000"),
    ("D", "P2", "E_A", "2", "6", "0.333333"),
    ("D", "P2", "E_C", "4", "6", "0.666667"),
]
GENERAL_ROWS = [
    ("D", "E_A", "5", "11", "0.454545"),
    ("D", "E_B", "2", "5", "0.400000"),
    ("D", "E_C", "4", "6", "0.666667"),
]


def write_rows(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


class ProbabilityScorerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.main_data = self.root / "data" / "maindata"
        self.write_topic()
        self.write_general()

    def tearDown(self):
        self.temp_dir.cleanup()

    @property
    def topic_path(self):
        return self.main_data / "topic_error_probabilities.csv"

    @property
    def general_path(self):
        return self.main_data / "general_error_probabilities.csv"

    def write_topic(self, rows=TOPIC_ROWS, header=TOPIC_HEADER):
        write_rows(self.topic_path, header, rows)

    def write_general(self, rows=GENERAL_ROWS, header=GENERAL_HEADER):
        write_rows(self.general_path, header, rows)

    def scorer(self):
        return ProbabilityScorer(self.root)

    def test_scores_use_distinct_lookup_keys_and_csv_probability(self):
        scores = self.scorer().score("E_A", "P1", "D")
        self.assertAlmostEqual(scores.score1, 3 / 5)
        self.assertAlmostEqual(scores.score2, 5 / 11, delta=0.000001)

        other_problem_type = self.scorer().score("E_A", "P2", "D")
        self.assertAlmostEqual(other_problem_type.score1, 2 / 6, delta=0.000001)
        self.assertAlmostEqual(other_problem_type.score2, 5 / 11, delta=0.000001)

    def test_unseen_error_is_zero_only_when_stats_groups_exist(self):
        scores = self.scorer().score("E_UNSEEN", "P1", "D")
        self.assertEqual((scores.score1, scores.score2), (0.0, 0.0))

        error_not_seen_for_problem_type = self.scorer().score("E_C", "P1", "D")
        self.assertEqual(error_not_seen_for_problem_type.score1, 0.0)
        self.assertAlmostEqual(
            error_not_seen_for_problem_type.score2, 4 / 6, delta=0.000001
        )

        with self.assertRaisesRegex(StatsUnavailableError, "No topic probability stats"):
            self.scorer().score("E_A", "P_MISSING", "D")
        with self.assertRaisesRegex(StatsUnavailableError, "No topic probability stats"):
            self.scorer().score("E_A", "P1", "D_MISSING")

        self.write_general(rows=[("OTHER", "E_A", "1", "2", "0.500000")])
        with self.assertRaisesRegex(StatsUnavailableError, "No general probability stats"):
            self.scorer().score("E_A", "P1", "D")

    def test_rejects_bad_headers_counts_and_probabilities(self):
        with self.subTest("header"):
            self.write_topic(header=TOPIC_HEADER[:-1])
            with self.assertRaisesRegex(StatsDataError, "expected CSV columns"):
                self.scorer()

        with self.subTest("count greater than denominator"):
            bad_rows = [("D", "P1", "E_A", "6", "5", "1.200000")]
            self.write_topic(rows=bad_rows)
            self.write_general()
            with self.assertRaisesRegex(StatsDataError, "exceeds wrong_attempt_count"):
                self.scorer()

        with self.subTest("inconsistent probability"):
            self.write_topic(rows=[("D", "P1", "E_A", "3", "5", "0.610000")])
            self.write_general()
            with self.assertRaisesRegex(StatsDataError, "does not match"):
                self.scorer()

    def test_rejects_inconsistent_denominators_and_duplicate_rows(self):
        inconsistent = TOPIC_ROWS.copy()
        inconsistent[1] = ("D", "P1", "E_B", "2", "7", "0.285714")
        self.write_topic(rows=inconsistent)
        with self.assertRaisesRegex(StatsDataError, "inconsistent wrong_attempt_count"):
            self.scorer()

        self.write_topic(rows=TOPIC_ROWS + [TOPIC_ROWS[0]])
        with self.assertRaisesRegex(StatsDataError, "duplicate stats row"):
            self.scorer()

    def test_rejects_malformed_general_csv(self):
        self.write_general(rows=[("D", "E_A", "bad-count", "11", "0.454545")])
        with self.assertRaisesRegex(StatsDataError, "non-negative integer"):
            self.scorer()

    def test_scoring_preserves_item_identity_and_both_scores(self):
        distractor_a = {"text": "first"}
        distractor_b = {"text": "second"}
        scored = self.scorer().score_distractors(
            [("E_A", distractor_a), ("E_B", distractor_b)],
            problem_type_id="P1",
            dataset_id="D",
        )
        self.assertIs(scored[0].distractor, distractor_a)
        self.assertEqual(scored[0].error_id, "E_A")
        self.assertAlmostEqual(scored[0].score1, 3 / 5)
        self.assertAlmostEqual(scored[0].score2, 5 / 11, delta=0.000001)
        self.assertIs(scored[1].distractor, distractor_b)
        self.assertEqual(scored[1].error_id, "E_B")

    def test_rank_uses_score1_then_score2_and_keeps_stable_ties(self):
        primary_score_winner = object()
        original_first = object()
        score2_tie_winner = object()
        original_last = object()
        ranked = rank_distractors(
            [
                ScoredDistractor(original_first, "E1", 0.5, 0.2),
                ScoredDistractor(score2_tie_winner, "E2", 0.5, 0.9),
                ScoredDistractor(original_last, "E3", 0.5, 0.2),
                ScoredDistractor(primary_score_winner, "E4", 0.6, 0.0),
            ]
        )
        self.assertIs(ranked[0].distractor, primary_score_winner)
        self.assertIs(ranked[1].distractor, score2_tie_winner)
        self.assertIs(ranked[2].distractor, original_first)
        self.assertIs(ranked[3].distractor, original_last)

    def test_score_and_rank_associates_scores_with_the_correct_item(self):
        low_score = object()
        high_score = object()
        ranked = score_and_rank_distractors(
            [("E_B", low_score), ("E_A", high_score)],
            problem_type_id="P1",
            dataset_id="D",
            scorer=self.scorer(),
        )
        self.assertIs(ranked[0].distractor, high_score)
        self.assertEqual(ranked[0].error_id, "E_A")
        self.assertAlmostEqual(ranked[0].score1, 3 / 5)
        self.assertAlmostEqual(ranked[0].score2, 5 / 11, delta=0.000001)
        self.assertIs(ranked[1].distractor, low_score)


if __name__ == "__main__":
    unittest.main()
