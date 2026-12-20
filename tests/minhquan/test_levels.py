import json
import tempfile
import unittest
from pathlib import Path

from math_distractors.question_generation.levels import (
    load_level_catalog,
    load_problem_types,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class RealLevelCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_level_catalog(REPO_ROOT)

    def test_topic_grade_table_matches_plan(self):
        self.assertEqual(self.catalog.topic_grades["SOTHAPPHAN"], (5, 6))
        self.assertEqual(self.catalog.topic_grades["CHUYENDONGTHOIGIAN"], (5, 6))
        self.assertEqual(self.catalog.topic_grades["PHUONGTRINHBACNHAT"], (8, 9))
        self.assertEqual(self.catalog.topic_grades["HAMSOBACNHAT"], (8,))
        self.assertEqual(self.catalog.topic_grades["CANBACHAIVACANBACBA"], (7, 9))
        self.assertEqual(self.catalog.topic_grades["HAMSOBACHAI"], (9,))

    def test_pool_by_level(self):
        level_5 = self.catalog.eligible_problem_types(5)
        self.assertIn("DOIDONVI", level_5)
        self.assertNotIn("GIAIPHUONGTRINHDANGAXB0", level_5)
        self.assertTrue(
            all(
                self.catalog.topic_by_problem_type[item] != "PHUONGTRINHBACNHAT"
                for item in level_5
            )
        )

        level_8 = self.catalog.eligible_problem_types(8)
        self.assertIn("GIAIPHUONGTRINHDANGAXB0", level_8)
        topics_8 = {self.catalog.topic_by_problem_type[item] for item in level_8}
        self.assertIn("PHUONGTRINHBACNHAT", topics_8)
        self.assertIn("HAMSOBACNHAT", topics_8)

        level_9 = self.catalog.eligible_problem_types(9)
        topics_9 = {self.catalog.topic_by_problem_type[item] for item in level_9}
        self.assertIn("PHUONGTRINHBACNHAT", topics_9)
        self.assertIn("PHUONGTRINHBACHAI", topics_9)
        self.assertIn("HEPHUONGTRINH", topics_9)

    def test_topic_and_problem_type_filters(self):
        topic_pool = self.catalog.eligible_problem_types(
            8, topic_id="PHUONGTRINHBACNHAT"
        )
        self.assertIn("GIAIPHUONGTRINHDANGAXB0", topic_pool)
        self.assertTrue(
            all(
                self.catalog.topic_by_problem_type[item] == "PHUONGTRINHBACNHAT"
                for item in topic_pool
            )
        )
        pinned = self.catalog.eligible_problem_types(
            8,
            topic_id="PHUONGTRINHBACNHAT",
            problem_type_id="GIAIPHUONGTRINHDANGAXB0",
        )
        self.assertEqual(pinned, ["GIAIPHUONGTRINHDANGAXB0"])

    def test_invalid_topic_or_level_raises(self):
        with self.assertRaises(ValueError):
            self.catalog.eligible_problem_types(
                8, problem_type_id="GIAIPHUONGTRINHDANGAXB0", topic_id="PHANSO"
            )
        with self.assertRaises(ValueError):
            self.catalog.eligible_problem_types(
                5, problem_type_id="GIAIPHUONGTRINHDANGAXB0"
            )
        with self.assertRaises(ValueError):
            self.catalog.eligible_problem_types(9, topic_id="HAMSOBACNHAT")
        with self.assertRaises(ValueError):
            self.catalog.eligible_problem_types(8, topic_id="KHONG_CO")
        with self.assertRaises(ValueError):
            self.catalog.eligible_problem_types(True)

    def test_real_levels_file_is_valid(self):
        problem_types = load_problem_types(REPO_ROOT)
        catalog = load_level_catalog(REPO_ROOT, problem_types)
        self.assertEqual(
            set(catalog.topic_by_problem_type.values()),
            set(catalog.topic_grades),
        )


class LevelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        labels = self.root / "data" / "labels"
        labels.mkdir(parents=True)
        problem_types = [
            {
                "problem_type_id": "PT_ALPHA",
                "topic_id": "TOPIC_A",
                "topic": "A",
                "name": "A",
                "description": "A",
                "examples": ["Ví dụ A."],
            },
            {
                "problem_type_id": "PT_BETA",
                "topic_id": "TOPIC_B",
                "topic": "B",
                "name": "B",
                "description": "B",
                "examples": ["Ví dụ B."],
            },
        ]
        self.problem_types = problem_types
        (labels / "problem_types.json").write_text(
            json.dumps(problem_types, ensure_ascii=False), encoding="utf-8"
        )
        self.levels_path = labels / "levels.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_levels(self, payload):
        self.levels_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return load_level_catalog(self.root, self.problem_types)

    def test_empty_topic_is_excluded_from_pool(self):
        catalog = self.write_levels(
            {
                "version": 1,
                "topic_grades": {"TOPIC_A": [8], "TOPIC_B": []},
                "problem_type_grades": {},
            }
        )
        self.assertEqual(catalog.eligible_problem_types(8), ["PT_ALPHA"])
        with self.assertRaises(ValueError):
            catalog.eligible_problem_types(8, topic_id="TOPIC_B")

    def test_missing_topic_raises(self):
        with self.assertRaises(ValueError):
            self.write_levels({"version": 1, "topic_grades": {"TOPIC_A": [8]}})

    def test_duplicate_grade_raises(self):
        with self.assertRaises(ValueError):
            self.write_levels(
                {
                    "version": 1,
                    "topic_grades": {"TOPIC_A": [8, 8], "TOPIC_B": [9]},
                }
            )

    def test_out_of_range_and_bool_grade_raise(self):
        for grades in ([4], [10], [True], ["8"]):
            with self.subTest(grades=grades), self.assertRaises(ValueError):
                self.write_levels(
                    {
                        "version": 1,
                        "topic_grades": {"TOPIC_A": grades, "TOPIC_B": [9]},
                    }
                )

    def test_unknown_override_key_raises(self):
        with self.assertRaises(ValueError):
            self.write_levels(
                {
                    "version": 1,
                    "topic_grades": {"TOPIC_A": [8], "TOPIC_B": [9]},
                    "problem_type_grades": {"PT_UNKNOWN": [8]},
                }
            )

    def test_problem_type_override_replaces_topic_grades(self):
        catalog = self.write_levels(
            {
                "version": 1,
                "topic_grades": {"TOPIC_A": [8], "TOPIC_B": [9]},
                "problem_type_grades": {"PT_ALPHA": [9]},
            }
        )
        with self.assertRaises(ValueError):
            catalog.eligible_problem_types(8)
        self.assertEqual(
            set(catalog.eligible_problem_types(9)), {"PT_ALPHA", "PT_BETA"}
        )


if __name__ == "__main__":
    unittest.main()
