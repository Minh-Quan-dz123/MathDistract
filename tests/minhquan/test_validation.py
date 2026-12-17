import tempfile
import unittest
from pathlib import Path

from math_distractors.answers import answers_equal
from math_distractors.validation import (
    REASON_CONTRACT_VERSION,
    REASON_CORRECT_ANSWER,
    REASON_DUPLICATE_ANSWER,
    REASON_INAPPLICABLE_ERROR,
    REASON_INCONSISTENT_STEPS,
    REASON_MISSING_FIELD,
    applicable_error_ids,
    validate_branch,
    validate_branches,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBLEM_TYPE = "GIAIPHUONGTRINHDANGAXB0"
ERROR_ID = "CHUYENVEKHONGDOIDAU"
APPLICABLE = frozenset({ERROR_ID, "SAIQUYTACDAU"})


def make_branch(**overrides):
    branch = {
        "contract_version": 1,
        "problem_type_id": PROBLEM_TYPE,
        "method_index": 0,
        "step_index": 1,
        "steps": ["2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"],
        "correct_step": "2x = 11 - 3",
        "wrong_step": "2x = 11 + 3",
        "final_answer": "7",
        "error_id": ERROR_ID,
    }
    branch.update(overrides)
    return branch


class AnswersEqualTests(unittest.TestCase):
    def test_numeric_forms_are_equal(self):
        for first, second in (
            ("45", "45.0"),
            ("45", "45,0"),
            ("45.0", "45.00"),
            ("1/2", "0.5"),
        ):
            with self.subTest(first=first, second=second):
                self.assertTrue(answers_equal(first, second))

    def test_text_answers_ignore_case(self):
        self.assertTrue(answers_equal("vô nghiệm", "Vô nghiệm"))

    def test_empty_never_equals_anything(self):
        self.assertFalse(answers_equal("", ""))
        self.assertFalse(answers_equal("", "4"))
        self.assertFalse(answers_equal("   ", "4"))


class ValidateBranchTests(unittest.TestCase):
    def check(self, branch, correct_answer="4"):
        return validate_branch(
            branch,
            correct_answer=correct_answer,
            problem_type_id=PROBLEM_TYPE,
            applicable_errors=APPLICABLE,
        )

    def test_valid_branch_passes(self):
        self.assertIsNone(self.check(make_branch()))

    def test_answer_equal_to_correct_is_rejected(self):
        self.assertEqual(
            self.check(make_branch(final_answer="4")),
            REASON_CORRECT_ANSWER,
        )
        self.assertEqual(
            self.check(make_branch(final_answer="4.0")),
            REASON_CORRECT_ANSWER,
        )

    def test_missing_fields_and_bad_types(self):
        for field in (
            "contract_version",
            "problem_type_id",
            "method_index",
            "step_index",
            "steps",
            "correct_step",
            "wrong_step",
            "final_answer",
            "error_id",
        ):
            with self.subTest(missing=field):
                branch = make_branch()
                del branch[field]
                self.assertEqual(self.check(branch), REASON_MISSING_FIELD)
        bad_cases = [
            make_branch(problem_type_id="  "),
            make_branch(steps=[]),
            make_branch(steps=["a", 2]),
            make_branch(step_index=-1),
            make_branch(step_index=True),
            make_branch(method_index="0"),
            make_branch(final_answer=""),
            make_branch(final_answer=None),
        ]
        for branch in bad_cases:
            with self.subTest(branch=branch):
                self.assertEqual(self.check(branch), REASON_MISSING_FIELD)

    def test_inconsistent_steps(self):
        self.assertEqual(
            self.check(make_branch(step_index=4)),
            REASON_INCONSISTENT_STEPS,
        )
        self.assertEqual(
            self.check(make_branch(wrong_step="2x = 11 - 3")),
            REASON_INCONSISTENT_STEPS,
        )
        # Khác khoảng trắng hai đầu vẫn khớp.
        branch = make_branch(wrong_step="  2x = 11 + 3  ")
        self.assertIsNone(self.check(branch))

    def test_wrong_contract_version(self):
        self.assertEqual(
            self.check(make_branch(contract_version=2)),
            REASON_CONTRACT_VERSION,
        )
        self.assertEqual(
            self.check(make_branch(contract_version="1")),
            REASON_CONTRACT_VERSION,
        )

    def test_inapplicable_error_or_problem_type(self):
        self.assertEqual(
            self.check(make_branch(error_id="LAMTRONSAIHANG")),
            REASON_INAPPLICABLE_ERROR,
        )
        self.assertEqual(
            self.check(make_branch(problem_type_id="DANGKHAC")),
            REASON_INAPPLICABLE_ERROR,
        )

    def test_non_mapping_is_rejected(self):
        self.assertEqual(
            validate_branch(
                "not a dict",
                correct_answer="4",
                problem_type_id=PROBLEM_TYPE,
                applicable_errors=APPLICABLE,
            ),
            REASON_MISSING_FIELD,
        )


class ValidateBranchesTests(unittest.TestCase):
    def test_valid_branches_keep_content_and_order(self):
        first = make_branch(final_answer="7")
        second = make_branch(final_answer="-7", wrong_step="2x = 11 + 3", step_index=1)
        second["steps"] = ["2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = -7"]
        result = validate_branches(
            [first, second],
            correct_answer="4",
            problem_type_id=PROBLEM_TYPE,
            applicable_errors=APPLICABLE,
        )
        self.assertEqual(result.problem_type_id, PROBLEM_TYPE)
        self.assertEqual(result.accepted, [first, second])
        self.assertIsNot(result.accepted[0], first)
        self.assertEqual(result.rejected, [])

    def test_duplicate_answers_only_keep_first(self):
        first = make_branch(final_answer="7")
        duplicate = make_branch(final_answer="7.0")
        other = make_branch(final_answer="8")
        result = validate_branches(
            [first, duplicate, other],
            correct_answer="4",
            problem_type_id=PROBLEM_TYPE,
            applicable_errors=APPLICABLE,
        )
        self.assertEqual([b["final_answer"] for b in result.accepted], ["7", "8"])
        self.assertEqual(
            result.rejected,
            [
                {
                    "final_answer": "7.0",
                    "error_id": ERROR_ID,
                    "reason": REASON_DUPLICATE_ANSWER,
                }
            ],
        )

    def test_correct_answer_is_rejected(self):
        result = validate_branches(
            [make_branch(final_answer="4")],
            correct_answer="4",
            problem_type_id=PROBLEM_TYPE,
            applicable_errors=APPLICABLE,
        )
        self.assertEqual(result.accepted, [])
        self.assertEqual(result.rejected[0]["reason"], REASON_CORRECT_ANSWER)

    def test_problem_type_inferred_from_first_valid_branch(self):
        bad = "not a dict"
        branch = make_branch()
        result = validate_branches(
            [bad, {"problem_type_id": "  "}, branch],
            correct_answer="4",
            applicable_errors=APPLICABLE,
        )
        self.assertEqual(result.problem_type_id, PROBLEM_TYPE)
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(
            [item["reason"] for item in result.rejected],
            [REASON_MISSING_FIELD, REASON_MISSING_FIELD],
        )

    def test_empty_input(self):
        result = validate_branches([], correct_answer="4")
        self.assertEqual(result.problem_type_id, "")
        self.assertEqual(result.accepted, [])
        self.assertEqual(result.rejected, [])

    def test_bad_elements_never_raise(self):
        result = validate_branches(
            [None, 3, ["x"], {"final_answer": 5}],
            correct_answer="4",
            problem_type_id=PROBLEM_TYPE,
            applicable_errors=APPLICABLE,
        )
        self.assertEqual(result.accepted, [])
        self.assertEqual(len(result.rejected), 4)
        for item in result.rejected:
            self.assertEqual(set(item), {"final_answer", "error_id", "reason"})
            self.assertEqual(item["reason"], REASON_MISSING_FIELD)
            self.assertIsInstance(item["final_answer"], str)
            self.assertIsInstance(item["error_id"], str)

    def test_missing_catalog_returns_empty_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            labels = root / "data" / "labels"
            labels.mkdir(parents=True)
            (labels / "errors_labels.json").write_text(
                '[{"error_id": "E1", "applicable_problem_type_ids": ["P1"]}]',
                encoding="utf-8",
            )
            self.assertEqual(applicable_error_ids("P1", root=root), frozenset({"E1"}))
            self.assertEqual(applicable_error_ids("P9", root=root), frozenset())

    def test_real_catalog(self):
        ids = applicable_error_ids(PROBLEM_TYPE, root=REPO_ROOT)
        self.assertIn(ERROR_ID, ids)
        self.assertNotIn("LAMTRONSAIHANG", ids)


if __name__ == "__main__":
    unittest.main()
