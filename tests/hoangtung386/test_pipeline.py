import unittest

from math_distractors.call_api_and_prompt.catalog import load_error_catalog
from math_distractors.call_api_and_prompt.generate import DistractorGenerator
from math_distractors.call_api_and_prompt.pipeline import (
    generate_branches,
    question_from_payload,
)

from . import fakes

PAYLOAD = {
    "question": fakes.QUESTION,
    "solution": fakes.SOLUTION,
    "answer": fakes.ANSWER,
}


class PipelineTests(unittest.TestCase):
    def test_returns_contract_records(self):
        wrong = fakes.injection(
            "CHUYENVEKHONGDOIDAU", "2x = 11 + 3", ["2x = 14", "x = 7"], "7"
        )
        llm = fakes.FakeLLMClient([{"methods": []}, {"injections": [wrong]}])
        generator = DistractorGenerator(llm, fakes.FakeLabeler(), fakes.CATALOG)
        records = generate_branches(PAYLOAD, generator)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["contract_version"], 1)
        self.assertEqual(records[0]["steps"][1], "2x = 11 + 3")

    def test_payload_validation_and_default_dataset(self):
        self.assertEqual(question_from_payload(PAYLOAD).dataset_id, "THCS_X_GIALAP")
        with self.assertRaises(ValueError):
            question_from_payload({"question": fakes.QUESTION})

    def test_real_catalog_loads(self):
        catalog = load_error_catalog()
        generator = DistractorGenerator(
            fakes.FakeLLMClient([]), fakes.FakeLabeler(), catalog
        )
        ids = {
            error["error_id"]
            for error in generator.applicable_errors(fakes.PROBLEM_TYPE)
        }
        self.assertEqual(
            ids, {"SAIQUYTACDAU", "NHAMPHEPTOANNGUOC", "CHUYENVEKHONGDOIDAU"}
        )


if __name__ == "__main__":
    unittest.main()
