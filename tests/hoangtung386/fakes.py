"""Test doubles for the LLM client and the labeler."""

from __future__ import annotations

from dataclasses import dataclass

QUESTION = "Giải phương trình 2x + 3 = 11."
SOLUTION = ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"]
ANSWER = "4"
PROBLEM_TYPE = "GIAIPHUONGTRINHDANGAXB0"

CATALOG = [
    {
        "error_id": "CHUYENVEKHONGDOIDAU",
        "name": "Chuyển vế không đổi dấu.",
        "applicable_problem_type_ids": [PROBLEM_TYPE],
        "examples": [{"incorrect_step": "x = 2/2 + 1/2 = 3/2."}],
    },
    {
        "error_id": "SAIQUYTACDAU",
        "name": "Sai quy tắc dấu.",
        "applicable_problem_type_ids": [PROBLEM_TYPE],
        "examples": [],
    },
    {
        "error_id": "LAMTRONSAIHANG",
        "name": "Làm tròn sai hàng.",
        "applicable_problem_type_ids": ["LAMTRONSOTHAPPHAN"],
        "examples": [],
    },
]


@dataclass(frozen=True)
class Match:
    label_id: str
    similarity: float


class FakeLLMClient:
    """Return queued JSON responses and record every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete_json(self, system, user, *, temperature):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        if not self.responses:
            return {"injections": []}
        response = self.responses.pop(0)
        return response(user) if callable(response) else response


class FakeLabeler:
    """Return the first catalog error ID found in the text, or ``override``."""

    def __init__(self, problem_type=PROBLEM_TYPE, override=None):
        self.problem_type_id = problem_type
        self.override = override
        self.error_calls = []

    def problem_type(self, question):
        return Match(self.problem_type_id, 0.9)

    def error(self, incorrect_step, *, context, problem_type_id):
        self.error_calls.append((incorrect_step, context, problem_type_id))
        if self.override is not None:
            return Match(self.override, 0.4)
        for record in CATALOG:
            if record["error_id"] in incorrect_step:
                return Match(record["error_id"], 0.8)
        return Match("SAIQUYTACDAU", 0.1)


def injection(error_id, wrong_step, following, final_answer, description=None):
    return {
        "error_id": error_id,
        "error_description": description or f"Lỗi {error_id}",
        "wrong_step": wrong_step,
        "following_steps": following,
        "final_answer": final_answer,
    }
