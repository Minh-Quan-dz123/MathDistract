import unittest

from math_distractors.call_api_and_prompt.filters import filter_methods
from math_distractors.call_api_and_prompt.generate import DistractorGenerator
from math_distractors.models import Q

from . import fakes


def method(strategy, steps, answer="4"):
    return {"strategy": strategy, "steps": steps, "final_answer": answer}


OTHER = ["2x + 3 = 11", "x + 3/2 = 11/2", "x = 11/2 - 3/2", "x = 4"]


class FilterMethodsTests(unittest.TestCase):
    def setUp(self):
        self.q = Q(fakes.QUESTION, fakes.SOLUTION, fakes.ANSWER)

    def generate(self, methods, max_methods=2):
        llm = fakes.FakeLLMClient([{"methods": methods}])
        generator = DistractorGenerator(
            llm, fakes.FakeLabeler(), fakes.CATALOG, max_methods=max_methods
        )
        return generator.generate_methods(self.q), llm

    def test_keeps_sample_and_distinct_method(self):
        methods, _ = self.generate([method("Chia hai vế cho 2", OTHER)])
        self.assertEqual([m.index for m in methods], [0, 1])
        self.assertEqual(methods[0].steps, tuple(fakes.SOLUTION))
        self.assertEqual(methods[1].steps, tuple(OTHER))

    def test_drops_merged_split_wrong_and_repeated(self):
        methods, _ = self.generate(
            [
                method("Gộp bước", ["2x + 3 = 11", "x = 4"]),
                method(
                    "Tách bước", [*fakes.SOLUTION[:2], "2x = 8", "x = 8/2", "x = 4"]
                ),
                method("Sai đáp án", ["2x + 3 = 11", "2x = 14", "x = 7"], "7"),
                method("Chia hai vế cho 2", OTHER),
                method("chia  hai vế cho 2", ["2x+3=11", "x=(11-3)/2", "x = 4.0"]),
            ]
        )
        self.assertEqual(
            [m.strategy for m in methods], ["Lời giải mẫu", "Chia hai vế cho 2"]
        )

    def test_spacing_only_change_is_duplicate(self):
        methods, _ = self.generate(
            [method("Viết lại", ["2x+3=11", "2x=11-3", "2x=8", "x=4"])]
        )
        self.assertEqual(len(methods), 1)

    def test_respects_max_methods(self):
        candidates = [
            ("A", ("2x + 3 = 11", "a", "x = 4"), "4"),
            ("B", ("2x + 3 = 11", "b", "x = 4"), "4"),
        ]
        sample = self.q.sample_method
        self.assertEqual(len(filter_methods(sample, candidates, 1)), 2)

    def test_malformed_items_and_zero_methods(self):
        methods, _ = self.generate([{"strategy": "x"}, "bad", method("", OTHER)])
        self.assertEqual(len(methods), 1)
        methods, llm = self.generate([method("Chia", OTHER)], max_methods=0)
        self.assertEqual(len(methods), 1)
        self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main()
