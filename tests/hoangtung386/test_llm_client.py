import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from math_distractors.call_api_and_prompt.llm import (
    LLMConfigError,
    LLMError,
    OpenAICompatibleClient,
    parse_json_object,
)

SECRET = "sk-test-secret"


def completion(content):
    body = {"choices": [{"message": {"content": content}}]}
    return io.BytesIO(json.dumps(body).encode("utf-8"))


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "error", {}, io.BytesIO(b""))


class FakeUrlopen:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client(outcomes, **kwargs):
    urlopen = FakeUrlopen(outcomes)
    sleeps = []
    instance = OpenAICompatibleClient(
        api_key=SECRET,
        model="test-model",
        base_url="https://llm.example/v1/",
        urlopen=urlopen,
        sleep=sleeps.append,
        **kwargs,
    )
    return instance, urlopen, sleeps


class ClientTests(unittest.TestCase):
    def test_sends_json_mode_request(self):
        instance, urlopen, _ = client([completion('{"methods": []}')])
        self.assertEqual(
            instance.complete_json("sys", "user", temperature=0.2), {"methods": []}
        )
        request = urlopen.requests[0]
        self.assertEqual(request.full_url, "https://llm.example/v1/chat/completions")
        payload = json.loads(request.data)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["temperature"], 0.2)
        self.assertEqual(request.get_header("Authorization"), f"Bearer {SECRET}")

    def test_retries_on_429_then_succeeds(self):
        instance, urlopen, sleeps = client(
            [http_error(429), http_error(503), completion('{"ok": 1}')]
        )
        self.assertEqual(instance.complete_json("s", "u", temperature=0), {"ok": 1})
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_invalid_json_retried_then_fails_without_secret(self):
        instance, _, _ = client([completion("not json") for _ in range(3)])
        with self.assertRaises(LLMError) as caught:
            instance.complete_json("s", "u", temperature=0)
        self.assertIn("not valid JSON", str(caught.exception))
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertNotIn(SECRET, repr(instance))

    def test_auth_error_is_not_retried(self):
        instance, urlopen, _ = client([http_error(401)])
        with self.assertRaises(LLMError) as caught:
            instance.complete_json("s", "u", temperature=0)
        self.assertEqual(len(urlopen.requests), 1)
        self.assertIn("HTTP 401", str(caught.exception))
        self.assertNotIn(SECRET, str(caught.exception))

    def test_network_error_retried(self):
        instance, urlopen, _ = client(
            [urllib.error.URLError("down"), completion('{"a": []}')]
        )
        self.assertEqual(instance.complete_json("s", "u", temperature=0), {"a": []})
        self.assertEqual(len(urlopen.requests), 2)

    def test_from_env(self):
        env = {
            "MATHDISTRACT_LLM_API_KEY": SECRET,
            "MATHDISTRACT_LLM_MODEL": "m",
        }
        with patch.dict("os.environ", env, clear=True):
            instance = OpenAICompatibleClient.from_env()
        self.assertEqual(
            instance.endpoint, "https://api.openai.com/v1/chat/completions"
        )
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(LLMConfigError) as caught:
                OpenAICompatibleClient.from_env()
        self.assertIn("MATHDISTRACT_LLM_API_KEY", str(caught.exception))

    def test_parse_json_object_accepts_code_fence(self):
        self.assertEqual(parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        with self.assertRaises(LLMError):
            parse_json_object("[1, 2]")


if __name__ == "__main__":
    unittest.main()
