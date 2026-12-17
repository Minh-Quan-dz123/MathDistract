"""JSON chat-completion clients for the generation side.

``OpenAICompatibleClient`` calls any ``/chat/completions`` endpoint with the
standard library only. Question and solution text are sent to that provider,
unlike the labelers, which run locally.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

ENV_BASE_URL = "MATHDISTRACT_LLM_BASE_URL"
ENV_API_KEY = "MATHDISTRACT_LLM_API_KEY"
ENV_MODEL = "MATHDISTRACT_LLM_MODEL"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """Raised when the LLM cannot return a valid JSON object."""


class LLMConfigError(LLMError):
    """Raised when the client configuration is missing or invalid."""


class LLMRequestError(LLMError):
    """A non-retryable request failure, such as HTTP 401 or 400."""


class _RetryableError(Exception):
    """Internal marker for transport failures worth retrying."""


class LLMClient(Protocol):
    def complete_json(
        self, system: str, user: str, *, temperature: float
    ) -> dict[str, Any]: ...


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating a surrounding Markdown code fence."""
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM response is not valid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise LLMError("LLM response must be a JSON object")
    return value


class OpenAICompatibleClient:
    """Call an OpenAI-compatible chat endpoint and return a JSON object."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMConfigError("an API key is required")
        if not model:
            raise LLMConfigError("a model name is required")
        if not base_url.startswith(("https://", "http://")):
            raise LLMConfigError("base_url must be an http(s) URL")
        if max_retries < 0:
            raise LLMConfigError("max_retries must be non-negative")
        self._api_key = api_key
        self.model = model
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._urlopen = urlopen
        self._sleep = sleep

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(model={self.model!r}, endpoint={self.endpoint!r})"
        )

    @classmethod
    def from_env(cls, **kwargs: Any) -> OpenAICompatibleClient:
        """Build a client from the ``MATHDISTRACT_LLM_*`` environment variables."""
        api_key = os.environ.get(ENV_API_KEY, "")
        model = os.environ.get(ENV_MODEL, "")
        missing = [
            name
            for name, value in ((ENV_API_KEY, api_key), (ENV_MODEL, model))
            if not value
        ]
        if missing:
            raise LLMConfigError(f"missing environment variables: {', '.join(missing)}")
        base_url = os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL
        return cls(api_key=api_key, model=model, base_url=base_url, **kwargs)

    def complete_json(
        self, system: str, user: str, *, temperature: float
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                self._sleep(self.backoff * 2 ** (attempt - 1))
            try:
                return parse_json_object(self._post(body))
            except LLMRequestError:
                raise
            except (_RetryableError, LLMError) as exc:
                last_error = exc
        raise LLMError(
            f"LLM request failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _post(self, body: bytes) -> str:
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with self._urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            message = f"HTTP {exc.code} from {self.endpoint}"
            if exc.code in RETRYABLE_STATUS:
                raise _RetryableError(message) from None
            raise LLMRequestError(message) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _RetryableError(f"cannot reach {self.endpoint}: {reason}") from None
        try:
            data = json.loads(raw.decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, LookupError, TypeError):
            raise LLMRequestError("unexpected chat completion response shape") from None
        if not isinstance(content, str):
            raise LLMRequestError("chat completion content must be text")
        return content
