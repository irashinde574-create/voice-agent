"""Groq chat completions for the voice agent."""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from groq import APITimeoutError, Groq, RateLimitError

PRIMARY_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = "You are a helpful voice assistant.Keep the replies slightly brief"
TEMPERATURE = 0.5
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_S = 30.0

_client: Groq | None = None


def _get_client() -> Groq:
    """Build a Groq client from GROQ_API_KEY in the environment."""
    global _client
    if _client is None:
        load_dotenv()
        _client = Groq(
            api_key=os.environ.get("GROQ_API_KEY"),
            timeout=REQUEST_TIMEOUT_S,
        )
    return _client


def _retry_wait_s(exc: Exception, attempt: int) -> float:
    """Seconds to wait before the next retry (Retry-After header or backoff)."""
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after") or response.headers.get(
            "Retry-After"
        )
        if retry_after:
            try:
                return max(float(retry_after), 1.0)
            except ValueError:
                pass
    return float(2**attempt)


def _complete(model: str, messages: list[dict[str, str]]) -> str:
    """Call Groq chat completions and return the message content."""
    response = _get_client().chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        messages=messages,
    )
    return (response.choices[0].message.content or "").strip()


def chat(user_text: str) -> str:
    """Return a Groq reply, retrying on timeout/rate limits then using a fallback model."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    last_error: Exception | None = None
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        for attempt in range(MAX_ATTEMPTS):
            try:
                return _complete(model, messages)
            except (RateLimitError, APITimeoutError) as exc:
                last_error = exc
                wait_s = _retry_wait_s(exc, attempt)
                kind = "rate limited" if isinstance(exc, RateLimitError) else "timed out"
                print(
                    f"Groq {kind} on {model} "
                    f"(attempt {attempt + 1}/{MAX_ATTEMPTS}); waiting {wait_s:.1f}s"
                )
                time.sleep(wait_s)
        if model == PRIMARY_MODEL:
            print(f"Switching to fallback model {FALLBACK_MODEL}")
    assert last_error is not None
    raise last_error
