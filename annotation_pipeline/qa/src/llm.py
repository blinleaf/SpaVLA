"""Multimodal Chat Completions client for spatial QA.

The client requests JSON and records usage for each call. Each request has
one attempt by default. Extra attempts increase the completion token limit.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from . import config


class LlmError(RuntimeError):
    pass


class LlmClient:
    """Thin wrapper over Chat Completions with retry and JSON coercion."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        max_retries: int | None = None,
    ):
        self.max_retries = max(
            1,
            max_retries
            if max_retries is not None
            else int(os.getenv("SPATIAL_QA_MAX_RETRIES", "1")),
        )
        self.provider = provider or config.DEFAULT_PROVIDER

        if self.provider in {"openai-compatible", "openai"}:
            api_key = os.getenv(config.SPATIAL_QA_API_KEY_ENV)
            if not api_key:
                raise LlmError("Set SPATIAL_QA_API_KEY.")
            if not config.OPENAI_COMPATIBLE_BASE_URL or not (model or config.OPENAI_COMPATIBLE_MODEL):
                raise LlmError("Set SPATIAL_QA_API_BASE_URL and SPATIAL_QA_MODEL.")
            from openai import OpenAI

            self._client = OpenAI(
                base_url=config.OPENAI_COMPATIBLE_BASE_URL,
                api_key=api_key,
                timeout=config.OPENAI_COMPATIBLE_TIMEOUT_S,
            )
            self.model = model or config.OPENAI_COMPATIBLE_MODEL
            self.reasoning_effort = (
                reasoning_effort or config.OPENAI_COMPATIBLE_REASONING_EFFORT
            )
        elif self.provider == "azure":
            api_key = os.getenv(config.AZURE_API_KEY_ENV)
            if not api_key:
                raise LlmError(
                    f"{config.AZURE_API_KEY_ENV} is not set; export it before running."
                )
            if not config.AZURE_ENDPOINT or not (model or config.AZURE_DEPLOYMENT):
                raise LlmError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT.")
            from openai import AzureOpenAI

            self._client = AzureOpenAI(
                api_version=config.AZURE_API_VERSION,
                azure_endpoint=config.AZURE_ENDPOINT,
                api_key=api_key,
                timeout=600.0,
            )
            self.model = model or config.AZURE_DEPLOYMENT
            self.reasoning_effort = reasoning_effort
        else:
            raise LlmError(f"unknown provider {self.provider!r}")

        self._lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0

    # --- content parts -------------------------------------------------------

    @staticmethod
    def image_part(path: Path) -> dict[str, Any]:
        mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        payload = base64.b64encode(path.read_bytes()).decode()
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{payload}"},
        }

    @staticmethod
    def text_part(text: str) -> dict[str, Any]:
        return {"type": "text", "text": text}

    # --- completion ----------------------------------------------------------

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        max_completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Ask for one JSON object and return it parsed."""
        reply, _ = self.complete_json_with_meta(
            system=system,
            content=content,
            max_completion_tokens=max_completion_tokens,
        )
        return reply

    def complete_json_with_meta(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        max_completion_tokens: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Ask for one JSON object and return reply plus per-request telemetry.

        The cumulative counters exposed by :meth:`usage` are useful for a whole run,
        but cannot be differenced safely when episodes run in worker threads.  V4
        therefore consumes this method: usage and latency are collected from the
        concrete response(s) belonging to this request, including a response whose
        body was empty and consequently caused a retry.
        """
        ceiling = max_completion_tokens or config.MAX_COMPLETION_TOKENS
        last_error: Exception | None = None
        operation_started = time.perf_counter()
        attempts: list[dict[str, Any]] = []

        for attempt in range(self.max_retries):
            budget = ceiling * (attempt + 1)
            attempt_started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    "max_completion_tokens": budget,
                    "response_format": {"type": "json_object"},
                }
                if self.reasoning_effort:
                    kwargs["reasoning_effort"] = self.reasoning_effort

                response = self._client.chat.completions.create(**kwargs)
                self._record(response)
                attempt_meta = self._response_meta(
                    response,
                    attempt=attempt + 1,
                    budget=budget,
                    elapsed_s=time.perf_counter() - attempt_started,
                )
                attempts.append(attempt_meta)

                text = (response.choices[0].message.content or "").strip()
                if not text:
                    finish = response.choices[0].finish_reason
                    raise LlmError(f"empty response body (finish_reason={finish})")
                reply = _parse_json_object(text)
                usage = {
                    key: sum(
                        int(row.get("usage", {}).get(key, 0) or 0)
                        for row in attempts
                    )
                    for key in (
                        "prompt_tokens", "completion_tokens", "cached_tokens",
                        "reasoning_tokens", "total_tokens",
                    )
                }
                return reply, {
                    "attempt_count": len(attempts),
                    "elapsed_s": round(time.perf_counter() - operation_started, 3),
                    "usage": usage,
                    "attempts": attempts,
                    "response_id": attempt_meta.get("response_id"),
                    "response_model": attempt_meta.get("response_model"),
                    "finish_reason": attempt_meta.get("finish_reason"),
                }
            except Exception as exc:  # noqa: BLE001 - surfaced after retries
                last_error = exc
                # API/transport failures have no response object.  Empty-body and
                # parse failures already appended the provider response above.
                if not attempts or attempts[-1].get("attempt") != attempt + 1:
                    attempts.append({
                        "attempt": attempt + 1,
                        "max_completion_tokens": budget,
                        "elapsed_s": round(time.perf_counter() - attempt_started, 3),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "usage": {},
                    })
                if attempt + 1 < self.max_retries:
                    # Backoff is deliberately generous. The Azure path leaves the
                    # network through the VPN proxy, and a run at 4 workers uploading
                    # three base64 PNGs per call failed 13 of 20 episodes with bare
                    # "Connection error" while the same calls succeeded one at a time.
                    # That is congestion, not a bad request, and 2s was not enough of a
                    # pause to be worth calling a retry.
                    time.sleep(5 * (attempt + 1) ** 2)

        raise LlmError(f"failed after {self.max_retries} attempts: {last_error}")

    @staticmethod
    def _response_meta(
        response: Any, *, attempt: int, budget: int, elapsed_s: float
    ) -> dict[str, Any]:
        usage = getattr(response, "usage", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        choice = response.choices[0]
        return {
            "attempt": attempt,
            "max_completion_tokens": budget,
            "elapsed_s": round(elapsed_s, 3),
            "response_id": getattr(response, "id", None),
            "response_model": getattr(response, "model", None),
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "cached_tokens": int(
                    getattr(prompt_details, "cached_tokens", 0) or 0
                ),
                "reasoning_tokens": int(
                    getattr(completion_details, "reasoning_tokens", 0) or 0
                ),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            },
        }

    def _record(self, response: Any) -> None:
        """Accumulate usage. Called from worker threads, so it takes the lock."""
        usage = getattr(response, "usage", None)
        with self._lock:
            self.calls += 1
            if usage is None:
                return
            self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details is not None:
                self.cached_tokens += int(
                    getattr(prompt_details, "cached_tokens", 0) or 0
                )
            details = getattr(usage, "completion_tokens_details", None)
            if details is not None:
                self.reasoning_tokens += int(
                    getattr(details, "reasoning_tokens", 0) or 0
                )

    def usage(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


def _parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a reply.

    With ``response_format=json_object`` the body should already be clean; this
    keeps the fence-tolerant salvage anyway so a provider that quietly ignores the
    parameter cannot take the pipeline down.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start == -1 or end <= start:
            raise LlmError(f"no JSON object in reply: {text[:200]!r}") from None
        return json.loads(stripped[start : end + 1])
