"""Minimal OpenRouter transport for controlled, non-streaming replay requests.

This uses only the Python standard library. TTFT is unavailable in this
transport; a streaming Pi gateway can supply it through the same Generation
record later. No POST request is retried automatically because that could
duplicate a billable generation.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .core import Candidate, Generation


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_s: float = 90,
        metadata_attempts: int = 3,
        metadata_delay_s: float = 0.5,
    ) -> None:
        if not api_key:
            raise ValueError("OpenRouter API key is required")
        if metadata_attempts < 1:
            raise ValueError("metadata_attempts must be >= 1")
        if timeout_s <= 0 or metadata_delay_s < 0:
            raise ValueError("timeout must be positive and metadata delay nonnegative")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.metadata_attempts = metadata_attempts
        self.metadata_delay_s = metadata_delay_s

    def _json_request(self, url: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        request = Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"OpenRouter HTTP {exc.code} for {request.get_method()}") from None
        except URLError as exc:
            raise RuntimeError(f"OpenRouter transport error: {exc.reason}") from None

    def generation_metadata(self, generation_id: str) -> dict[str, Any]:
        """Bounded retries for read-only billing lookup; never invent a charge."""
        url = f"{self.base_url}/generation?{urlencode({'id': generation_id})}"
        for attempt in range(self.metadata_attempts):
            try:
                result = self._json_request(url)
                data = result.get("data")
                if isinstance(data, dict):
                    return data
            except RuntimeError:
                pass
            if attempt + 1 < self.metadata_attempts:
                time.sleep(self.metadata_delay_s)
        # Missing metadata must stay missing; never synthesize a zero charge.
        return {}

    def endpoints(self, model: str) -> dict[str, Any]:
        return self._json_request(f"{self.base_url}/models/{quote(model, safe='/')}/endpoints")

    def chat(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """One billable attempt. The caller journals before invoking this method."""
        return self._json_request(f"{self.base_url}/chat/completions", body)


class OpenRouterTransport(OpenRouterClient):

    def generate(
        self,
        candidate: Candidate,
        messages: Sequence[Mapping[str, Any]],
        session_id: str,
        options: Mapping[str, Any],
    ) -> Generation:
        reserved = {"model", "messages", "provider", "session_id", "stream"}
        conflict = reserved.intersection(options)
        if conflict:
            raise ValueError(f"step options cannot override routing fields: {sorted(conflict)}")
        body: dict[str, Any] = {
            "model": candidate.model_id,
            "messages": list(messages),
            "session_id": session_id,
            "stream": False,
            **options,
        }
        if candidate.provider_slug is not None:
            body["provider"] = {
                "order": [candidate.provider_slug],
                "allow_fallbacks": False,
            }
        started = time.monotonic()
        response = self._json_request(f"{self.base_url}/chat/completions", body)
        response_time = time.monotonic() - started

        generation_id = response.get("id")
        metadata = self.generation_metadata(generation_id) if generation_id else {}
        usage = response.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        choices = response.get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if choices else None

        def integer(*values: Any) -> int | None:
            return next((int(value) for value in values if value is not None), None)

        billed = metadata.get("total_cost")
        return Generation(
            generation_id=generation_id,
            actual_model=metadata.get("model") or response.get("model"),
            actual_provider=metadata.get("provider_name"),
            cost_usd=Decimal(str(billed)) if billed is not None else None,
            prompt_tokens=integer(usage.get("prompt_tokens"), metadata.get("tokens_prompt")),
            completion_tokens=integer(usage.get("completion_tokens"), metadata.get("tokens_completion")),
            cached_tokens=integer(details.get("cached_tokens"), metadata.get("native_tokens_cached")),
            cache_write_tokens=integer(details.get("cache_write_tokens")),
            response_time_s=response_time,
            response_text=content if isinstance(content, str) else "",
        )
