"""Groq LLM client with timeouts, retries, structured JSON parsing, and cost tracking."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from solution.config import GROQ_API_KEY, GROQ_MODEL, MODEL_PRICING, PER_CALL_TIMEOUT_S


@dataclass
class LLMResult:
    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    error: str | None = None


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING.get(model, (0.0, 0.0))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)


class LLMClient:
    """Thin wrapper over Groq chat completions with JSON enforcement and retry."""

    def __init__(self, api_key: str | None = None, default_model: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else GROQ_API_KEY
        self.default_model = default_model or GROQ_MODEL
        self._client = None
        if self.api_key:
            from groq import Groq

            self._client = Groq(api_key=self.api_key, timeout=PER_CALL_TIMEOUT_S)

    @property
    def available(self) -> bool:
        return self._client is not None

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        deadline_ts: float | None = None,
        max_tokens: int = 900,
    ) -> LLMResult:
        """Call Groq with json_object response_format; retry once on 429 or parse error."""
        chosen_model = model or self.default_model
        if not self._client:
            return LLMResult(
                data={},
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                model="local-fallback",
                error="GROQ_API_KEY not configured",
            )

        last_err = None
        for attempt in range(2):
            if deadline_ts is not None and time.perf_counter() >= deadline_ts:
                return LLMResult({}, 0, 0, 0.0, chosen_model, error="Ticket deadline exceeded")

            try:
                resp = self._client.chat.completions.create(
                    model=chosen_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content or "{}"
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = compute_cost(chosen_model, in_tok, out_tok)
                parsed = json.loads(content)
                return LLMResult(
                    data=parsed,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    model=chosen_model,
                )
            except Exception as exc:
                last_err = str(exc)
                if attempt == 0:
                    # Brief backoff for transient 429/parse error, respecting deadline
                    wait_s = 1.0
                    if deadline_ts is not None:
                        rem = deadline_ts - time.perf_counter()
                        if rem <= 1.5:
                            break
                        wait_s = min(wait_s, rem - 1.0)
                    time.sleep(wait_s)

        return LLMResult({}, 0, 0, 0.0, chosen_model, error=last_err or "LLM call failed")
