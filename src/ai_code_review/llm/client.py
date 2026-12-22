"""LiteLLM-routed async client with structured Pydantic outputs and telemetry capture."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from ai_code_review.config import LiteLLMConfig
from ai_code_review.models.metrics import LLMCallMetric

T = TypeVar("T", bound=BaseModel)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object from raw LLM text (handles markdown code fences or prose wrappers)."""
    text = raw_text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    fenced = JSON_FENCE_RE.search(text)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _detect_provider(model: str) -> str:
    if "/" in model:
        return model.split("/", 1)[0]
    lowered = model.lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lowered.startswith("claude"):
        return "anthropic"
    if lowered.startswith("gemini"):
        return "google"
    return "unknown"


def _extract_usage(response: object) -> tuple[int, int, int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0, 0
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

    cached_tokens = 0
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    if prompt_details is not None:
        cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)
    elif isinstance(usage, dict):
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)

    reasoning_tokens = 0
    comp_details = getattr(usage, "completion_tokens_details", None)
    if comp_details is not None:
        reasoning_tokens = int(getattr(comp_details, "reasoning_tokens", 0) or 0)
    elif isinstance(usage, dict):
        reasoning_tokens = int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        )

    return prompt_tokens, completion_tokens, total_tokens, cached_tokens, reasoning_tokens


def _extract_content(response: object) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    msg = getattr(choices[0], "message", None)
    if msg is None:
        return ""
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _compute_cost(response: object, model: str) -> float:
    try:
        import litellm

        cost = litellm.completion_cost(completion_response=response, model=model)
        return float(cost or 0.0)
    except Exception:
        return 0.0


class StructuredCallError(RuntimeError):
    """Raised when structured completion fails while preserving recorded LLM call metrics."""

    def __init__(self, message: str, calls: list[LLMCallMetric]) -> None:
        super().__init__(message)
        self.calls = calls


def _extract_finish_reason(response: object) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0], "finish_reason", None)


class LiteLLMClient:
    """Async LiteLLM client enforcing Pydantic schemas and recording metrics."""

    def __init__(
        self,
        config: LiteLLMConfig,
        fallbacks: list[str] | None = None,
    ) -> None:
        self.config = config
        self.fallbacks = fallbacks or []
        self._call_metrics: list[LLMCallMetric] = []

    @property
    def metrics(self) -> list[LLMCallMetric]:
        return list(self._call_metrics)

    async def structured_completion(
        self,
        *,
        agent_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, list[LLMCallMetric]]:
        """Invoke LiteLLM and parse the result into response_model.

        Includes automatic exponential backoff retries, optional fallback models,
        and JSON validation repair retries.
        """
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        enriched_system = (
            f"{system_prompt}\n\n"
            "You MUST respond with ONLY a valid JSON object matching this exact Pydantic JSON Schema. "
            "Do not include markdown commentary outside the JSON.\n"
            f"```json\n{schema_json}\n```"
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": enriched_system},
            {"role": "user", "content": user_prompt},
        ]

        recorded: list[LLMCallMetric] = []
        last_error: str | None = None
        repair_attempts = 0

        for attempt_idx in range(self.config.json_repair_attempts + 1):
            raw_content, call_metric = await self._call_with_retries(
                agent_name=agent_name,
                model=model,
                messages=messages,
                response_model=response_model,
                repair_attempt=repair_attempts,
            )
            recorded.append(call_metric)
            self._call_metrics.append(call_metric)

            if not call_metric.success:
                last_error = call_metric.error
                break

            try:
                json_text = extract_json_payload(raw_content)
                parsed = response_model.model_validate_json(json_text)
                return parsed, recorded
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                truncated_hint = (
                    " (output hit max_tokens and was truncated — keep text concise)"
                    if call_metric.error == "truncated_max_tokens"
                    else ""
                )
                last_error = f"Schema validation error{truncated_hint}: {exc}"
                if attempt_idx >= self.config.json_repair_attempts:
                    break
                repair_attempts += 1
                if call_metric.error == "truncated_max_tokens":
                    # Don't echo a huge truncated payload back into the context window
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON response was truncated because it hit max_tokens. "
                                "Retry from scratch with MORE concise wording and omit optional null/unchanged fields "
                                "so the entire valid JSON object fits cleanly."
                            ),
                        }
                    )
                else:
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous response failed JSON/schema validation:\n{exc}\n\n"
                                "Return ONLY a corrected valid JSON object matching the required schema."
                            ),
                        }
                    )

        raise StructuredCallError(
            f"LLM structured call failed for {agent_name} (model={model}): {last_error}",
            calls=recorded,
        )

    async def _call_with_retries(
        self,
        *,
        agent_name: str,
        model: str,
        messages: list[dict[str, str]],
        response_model: type[T],
        repair_attempt: int,
    ) -> tuple[str, LLMCallMetric]:
        import litellm

        litellm.drop_params = self.config.drop_params
        litellm.suppress_debug_info = True

        call_id = uuid4().hex[:10]
        start = time.perf_counter()
        retries = 0
        last_exc: Exception | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                kwargs: dict = {
                    "model": model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "timeout": self.config.timeout_seconds,
                    "response_format": {"type": "json_object"},
                }
                if self.config.api_base:
                    kwargs["api_base"] = self.config.api_base
                if self.fallbacks:
                    kwargs["fallbacks"] = self.fallbacks

                response = await litellm.acompletion(**kwargs)
                latency_ms = (time.perf_counter() - start) * 1000.0
                content = _extract_content(response)
                finish_reason = _extract_finish_reason(response)
                p_tok, c_tok, t_tok, cached_tok, reason_tok = _extract_usage(response)
                actual_model = getattr(response, "model", None) or model
                cost = _compute_cost(response, actual_model)

                return content, LLMCallMetric(
                    call_id=call_id,
                    agent_name=agent_name,
                    model=actual_model,
                    provider=_detect_provider(actual_model),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    cached_tokens=cached_tok,
                    reasoning_tokens=reason_tok,
                    cost_usd=cost,
                    latency_ms=round(latency_ms, 2),
                    retries=retries,
                    repair_attempts=repair_attempt,
                    success=True,
                    error="truncated_max_tokens" if finish_reason == "length" else None,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    retries += 1
                    await asyncio.sleep(min(2.0**attempt, 8.0))

        latency_ms = (time.perf_counter() - start) * 1000.0
        return "", LLMCallMetric(
            call_id=call_id,
            agent_name=agent_name,
            model=model,
            provider=_detect_provider(model),
            latency_ms=round(latency_ms, 2),
            retries=retries,
            repair_attempts=repair_attempt,
            success=False,
            error=str(last_exc)[:400] if last_exc else "Unknown LLM error",
        )
