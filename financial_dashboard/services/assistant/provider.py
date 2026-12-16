"""Structured provider adapter for the conversational assistant.

OpenAI-compatible providers are attempted with ``json_schema`` first.  Only
an explicit unsupported-schema response falls back to ``json_object``; the
same strict Pydantic validation is then applied.  There is no prose or regex
recovery path.
"""

import json
import time
from collections.abc import Mapping
from typing import Any, NamedTuple, Protocol, cast

from openai import APIStatusError, AsyncOpenAI, omit
from openai.types.chat import ChatCompletion

from financial_dashboard.services.assistant.contracts import (
    AssistantResponse,
    parse_response,
)
from financial_dashboard.services.assistant.packs import pack_response_schema
from financial_dashboard.services.assistant.prompt import (
    PROMPT_VERSION,
    PromptContext,
    build_prompt,
)


class ProviderFailure(RuntimeError):
    """Provider call or strict response validation failed."""


class StructuredResult(NamedTuple):
    response: AssistantResponse
    prompt: str
    output_mode: str
    provider: str
    model: str
    latency_ms: int
    raw_payload: Mapping[str, object]
    prompt_version: str = PROMPT_VERSION
    input_tokens: int | None = None
    output_tokens: int | None = None


class DecodedResponse(NamedTuple):
    response: AssistantResponse
    payload: Mapping[str, object]


class UsageResult(NamedTuple):
    input_tokens: int | None
    output_tokens: int | None


class AssistantProvider(Protocol):
    async def complete(self, context: PromptContext) -> StructuredResult:
        """Run one model step.

        Args:
            context: The data of the step.

        Returns:
            The validated response with the prompt and the provider data.
        """
        ...


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "",
        reasoning_effort: str = "",
    ) -> None:
        self.model = model
        self.reasoning_effort = (
            reasoning_effort if reasoning_effort in {"low", "medium", "high"} else ""
        )
        self.client = AsyncOpenAI(
            api_key=api_key, base_url=base_url or None, timeout=30.0
        )

    async def complete(self, context: PromptContext) -> StructuredResult:
        """Run one model step against an OpenAI-compatible chat API.

        Ask for strict JSON-schema output first. When the endpoint does not
        support the schema, ask for a JSON object and validate it here.

        Args:
            context: The data of the step.

        Returns:
            The validated response with the prompt and the provider data.

        Raises:
            ProviderFailure: The request fails or the output is not valid.
        """
        prompt = build_prompt(context)
        started = time.monotonic()
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "assistant_response",
                    "strict": True,
                    "schema": pack_response_schema(context.packs),
                },
            },
            "temperature": omit if self.reasoning_effort else 0.0,
            "reasoning_effort": self.reasoning_effort or omit,
        }
        output_mode = "json_schema"
        try:
            response = await self.client.chat.completions.create(**cast(Any, kwargs))
        except Exception as exc:
            if not _unsupported_schema(exc):
                raise ProviderFailure("structured provider request failed") from exc
            output_mode = "validated_json_object"
            kwargs["response_format"] = {"type": "json_object"}
            try:
                response = await self.client.chat.completions.create(
                    **cast(Any, kwargs)
                )
            except Exception as fallback_exc:
                raise ProviderFailure(
                    "provider does not support a usable JSON response mode"
                ) from fallback_exc
        content = _openai_content(response)
        parsed, payload = _decode_response(content)
        input_tokens, output_tokens = _usage(response)
        return StructuredResult(
            parsed,
            prompt,
            output_mode,
            "openai",
            self.model,
            int((time.monotonic() - started) * 1000),
            payload,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _openai_content(response: ChatCompletion) -> str | None:
    """Extract model text while converting malformed SDK responses to our error.

    The SDK does not validate a response. A compatible provider can leave out
    a field that the type requires.
    """
    try:
        choices = response.choices
        if not choices:
            raise ProviderFailure("provider returned no assistant choices")
        content = choices[0].message.content
    except (AttributeError, TypeError, LookupError) as exc:
        raise ProviderFailure("provider returned a malformed response") from exc
    if content is not None and not isinstance(content, str):
        raise ProviderFailure("provider returned non-text assistant content")
    return content


def _unsupported_schema(exc: Exception) -> bool:
    text = str(exc).lower()
    status = exc.status_code if isinstance(exc, APIStatusError) else None
    if status is not None and status not in (400, 404, 422):
        return False
    names_schema_feature = any(
        token in text
        for token in ("json_schema", "response_schema", "structured output")
    )
    explicitly_rejects_it = any(
        token in text
        for token in ("unsupported", "not support", "unknown", "unrecognized")
    )
    return bool(names_schema_feature and explicitly_rejects_it)


def _decode_response(
    content: str | None,
) -> DecodedResponse:
    try:
        payload = json.loads(content or "")
        if isinstance(payload, dict) and set(payload) == {"response"}:
            payload = payload["response"]
        parsed = parse_response(payload)
    except (ValueError, TypeError) as exc:
        raise ProviderFailure("provider returned invalid assistant JSON") from exc
    if not isinstance(payload, Mapping):
        raise ProviderFailure("provider returned a non-object assistant response")
    return DecodedResponse(parsed, payload)


def _usage(response: ChatCompletion) -> UsageResult:
    usage = response.usage
    if usage is None:
        return UsageResult(None, None)
    try:
        return UsageResult(usage.prompt_tokens, usage.completion_tokens)
    except AttributeError:
        return UsageResult(None, None)


def provider_from_settings(
    *,
    api_key: str,
    model: str,
    base_url: str = "",
    reasoning_effort: str = "",
) -> AssistantProvider:
    """Construct the assistant adapter from existing categorization settings.

    Args:
        api_key: OpenAI-compatible API key.
        model: Model id to call.
        base_url: OpenAI-compatible endpoint. Empty uses the SDK default.
        reasoning_effort: low, medium or high for a reasoning model, else empty.

    Returns:
        The OpenAI-compatible assistant provider.
    """
    if not api_key.strip():
        raise ProviderFailure("OpenAI API key is missing")
    try:
        return OpenAICompatibleProvider(
            api_key=api_key,
            model=model,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
        )
    except Exception as exc:
        raise ProviderFailure("failed to configure the OpenAI provider") from exc
