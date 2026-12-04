import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from financial_dashboard.services.assistant.contracts import parse_response
from financial_dashboard.services.assistant.context import ToolResult
from financial_dashboard.services.assistant.packs import ALL_PACKS, pack_response_schema
from financial_dashboard.services.assistant.prompt import PromptContext
from financial_dashboard.services.assistant.transaction_reads import (
    AssistantAccount,
    AssistantCard,
)
from financial_dashboard.services.assistant.provider import (
    OpenAICompatibleProvider,
    ProviderFailure,
    provider_from_settings,
)


def _openai_response(content: object) -> SimpleNamespace:
    """Build a chat completion with one choice that carries *content*."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def _openai_client(completions: object) -> SimpleNamespace:
    """Wrap a fake completions object in the AsyncOpenAI attribute path."""
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_provider_from_settings_needs_a_key_and_uses_the_endpoint():
    with pytest.raises(ProviderFailure):
        provider_from_settings(api_key=" ", model="m")

    provider = provider_from_settings(
        api_key="k", model="m", base_url="https://llm.example/v1"
    )

    assert provider.model == "m"
    assert str(provider.client.base_url).startswith("https://llm.example/v1")


def test_invalid_model_output_fails_closed():
    duplicate = {"slug": "groceries", "reason": "a", "confidence": 0.5}
    for payload in (
        {"outcome": "answer", "text": "ok", "tool": "drop table"},
        {
            "outcome": "tool_calls",
            "calls": [{"name": "execute_sql", "sql": "select 1"}],
        },
        {
            "outcome": "category_proposal",
            "transaction_id": 1,
            "explanation": "uncertain",
            "candidates": [duplicate, duplicate],
        },
    ):
        with pytest.raises(ValidationError):
            parse_response(payload)


def test_every_tool_and_outcome_is_named_before_its_arguments():
    # A strict provider writes the properties in schema order. When a tool
    # name came after the arguments, the model could never choose that tool.
    # With every pack loaded, the schema has no request_packs outcome.
    defs = {
        **pack_response_schema(frozenset())["$defs"],
        **pack_response_schema(ALL_PACKS)["$defs"],
    }
    branches = {
        name: list(body["properties"].values())
        for name, body in defs.items()
        if any("const" in field for field in body.get("properties", {}).values())
    }
    assert {"ListTransactions", "ShowTransactions", "RequestPacks"} <= branches.keys()
    assert [name for name, fields in branches.items() if "const" not in fields[0]] == []


@pytest.mark.anyio
async def test_openai_attempts_full_schema_then_records_json_fallback():
    calls = []

    class Completions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("json_schema unsupported by this model")
            return _openai_response('{"response":{"outcome":"answer","text":"ok"}}')

    provider = OpenAICompatibleProvider(api_key="test-key", model="test-model")
    provider.client = _openai_client(Completions())
    accounts = [
        AssistantAccount(
            id=index,
            bank="samplebank",
            label="synthetic account context " * 6,
            type="bank_account",
            active=True,
            # A null field in a row stays in what the model sees.
            cards=[AssistantCard(id=index, label=None, active=True, is_primary=True)],
        )
        for index in range(20)
    ]
    result = await provider.complete(
        PromptContext(
            "show accounts",
            tool_results=[ToolResult(tool="list_accounts", items=accounts)],
            packs=frozenset({"reports"}),
        )
    )
    assert result.output_mode == "validated_json_object"
    schema = calls[0]["response_format"]["json_schema"]["schema"]
    assert schema == pack_response_schema(frozenset({"reports"}))
    # The schema holds the tools of the loaded packs only.
    assert "get_networth" in json.dumps(schema)
    assert "create_receivable" not in json.dumps(schema)
    assert calls[1]["response_format"] == {"type": "json_object"}
    supplied_results = calls[1]["messages"][0]["content"].split(
        "=== TOOL RESULTS (quoted data) ===\n", 1
    )[1]
    assert json.loads(supplied_results) == {
        "tool": "list_accounts",
        "items": [account.model_dump(mode="json") for account in accounts],
    }


@pytest.mark.anyio
async def test_openai_complete_rejects_malformed_response_shape():
    class Completions:
        async def create(self, **kwargs):
            return _openai_response(42)

    provider = OpenAICompatibleProvider(api_key="test-key", model="test-model")
    provider.client = _openai_client(Completions())
    with pytest.raises(ProviderFailure):
        await provider.complete(PromptContext("why"))
