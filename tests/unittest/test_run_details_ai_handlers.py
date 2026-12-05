import importlib
import sys
from decimal import Decimal
from types import ModuleType, SimpleNamespace

import pytest

import pr_agent.algo.ai_handlers.openai_ai_handler as openai_handler
from pr_agent.algo.run_details import get_run_details, init_run_details
from pr_agent.config_loader import get_settings


class _FakeSettings:
    def __init__(self, api_type=""):
        self.openai = SimpleNamespace(
            key="test-key",
            org="test-org",
            api_type=api_type,
            api_version="2024-01-01",
            api_base="https://example.invalid",
        )

    def get(self, key, default=None):
        values = {
            "OPENAI.ORG": None,
            "OPENAI.API_TYPE": self.openai.api_type,
            "OPENAI.API_VERSION": self.openai.api_version,
            "OPENAI.API_BASE": self.openai.api_base,
            "OPENAI.DEPLOYMENT_ID": None,
        }
        return values.get(key, default)


class _Usage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


@pytest.mark.asyncio
async def test_openai_handler_records_successful_call_with_usage(monkeypatch):
    monkeypatch.setattr(openai_handler, "get_settings", _FakeSettings)

    class _FakeCompletions:
        async def create(self, **_kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="hello"), finish_reason="stop")],
                usage=_Usage(10, 2, 12),
            )

    class _FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(openai_handler, "AsyncOpenAI", _FakeClient)
    monkeypatch.setitem(get_settings().config, "model_prices", {"gpt-test": {"input": 1, "output": 2}})

    init_run_details()
    handler = openai_handler.OpenAIHandler()

    response = await handler.chat_completion(model="gpt-test", system="sys", user="usr")

    details = get_run_details()
    assert response == ("hello", "stop")
    assert details.num_ai_calls == 1
    assert details.prompt_tokens == 10
    assert details.completion_tokens == 2
    assert details.total_tokens == 12
    assert details.table_cost_usd == Decimal("0.000014")
    assert details.table_cost_complete is True


@pytest.mark.asyncio
async def test_openai_handler_call_that_fails_after_sending_makes_the_table_cost_a_lower_bound(monkeypatch):
    monkeypatch.setattr(openai_handler, "get_settings", _FakeSettings)

    class _FakeCompletions:
        async def create(self, **_kwargs):
            raise TimeoutError("read timed out")

    class _FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(openai_handler, "AsyncOpenAI", _FakeClient)
    init_run_details()
    handler = openai_handler.OpenAIHandler()

    with pytest.raises(TimeoutError):
        await handler.chat_completion(model="gpt-test", system="sys", user="usr")

    assert get_run_details().table_cost_complete is False


@pytest.mark.asyncio
async def test_openai_handler_client_error_before_sending_keeps_the_table_cost_exact(monkeypatch):
    monkeypatch.setattr(openai_handler, "get_settings", _FakeSettings)

    def _missing_key():
        raise RuntimeError("The api_key client option must be set")

    monkeypatch.setattr(openai_handler, "AsyncOpenAI", _missing_key)
    init_run_details()
    handler = openai_handler.OpenAIHandler()

    with pytest.raises(RuntimeError):
        await handler.chat_completion(model="gpt-test", system="sys", user="usr")

    assert get_run_details().table_cost_complete is True


def _langchain_handler_module(monkeypatch, runnable_class):
    langchain_core_messages = ModuleType("langchain_core.messages")
    langchain_core_messages.HumanMessage = lambda content: SimpleNamespace(content=content)
    langchain_core_messages.SystemMessage = lambda content: SimpleNamespace(content=content)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", langchain_core_messages)

    langchain_core_runnables = ModuleType("langchain_core.runnables")
    langchain_core_runnables.Runnable = runnable_class
    monkeypatch.setitem(sys.modules, "langchain_core.runnables", langchain_core_runnables)

    langchain_openai = ModuleType("langchain_openai")
    langchain_openai.ChatOpenAI = type("ChatOpenAI", (), {})
    langchain_openai.AzureChatOpenAI = type("AzureChatOpenAI", (), {})
    monkeypatch.setitem(sys.modules, "langchain_openai", langchain_openai)

    # delitem (not pop) so teardown evicts the copy that was built against the fake langchain modules
    monkeypatch.delitem(sys.modules, "pr_agent.algo.ai_handlers.langchain_ai_handler", raising=False)
    langchain_handler = importlib.import_module("pr_agent.algo.ai_handlers.langchain_ai_handler")
    monkeypatch.setattr(langchain_handler, "get_settings", _FakeSettings)

    async def _fake_create_chat_async(self, deployment_id=None):
        return runnable_class()

    monkeypatch.setattr(langchain_handler.LangChainOpenAIHandler, "_create_chat_async", _fake_create_chat_async)
    return langchain_handler


@pytest.mark.asyncio
async def test_langchain_handler_call_that_fails_after_sending_makes_the_table_cost_a_lower_bound(monkeypatch):
    class _FailingRunnable:
        async def ainvoke(self, input):
            raise TimeoutError("read timed out")

    langchain_handler = _langchain_handler_module(monkeypatch, _FailingRunnable)
    init_run_details()
    handler = langchain_handler.LangChainOpenAIHandler()

    with pytest.raises(TimeoutError):
        await handler.chat_completion(model="gpt-test", system="sys", user="usr")

    assert get_run_details().table_cost_complete is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "expected_finish_reason"),
    [
        (None, "completed"),
        ({"finish_reason": "stop"}, "stop"),
        ({"finish_reason": "length"}, "length"),
        ({"stop_reason": "max_tokens"}, "length"),
        ({"finishReason": "MAX_TOKENS"}, "length"),
        ({"finish_reason": "max_output_tokens"}, "length"),
    ],
)
async def test_langchain_handler_records_successful_call_without_usage(monkeypatch, metadata, expected_finish_reason):
    class _FakeRunnable:
        async def ainvoke(self, input):
            return SimpleNamespace(content="hello", response_metadata=metadata)

    langchain_handler = _langchain_handler_module(monkeypatch, _FakeRunnable)
    init_run_details()
    handler = langchain_handler.LangChainOpenAIHandler()

    response = await handler.chat_completion(model="gpt-test", system="sys", user="usr")

    details = get_run_details()
    assert response == ("hello", expected_finish_reason)
    assert details.num_ai_calls == 1
    assert details.has_token_usage is False
