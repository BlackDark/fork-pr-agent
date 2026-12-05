from decimal import Decimal

import pytest

from pr_agent.algo.model_prices import price_call
from pr_agent.algo.run_details import get_run_details, init_run_details, record_ai_call
from pr_agent.config_loader import get_settings

PRICES = {
    "anthropic/claude-haiku-5-5": {
        "input": 0.10, "output": 0.50, "cache_read": 0.01,
        "above_tokens": 100000, "input_above": 0.50, "output_above": 2.50, "cache_read_above": 0.05,
    },
    "anthropic/claude-sonnet-5-5": {"input": "2.0", "output": 10, "cache_read": "0.10"},
}


def test_sonnet_call_is_priced_from_prompt_and_completion_tokens():
    assert price_call("anthropic/claude-sonnet-5-5", 4410, 1102, 0, PRICES) == Decimal("0.01984")


def test_call_above_the_tier_threshold_uses_the_above_rates():
    cost = price_call("anthropic/claude-haiku-5-5", 120000, 1000, 0, PRICES)

    assert cost == Decimal("0.06") + Decimal("0.0025")


def test_call_at_or_below_the_threshold_uses_base_rates():
    cost = price_call("anthropic/claude-haiku-5-5", 99999, 0, 0, PRICES)

    assert cost == Decimal(99999) * Decimal("0.10") / Decimal(1_000_000)


def test_cache_reads_are_billed_at_cache_read_and_not_again_as_input():
    cost = price_call("anthropic/claude-sonnet-5-5", 10000, 0, 8000, PRICES)

    assert cost == Decimal("0.004") + Decimal("0.0008")


def test_cache_reads_above_the_tier_use_the_above_cache_rate():
    cost = price_call("anthropic/claude-haiku-5-5", 120000, 0, 100000, PRICES)

    assert cost == Decimal("0.01") + Decimal("0.005")


def test_unknown_model_has_no_price():
    assert price_call("openai/gpt-x", 100, 100, 0, PRICES) is None


def test_short_model_name_matches_a_provider_prefixed_key():
    assert price_call("claude-sonnet-5-5", 4410, 1102, 0, PRICES) == Decimal("0.01984")


def test_ambiguous_short_name_has_no_price():
    prices = {"a/claude-x": {"input": 1, "output": 1}, "b/claude-x": {"input": 2, "output": 2}}

    assert price_call("claude-x", 10, 10, 0, prices) is None


@pytest.mark.parametrize("entry", [
    {"input": 1},
    {"input": "not a number", "output": 1},
    {"input": 1, "output": 1, "above_tokens": 100, "input_above": "x"},
    {"input": 1, "output": 1, "cache_read": True},
])
def test_malformed_entry_has_no_price(entry):
    assert price_call("m", 10, 10, 0, {"m": entry}) is None


def test_recorded_call_adds_its_table_price_to_the_run(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICES)
    init_run_details()

    record_ai_call({"prompt_tokens": 4410, "completion_tokens": 1102}, model="anthropic/claude-sonnet-5-5")

    details = get_run_details()
    assert details.table_cost_usd == Decimal("0.01984")
    assert details.table_cost_complete is True


def test_one_unpriced_call_marks_the_run_incomplete(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICES)
    init_run_details()

    record_ai_call({"prompt_tokens": 100, "completion_tokens": 0}, model="anthropic/claude-sonnet-5-5")
    record_ai_call({"prompt_tokens": 100, "completion_tokens": 0}, model="openai/unknown")

    details = get_run_details()
    assert details.table_cost_complete is False
    assert details.table_cost_usd == Decimal("0.0002")


def test_call_without_usage_cannot_be_priced(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICES)
    init_run_details()

    record_ai_call(None, model="anthropic/claude-sonnet-5-5")

    assert get_run_details().table_cost_complete is False


def test_a_comment_argument_cannot_set_model_prices():
    from pr_agent.algo.cli_args import CliArgs

    assert CliArgs.validate_user_args(["--config.model_prices"])[0] is False


def test_empty_price_table_prices_nothing(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", {})
    init_run_details()

    record_ai_call({"prompt_tokens": 100, "completion_tokens": 100}, model="anthropic/claude-sonnet-5-5")

    details = get_run_details()
    assert details.table_cost_usd == Decimal(0)
    assert details.table_cost_complete is False


def test_cache_reads_without_a_cache_price_use_the_tiered_input_rate():
    prices = {"m": {"input": 0.10, "output": 0.50, "above_tokens": 100000, "input_above": 0.50}}

    assert price_call("m", 120000, 0, 100000, prices) == Decimal("0.06")


def test_explicit_cache_price_without_an_above_rate_keeps_its_base_value_above_the_tier():
    prices = {"m": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "above_tokens": 100000, "input_above": 0.50}}

    assert price_call("m", 120000, 0, 100000, prices) == Decimal("0.01") + Decimal("0.001")


def test_prompt_exactly_at_the_threshold_uses_base_rates():
    assert price_call("anthropic/claude-haiku-5-5", 100000, 0, 0, PRICES) == Decimal("0.01")


def test_zero_rates_price_a_call_at_zero():
    assert price_call("m", 1000, 1000, 0, {"m": {"input": 0, "output": 0}}) == Decimal(0)


@pytest.mark.parametrize("rate", [-1, "-0.5", "NaN", "inf", float("nan"), float("inf")])
def test_negative_or_non_finite_rate_has_no_price(rate):
    assert price_call("m", 10, 10, 0, {"m": {"input": rate, "output": 1}}) is None
    assert price_call("m", 10, 10, 0, {"m": {"input": 1, "output": 1, "cache_read": rate}}) is None


def test_negative_token_counts_count_as_zero():
    prices = {"m": {"input": 1, "output": 1, "cache_read": 1}}

    assert price_call("m", -100, -100, -100, prices) == Decimal(0)
    assert price_call("m", 1000, -5, 0, prices) == Decimal("0.001")


def test_cache_reads_beyond_the_prompt_are_capped_at_the_prompt():
    assert price_call("anthropic/claude-sonnet-5-5", 1000, 0, 5000, PRICES) == Decimal("0.0001")


@pytest.mark.parametrize("above_tokens", ["lots", -1, True, "NaN"])
def test_malformed_tier_threshold_has_no_price(above_tokens):
    prices = {"m": {"input": 1, "output": 1, "above_tokens": above_tokens, "input_above": 2}}

    assert price_call("m", 10, 10, 0, prices) is None


@pytest.mark.parametrize("usage", [{}, {"total_tokens": 100}, {"prompt_tokens": 0, "completion_tokens": 0}])
def test_usage_without_token_counts_cannot_be_priced(monkeypatch, usage):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICES)
    init_run_details()

    record_ai_call(usage, model="anthropic/claude-sonnet-5-5")

    details = get_run_details()
    assert details.table_cost_complete is False
    assert details.table_cost_usd == Decimal(0)
