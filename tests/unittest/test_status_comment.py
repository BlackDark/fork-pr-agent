"""One editable status comment per pull request, with MR-wide token totals."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pr_agent.algo import status_comment as sc
from pr_agent.algo.comment_identity import comment_carries_other_identity
from pr_agent.config_loader import get_settings


class _Provider:
    """In-memory provider: notes are dicts, the bot's notes carry author id 50."""

    def __init__(self, notes=()):
        self.notes = [dict(note) for note in notes]
        self.created = 0
        self.edited = 0

    def supports_comment_editing(self):
        return True

    def get_issue_comments_newest_first(self):
        return list(reversed(self.notes))

    @staticmethod
    def _get_comment_body(comment):
        return comment["body"]

    def is_comment_authored_by_pr_agent(self, comment):
        return comment["author"] == 50

    def publish_comment(self, body):
        self.created += 1
        self.notes.append({"body": body, "author": 50})

    def edit_comment(self, comment, body):
        self.edited += 1
        comment["body"] = body


def _status_bodies(provider):
    return [n["body"] for n in provider.notes if sc.STATUS_IDENTITY in n["body"]]


def test_first_command_creates_one_status_comment_and_later_ones_edit_it():
    provider = _Provider()

    sc.update(provider, lambda s: sc.mark_running(s, "review"))
    sc.update(provider, lambda s: sc.record_result(s, "review", True, 3800, 1100, 1, "anthropic/claude-sonnet-5-5"))
    sc.update(provider, lambda s: sc.mark_running(s, "ask"))
    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 1500, 600, 1, "anthropic/claude-haiku-5-5"))

    assert provider.created == 1
    assert provider.edited == 3
    [body] = _status_bodies(provider)
    assert "5,300 in / 1,700 out (7,000 total) in 2 AI call(s)" in body
    assert "✅ Last: `/ask`" in body


def test_running_command_is_shown_until_its_result_arrives():
    provider = _Provider()

    sc.update(provider, lambda s: sc.mark_running(s, "describe"))

    [body] = _status_bodies(provider)
    assert "⏳ Running `/describe`" in body


def test_failed_command_is_marked_and_still_counted():
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(s, "review", False, 100, 0, 1, ""))

    [body] = _status_bodies(provider)
    assert "❌ Last: `/review`" in body
    assert sc.parse_state(body)["totals"]["input"] == 100
    assert sc.parse_state(body)["totals"]["calls"] == 1


def test_a_status_marker_from_another_user_is_not_reused():
    forged = sc.render(sc.record_result(sc.parse_state(""), "review", True, 10**9, 0, 1, ""))
    provider = _Provider([{"body": forged, "author": 7}])

    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 10, 5, 1, ""))

    assert provider.created == 1
    own = [n for n in provider.notes if n["author"] == 50]
    assert sc.parse_state(own[0]["body"])["totals"]["input"] == 10


@pytest.mark.parametrize("body", ["", "no marker", "<!-- pr-agent-status-state:!!!-->", None])
def test_broken_or_missing_state_starts_fresh(body):
    assert sc.parse_state(body)["totals"] == {"input": 0, "output": 0, "calls": 0}


def test_state_marker_hides_values_that_could_close_the_html_comment():
    state = sc.record_result(sc.parse_state(""), "ask", True, 1, 1, 1, "model --> injected")
    body = sc.render(state)

    marker = body[body.rfind("<!-- pr-agent-status-state:"):]
    assert marker.count("-->") == 1
    assert sc.parse_state(body)["commands"][-1]["model"] == "model --> injected"


def test_history_keeps_the_last_twenty_commands():
    state = sc.parse_state("")
    for _ in range(25):
        state = sc.record_result(state, "ask", True, 1, 1, 1, "")

    assert len(state["commands"]) == 20
    assert state["totals"]["calls"] == 25


def test_provider_errors_never_reach_the_command():
    provider = MagicMock()
    provider.supports_comment_editing.return_value = True
    provider.get_issue_comments_newest_first.side_effect = RuntimeError("notes unavailable")

    sc.update(provider, lambda s: sc.mark_running(s, "review"))


def test_providers_without_editing_get_no_status_comment():
    provider = MagicMock()
    provider.supports_comment_editing.return_value = False

    sc.update(provider, lambda s: sc.mark_running(s, "review"))

    provider.publish_comment.assert_not_called()


def test_status_comment_is_not_mistaken_for_another_persistent_comment():
    body = sc.render(sc.parse_state(""))

    assert comment_carries_other_identity(body, "<!-- pr-agent:review:full -->")


@pytest.mark.parametrize("enabled, publish, expected", [
    (True, True, True), ("true", True, True), (True, False, False), (False, True, False),
])
def test_status_comment_setting(monkeypatch, enabled, publish, expected):
    monkeypatch.setitem(get_settings().config, "status_comment", enabled)
    monkeypatch.setitem(get_settings().config, "publish_output", publish)

    assert sc.status_comment_enabled() is expected


@pytest.mark.asyncio
async def test_agent_tracks_a_command_in_the_status_comment(monkeypatch):
    import pr_agent.agent.pr_agent as agent_module

    provider = _Provider()
    monkeypatch.setitem(get_settings().config, "status_comment", True)
    monkeypatch.setitem(get_settings().config, "publish_output", True)
    monkeypatch.setattr(agent_module, "get_git_provider_with_context", lambda _url: provider)
    monkeypatch.setattr(agent_module, "apply_repo_settings", lambda _url: None)

    seen_running = []

    class _Command:
        def __init__(self, *_args, **_kwargs):
            pass

        async def run(self):
            seen_running.append("⏳ Running `/describe`" in _status_bodies(provider)[0])
            from pr_agent.algo.run_details import add_token_usage
            add_token_usage({"prompt_tokens": 1200, "completion_tokens": 300})
            return True

    monkeypatch.setitem(agent_module.command2class, "describe", _Command)

    result = await agent_module.PRAgent(ai_handler=SimpleNamespace).handle_request("https://x/-/merge_requests/1",
                                                                                  "/describe")

    assert result is True
    assert seen_running == [True]
    [body] = _status_bodies(provider)
    assert "✅ Last: `/describe`" in body
    assert "1,200 in / 300 out" in body


def test_a_comment_argument_cannot_toggle_the_status_comment():
    from pr_agent.algo.cli_args import CliArgs

    assert CliArgs.validate_user_args(["--config.status_comment"])[0] is False


PRICED = {"anthropic/claude-sonnet-5-5": {"input": 2, "output": 10}}


def test_priced_commands_show_cost_per_row_and_a_total(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(
        s, "review", True, 4410, 1102, 1, "anthropic/claude-sonnet-5-5", cost_usd=Decimal("0.01984")))
    sc.update(provider, lambda s: sc.record_result(
        s, "ask", True, 1000, 100, 1, "anthropic/claude-sonnet-5-5", cost_usd=Decimal("0.003")))

    [body] = _status_bodies(provider)
    assert "| $0.003 |" in body
    assert "| $0.02 |" in body
    assert "in 2 AI call(s) · ≈ $0.02" in body


def test_command_without_a_price_shows_n_a_and_makes_the_total_a_lower_bound(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(
        s, "review", True, 100, 10, 1, "anthropic/claude-sonnet-5-5", cost_usd=Decimal("0.0004")))
    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 100, 10, 1, "openai/unknown"))

    [body] = _status_bodies(provider)
    assert "| n/a |" in body
    assert "· ≥ $0.0004" in body


def test_empty_price_table_renders_no_cost(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", {})
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(s, "review", True, 100, 10, 1, "m"))

    [body] = _status_bodies(provider)
    assert "$" not in body
    assert "Cost" not in body


def test_state_written_before_costs_existed_still_renders_with_prices(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    legacy = {"version": 1, "running": None, "commands": [
        {"command": "review", "ok": True, "at": "2026-01-01 00:00 UTC", "input": 100, "output": 10, "model": "m"},
    ], "totals": {"input": 100, "output": 10, "calls": 1}}
    state = sc.parse_state(sc._encode_state(legacy))

    body = sc.render(sc.record_result(state, "ask", True, 1, 1, 1, "m", cost_usd=Decimal("0.5")))

    assert "· ≥ $0.50" in body
    assert "| n/a |" in body


@pytest.mark.parametrize("cost, text", [
    (Decimal(0), "$0.00"), (Decimal("0.01984"), "$0.02"), (Decimal("1.5"), "$1.50"),
    (Decimal("0.000412"), "$0.0004"), (Decimal("0.0009999"), "$0.0010"), (Decimal("5E-7"), "$0.0000005"),
    (Decimal("1E+1"), "$10.00"),
])
def test_cost_formatting_keeps_one_significant_digit(cost, text):
    assert sc._format_cost(cost) == text


def test_partly_priced_command_shows_n_a_but_adds_its_priced_part_to_the_lower_bound(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(
        s, "review", True, 200, 20, 2, "anthropic/claude-sonnet-5-5", partial_cost_usd=Decimal("0.0004")))

    [body] = _status_bodies(provider)
    assert "| n/a |" in body
    assert "· ≥ $0.0004" in body


def test_status_result_of_a_command_with_one_unpriced_call_keeps_the_priced_call_in_the_total(monkeypatch):
    from pr_agent.agent.pr_agent import _record_status_result
    from pr_agent.algo.run_details import init_run_details, record_ai_call

    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    init_run_details()
    record_ai_call({"prompt_tokens": 100, "completion_tokens": 0}, model="anthropic/claude-sonnet-5-5")
    record_ai_call({"prompt_tokens": 100, "completion_tokens": 0}, model="openai/unknown")
    provider = _Provider()

    _record_status_result(provider, "review")

    [body] = _status_bodies(provider)
    assert "| n/a |" in body
    assert "· ≥ $0.0002" in body


@pytest.mark.parametrize("prices", ['{"anthropic/claude-sonnet-5-5": {"input": 2, "output": 10}}', 5, True])
def test_price_table_that_is_not_a_table_shows_no_cost_and_warns(monkeypatch, prices):
    monkeypatch.setitem(get_settings().config, "model_prices", prices)
    logger = MagicMock()
    monkeypatch.setattr(sc, "get_logger", lambda: logger)

    body = sc.render(sc.record_result(sc.parse_state(""), "review", True, 100, 10, 1, "m", cost_usd=Decimal(1)))

    assert "$" not in body
    assert "Cost" not in body
    logger.warning.assert_called_once()


def test_state_with_a_negative_total_cost_is_rejected():
    state = sc.record_result(sc.parse_state(""), "review", True, 100, 10, 1, "m", cost_usd=Decimal(1))
    state["totals"]["cost"] = "-10"

    assert sc.parse_state(sc._encode_state(state)) == sc.parse_state("")
