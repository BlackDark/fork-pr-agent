"""One editable status comment per pull request, with MR-wide token totals."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pr_agent.algo import status_comment as sc
from pr_agent.algo.comment_identity import PRReviewIdentity, comment_carries_other_identity, comment_matches_identity
from pr_agent.algo.review_finding_state import serialize_review_state
from pr_agent.algo.status_render import encode_state, format_cost
from pr_agent.config_loader import get_settings


@pytest.fixture(autouse=True)
def separate_status_comment(monkeypatch):
    monkeypatch.setitem(get_settings().config, "status_comment_mode", "separate")


class _Provider:
    """In-memory provider: notes are dicts, the bot's notes carry author id 50."""

    def __init__(self, notes=()):
        self.notes = [dict(note) for note in notes]
        self.created = 0
        self.edited = 0
        self.publish_kwargs = []

    def supports_comment_editing(self):
        return True

    def get_issue_comments_newest_first(self):
        return list(reversed(self.notes))

    @staticmethod
    def _get_comment_body(comment):
        return comment["body"]

    def is_comment_authored_by_pr_agent(self, comment):
        return comment["author"] == 50

    def publish_comment(self, body, **kwargs):
        self.created += 1
        self.publish_kwargs.append(kwargs)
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
    assert CliArgs.validate_user_args(["--config.status_comment_mode=separate"])[0] is False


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
    state = sc.parse_state(encode_state(legacy))

    body = sc.render(sc.record_result(state, "ask", True, 1, 1, 1, "m", cost_usd=Decimal("0.5")))

    assert "· ≥ $0.50" in body
    assert "| n/a |" in body


def test_command_without_ai_calls_shows_no_cost_and_keeps_the_total_exact(monkeypatch):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    provider = _Provider()

    sc.update(provider, lambda s: sc.record_result(
        s, "review", True, 4410, 1102, 1, "anthropic/claude-sonnet-5-5", cost_usd=Decimal("0.01984")))
    sc.update(provider, lambda s: sc.record_result(s, "review", False, 0, 0, 0, None, cost_usd=Decimal(0)))

    [body] = _status_bodies(provider)
    assert "| 0 / 0 | – | – |" in body
    assert "$0.00" not in body
    assert "in 1 AI call(s) · ≈ $0.02" in body


def test_status_result_of_a_command_that_called_no_model_shows_no_cost(monkeypatch):
    from pr_agent.agent.pr_agent import _record_status_result
    from pr_agent.algo.run_details import init_run_details

    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    init_run_details()
    provider = _Provider()

    _record_status_result(provider, "review")

    [body] = _status_bodies(provider)
    assert "| 0 / 0 | – | – |" in body
    assert "· ≈ $0.00" in body


@pytest.mark.parametrize("entry, cost_cell", [
    ({"input": 0, "output": 0, "model": "", "cost": "0"}, "| – |"),
    ({"input": 100, "output": 10, "model": "m", "cost": "0.5"}, "| $0.50 |"),
    ({"input": 0, "output": 0, "model": "", "cost": None}, "| n/a |"),
])
def test_rows_written_before_calls_were_stored_derive_whether_a_model_was_called(monkeypatch, entry, cost_cell):
    monkeypatch.setitem(get_settings().config, "model_prices", PRICED)
    legacy = {"version": 1, "running": None, "commands": [
        {"command": "review", "ok": True, "at": "2026-01-01 00:00 UTC", **entry},
    ], "totals": {"input": entry["input"], "output": entry["output"], "calls": 0, "cost": "0.5",
                  "cost_complete": True}}

    body = sc.render(sc.parse_state(encode_state(legacy)))

    [row] = [line for line in body.splitlines() if line.startswith("| `/review` |")]
    assert row.endswith(cost_cell)


def test_review_mode_row_without_a_model_shows_a_dash(review_mode):
    state = sc.record_result(sc.parse_state(""), "review", False, 0, 0, 0, None, cost_usd=Decimal(0))

    body = sc.apply_to_review_body(_review_body(), state, show_cost=True)

    assert "| `/review` | – | 0 / 0 | – |" in body
    assert "| **Total** |  | **0** | **≈ $0.00** |" in body


@pytest.mark.parametrize("cost, text", [
    (Decimal(0), "$0.00"), (Decimal("0.01984"), "$0.02"), (Decimal("1.5"), "$1.50"),
    (Decimal("0.000412"), "$0.0004"), (Decimal("0.0009999"), "$0.0010"), (Decimal("5E-7"), "$0.0000005"),
    (Decimal("1E+1"), "$10.00"),
])
def test_cost_formatting_keeps_one_significant_digit(cost, text):
    assert format_cost(cost) == text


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

    assert sc.parse_state(encode_state(state)) == sc.parse_state("")


class _ReviewProvider(_Provider):
    def is_supported(self, capability):
        return capability in ("gfm_markdown", "get_issue_comments")

    def supports_review_finding_state(self):
        return True

    def should_publish_review_as_thread(self):
        return False


@pytest.fixture
def review_mode(monkeypatch):
    monkeypatch.setitem(get_settings().config, "status_comment_mode", "review")
    monkeypatch.setitem(get_settings().config, "publish_output", True)
    monkeypatch.setitem(get_settings().config, "status_comment", True)
    monkeypatch.setitem(get_settings().pr_reviewer, "compact_layout", True)
    monkeypatch.setitem(get_settings().pr_reviewer, "persistent_comment", True)


REVIEW_STATE = serialize_review_state({"schema_version": 1, "findings": [], "last_run": {}})


def _review_body(findings="Looks fine."):
    return (f"#### PR Reviewer Guide · [`abc1234`](https://x/commit/abc)\n\n{PRReviewIdentity.REGULAR.value}\n\n"
            f"> [!TIP]\n> **No concerns found**\n\n{findings}\n\n{REVIEW_STATE}\n")


def _review_bodies(provider):
    return [n["body"] for n in provider.notes if PRReviewIdentity.REGULAR.value in n["body"]]


def test_apply_puts_the_alert_below_the_identity_and_the_history_before_the_state_markers(review_mode):
    state = sc.record_result(sc.parse_state(""), "review", True, 4410, 1102, 1, "claude-sonnet-5-5")
    state = sc.mark_running(state, "describe")

    body = sc.apply_to_review_body(_review_body(), state, show_cost=False)

    assert body.index(PRReviewIdentity.REGULAR.value) < body.index("> [!NOTE]") < body.index("No concerns found")
    state_marker = body.index("<!-- pr-agent-status-state:")
    assert body.index("Run history: 5,512 tokens") < state_marker < body.index(REVIEW_STATE)
    assert body.rstrip().endswith(REVIEW_STATE)


def test_applying_the_status_block_twice_gives_the_same_body(review_mode):
    state = sc.mark_running(sc.record_result(sc.parse_state(""), "review", True, 100, 10, 1, "m"), "ask")
    once = sc.apply_to_review_body(_review_body(), state, show_cost=False)

    assert sc.apply_to_review_body(once, state, show_cost=False) == once


def test_a_later_apply_replaces_what_an_earlier_one_wrote(review_mode):
    first = sc.mark_running(sc.parse_state(""), "review")
    second = sc.record_result(first, "review", True, 100, 10, 1, "m")

    rewritten = sc.apply_to_review_body(sc.apply_to_review_body(_review_body(), first, show_cost=False),
                                        second, show_cost=False)

    assert rewritten == sc.apply_to_review_body(_review_body(), second, show_cost=False)


def test_cost_appears_only_with_a_price_table(review_mode):
    state = sc.record_result(sc.parse_state(""), "review", True, 4410, 1102, 1, "claude-sonnet-5-5",
                             cost_usd=Decimal("0.01984"))
    state = sc.record_result(state, "ask", True, 100, 10, 1, "unknown-model")

    priced = sc.apply_to_review_body(_review_body(), state, show_cost=True)
    tokens_only = sc.apply_to_review_body(_review_body(), state, show_cost=False)

    assert "| Cost |" in priced and "| n/a |" in priced
    assert "Run history: 5,622 tokens · ≥ $0.02" in priced
    assert "$" not in tokens_only and "Cost" not in tokens_only
    assert "Run history: 5,622 tokens" in tokens_only


def test_review_rewrite_keeps_the_history_rows_from_before(review_mode):
    provider = _ReviewProvider()
    sc.update(provider, lambda s: sc.record_result(s, "describe", True, 1903, 397, 1, "claude-haiku-5-5"))
    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 50, 5, 1, "m"))

    rewritten = sc.apply_to_review_body(_review_body("New findings."), sc.read_review_status(provider),
                                        show_cost=False)
    provider.notes = [{"body": rewritten, "author": 50}]

    body = provider.notes[0]["body"]
    assert "`/describe`" in body and "`/ask`" in body
    assert sc.parse_state(body)["totals"]["input"] == 1953
    assert "New findings." in body


def test_running_command_in_review_mode_edits_the_review_comment_and_creates_nothing(review_mode):
    provider = _ReviewProvider([{"body": _review_body(), "author": 50}])

    sc.update(provider, lambda s: sc.mark_running(s, "review"))

    assert provider.created == 0
    assert provider.edited == 1
    [body] = _review_bodies(provider)
    assert "> [!NOTE]" in body
    assert "Running `/review`" in body


def test_finished_command_removes_the_running_alert_and_keeps_the_review(review_mode):
    provider = _ReviewProvider([{"body": _review_body("Keep me."), "author": 50}])
    sc.update(provider, lambda s: sc.mark_running(s, "review"))

    sc.update(provider, lambda s: sc.record_result(s, "review", True, 4410, 1102, 1, "claude-sonnet-5-5"))

    [body] = _review_bodies(provider)
    assert "> [!NOTE]" not in body
    assert "Keep me." in body
    assert "Run history: 5,512 tokens" in body


def test_failed_command_shows_a_caution_alert(review_mode):
    provider = _ReviewProvider([{"body": _review_body(), "author": 50}])
    sc.update(provider, lambda s: sc.mark_running(s, "review"))

    sc.update(provider, lambda s: sc.record_result(s, "review", False, 100, 0, 1, ""))

    [body] = _review_bodies(provider)
    assert "> [!CAUTION]" in body
    assert "> [!NOTE]" not in body


def test_describe_creates_one_comment_and_the_following_review_edits_it(review_mode):
    provider = _ReviewProvider()

    sc.update(provider, lambda s: sc.mark_running(s, "describe"))
    sc.update(provider, lambda s: sc.record_result(s, "describe", True, 1903, 397, 1, "claude-haiku-5-5"))

    assert provider.created == 1
    [first] = _review_bodies(provider)
    assert first.startswith("#### PR Reviewer Guide\n")
    assert "Run history" in first

    provider.notes[0]["body"] = sc.apply_to_review_body(_review_body(), sc.read_review_status(provider),
                                                        show_cost=False)
    sc.update(provider, lambda s: sc.mark_running(s, "review"))
    sc.update(provider, lambda s: sc.record_result(s, "review", True, 4410, 1102, 1, "claude-sonnet-5-5"))

    assert provider.created == 1
    assert len(provider.notes) == 1
    assert "`/describe`" in provider.notes[0]["body"]


def test_status_state_of_another_user_is_ignored_in_review_mode(review_mode):
    forged = sc.apply_to_review_body(_review_body(), sc.record_result(
        sc.parse_state(""), "review", True, 10**9, 0, 1, ""), show_cost=False)
    provider = _ReviewProvider([{"body": forged, "author": 7}])

    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 10, 5, 1, ""))

    assert provider.created == 1
    assert sc.read_review_status(provider)["totals"]["input"] == 10


def test_history_is_dropped_first_when_the_comment_is_too_long(review_mode):
    state = sc.parse_state("")
    for _ in range(12):
        state = sc.record_result(state, "ask", True, 1, 1, 1, "m")
    base = _review_body("x" * 400)
    full = sc.apply_to_review_body(base, state, show_cost=False)
    limit = len(full) - 1

    fitted = sc.apply_to_review_body(base, state, show_cost=False, max_chars=limit)

    assert len(fitted) <= limit
    assert 0 < fitted.count("| `/ask` |") <= 10
    assert sc.parse_state(fitted)["totals"]["calls"] == 12
    assert REVIEW_STATE in fitted


def test_review_publish_keeps_the_status_block_it_finds_in_the_comment(review_mode):
    from pr_agent.commands.pr_reviewer import PRReviewer

    provider = _ReviewProvider()
    sc.update(provider, lambda s: sc.record_result(s, "describe", True, 1903, 397, 1, "claude-haiku-5-5"))
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer._status_block = True

    body = reviewer._persistent_review_body(_review_body("New findings."))

    assert "New findings." in body
    assert "`/describe`" in body
    assert sc.parse_state(body)["totals"]["input"] == 1903


def test_unknown_status_mode_falls_back_to_separate(monkeypatch):
    monkeypatch.setitem(get_settings().config, "status_comment_mode", "inline")

    assert sc.status_mode(_ReviewProvider()) == "separate"


def test_review_mode_needs_the_review_comment_to_hold_the_status(monkeypatch, review_mode):
    monkeypatch.setitem(get_settings().pr_reviewer, "persistent_comment", False)

    assert sc.status_mode(_ReviewProvider()) == "separate"


class _GitlabThreadProvider(_ReviewProvider):
    def should_publish_review_as_thread(self):
        return True


@pytest.mark.parametrize(("provider_class", "kwargs"), [
    (_ReviewProvider, {}),
    (_GitlabThreadProvider, {"as_thread": True}),
])
def test_status_creates_the_review_comment_as_the_reviewer_would(review_mode, provider_class, kwargs):
    provider = provider_class()

    sc.update(provider, lambda s: sc.mark_running(s, "review"))

    assert provider.publish_kwargs == [kwargs]


def test_a_finding_quoting_the_review_state_marker_stays_whole(review_mode):
    quoted = "The diff adds `<!-- pr-agent-review-state` to a template."
    body = (f"#### PR Reviewer Guide\n\n{PRReviewIdentity.REGULAR.value}\n\n{quoted}\n\nMore text.\n")
    state = sc.record_result(sc.parse_state(""), "review", True, 100, 10, 1, "m")

    applied = sc.apply_to_review_body(body, state, show_cost=False)

    assert f"{quoted}\n\nMore text." in applied
    assert applied.index("More text.") < applied.index("Run history")
    assert applied.rstrip().endswith(encode_state(state))


@pytest.mark.parametrize("commands", [
    ["bad"],
    [{"command": "review", "input": "100"}],
    [{"command": "review", "output": -1}],
    [{"command": "review", "calls": -1}],
    [{"command": "review", "at": 5}],
    [{"command": "review", "model": None}],
    [{"command": "review", "cost": "cheap"}],
])
def test_a_corrupted_command_entry_starts_fresh(commands):
    corrupted = {**sc.parse_state(""), "commands": commands}

    assert sc.parse_state(encode_state(corrupted)) == sc.parse_state("")


def test_review_mode_overwrites_a_corrupted_status_state(review_mode):
    corrupted = {**sc.parse_state(""), "commands": [{"command": "review", "input": "100"}]}
    provider = _ReviewProvider([{"body": f"{_review_body()}\n\n{encode_state(corrupted)}", "author": 50}])

    sc.update(provider, lambda s: sc.record_result(s, "ask", True, 10, 5, 1, "m"))

    [body] = _review_bodies(provider)
    assert [entry["command"] for entry in sc.parse_state(body)["commands"]] == ["ask"]


def test_review_publish_keeps_the_review_when_the_status_block_cannot_render(review_mode, monkeypatch):
    from pr_agent.algo import status_render
    from pr_agent.commands.pr_reviewer import PRReviewer

    def broken(*_args, **_kwargs):
        raise ValueError("broken status")

    monkeypatch.setattr(status_render, "apply_to_review_body", broken)
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = _ReviewProvider()
    reviewer._status_block = True

    assert reviewer._persistent_review_body(_review_body()) == _review_body()


def test_a_crlf_body_is_rewritten_like_its_lf_form(review_mode):
    state = sc.mark_running(sc.record_result(sc.parse_state(""), "review", True, 100, 10, 1, "m"), "ask")
    lf = sc.apply_to_review_body(_review_body(), state, show_cost=False)
    crlf = lf.replace("\n", "\r\n")

    rewritten = sc.apply_to_review_body(crlf, state, show_cost=False)

    assert rewritten == lf
    assert sc.apply_to_review_body(rewritten, state, show_cost=False) == rewritten
    assert comment_matches_identity(rewritten, PRReviewIdentity.REGULAR.value)
    assert PRReviewIdentity.REGULAR.value in rewritten.splitlines()[:5]
    assert rewritten.count("> [!NOTE]") == 1


def test_a_full_comment_drops_the_history_then_the_oldest_commands(review_mode):
    state = sc.parse_state("")
    for index in range(12):
        state = sc.record_result(state, f"ask{index}", True, 1, 1, 1, "m")
    base = _review_body()
    limit = len(base) + len(encode_state(state)) - 50

    fitted = sc.apply_to_review_body(base, state, show_cost=False, max_chars=limit)

    kept = sc.parse_state(fitted)
    assert len(fitted) <= limit
    assert "Run history" not in fitted
    assert 0 < len(kept["commands"]) < 12
    assert kept["commands"][-1]["command"] == "ask11"
    assert kept["totals"]["calls"] == 12
    assert fitted.rstrip().endswith(REVIEW_STATE)


def test_review_mode_is_off_when_the_review_is_a_check_run(monkeypatch, review_mode):
    class _CheckRunProvider(_ReviewProvider):
        def _publish_check_run(self, text, name):
            return True

    monkeypatch.setitem(get_settings().github, "publish_as_check_run", True)

    assert sc.status_mode(_CheckRunProvider()) == "separate"
    assert sc.status_mode(_ReviewProvider()) == "review"
