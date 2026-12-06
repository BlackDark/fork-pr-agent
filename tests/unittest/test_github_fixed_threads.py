"""GitHub resolves PR-Agent's own review threads of findings a later review marked as fixed."""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pr_agent.algo.inline_comment_dedup import InlineCommentStore
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.github_provider import GithubProvider

AGENT_BODY = "**SQL Injection**\n\nx\n\n<!-- pr-agent-key-issue-location: a1b2c3d4e5f6 -->"
BOT = {"__typename": "Bot", "login": "pr-agent"}
PR_URL = "https://github.com/o/r/pull/9"
CONFIG_TOML = Path(__file__).resolve().parents[2] / "pr_agent/settings/configuration.toml"


def _finding(comment_id):
    return {"finding_id": f"f{comment_id}", "path": "a.py", "line_start": 3,
            "url": f"{PR_URL}#discussion_r{comment_id}"}


def _thread(thread_id, comment_id, author=BOT, resolved=False, body=AGENT_BODY, resolved_by=None):
    root = {"fullDatabaseId": str(comment_id), "body": body, "author": author}
    return {"id": thread_id, "isResolved": resolved, "resolvedBy": resolved_by, "comments": {"nodes": [root]}}


def _page(threads, next_cursor=None):
    return 200, {}, json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": {
        "pageInfo": {"hasNextPage": next_cursor is not None, "endCursor": next_cursor},
        "nodes": threads,
    }}}}})


def _graphql_double(pages, failing_threads=()):
    """Answer the review thread pages in order and each resolveReviewThread mutation like GitHub does."""
    calls = []
    resolved = []

    def post(query, variables=None):
        calls.append(variables)
        if "resolveReviewThread" in query:
            if variables["id"] in failing_threads:
                return 200, {}, json.dumps({"errors": [{"type": "FORBIDDEN"}]})
            resolved.append(variables["id"])
            return 200, {}, json.dumps({"data": {"resolveReviewThread": {"thread": {"isResolved": True}}}})
        page = pages[sum(1 for call in calls if "cursor" in call) - 1]
        return page

    post.calls = calls
    post.resolved = resolved
    return post


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setitem(get_settings().github, "auto_resolve_fixed_inline_threads", True)


def _provider(post):
    provider = GithubProvider.__new__(GithubProvider)
    provider.repo = "o/r"
    provider.pr_num = 9
    provider.github_user_id = "pr-agent[bot]"
    provider._deployment_type = lambda: "app"
    provider._post_graphql = post
    return provider


def test_resolves_the_own_thread_of_a_fixed_finding(enabled):
    post = _graphql_double([_page([_thread("T1", 101), _thread("T2", 102)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 1
    assert post.resolved == ["T1"]


def test_counts_an_own_thread_that_is_already_resolved(enabled):
    post = _graphql_double([_page([_thread("T1", 101, resolved=True)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 1
    assert post.resolved == []


@pytest.mark.parametrize("thread", [
    _thread("T1", 101, author={"__typename": "User", "login": "alice"}),
    _thread("T1", 101, author={"__typename": "User", "login": "pr-agent"}),  # a person named like the app slug
    _thread("T1", 101, author=None),
    _thread("T1", 101, body="a note without PR-Agent's location marker"),
])
def test_threads_not_opened_by_pr_agent_stay_open(enabled, thread):
    post = _graphql_double([_page([thread])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 0
    assert post.resolved == []


def test_findings_still_open_do_not_change_the_exact_url_match(enabled):
    post = _graphql_double([_page([_thread("T1", 101), _thread("T2", 102)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)], [_finding(102)]) == 1
    assert post.resolved == ["T1"]


def test_own_thread_of_another_comment_stays_open(enabled):
    post = _graphql_double([_page([_thread("T2", 102)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 0
    assert post.resolved == []


def test_follows_pagination_to_find_the_thread(enabled):
    post = _graphql_double([_page([_thread("T2", 102)], next_cursor="c1"), _page([_thread("T1", 101)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 1
    assert [call["cursor"] for call in post.calls if "cursor" in call] == [None, "c1"]
    assert post.resolved == ["T1"]


def test_graphql_errors_return_the_count_so_far_without_raising(enabled):
    error_page = (200, {}, json.dumps({"errors": [{"type": "RATE_LIMITED"}]}))
    post = _graphql_double([_page([_thread("T1", 101), _thread("T3", 103)], next_cursor="c1"), error_page],
                           failing_threads={"T3"})

    count = _provider(post).resolve_threads_of_resolved_findings([_finding(101), _finding(103), _finding(104)])

    assert count == 1
    assert post.resolved == ["T1"]


def test_findings_without_a_thread_url_resolve_nothing(enabled):
    post = MagicMock()
    finding = {"finding_id": "f1", "path": "a.py", "line_start": 3}

    assert _provider(post).resolve_threads_of_resolved_findings([finding, {**finding, "url": f"{PR_URL}#L3"}]) == 0
    post.assert_not_called()


def test_resolution_is_off_by_default(monkeypatch):
    shipped = tomllib.loads(CONFIG_TOML.read_text(encoding="utf-8"))["github"]["auto_resolve_fixed_inline_threads"]
    monkeypatch.setitem(get_settings().github, "auto_resolve_fixed_inline_threads", shipped)
    post = MagicMock()

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 0
    post.assert_not_called()


@pytest.mark.parametrize("configured, expected", [("true", 1), ("false", 0)])
def test_resolution_reads_the_setting_as_a_string(monkeypatch, configured, expected):
    monkeypatch.setitem(get_settings().github, "auto_resolve_fixed_inline_threads", configured)
    post = _graphql_double([_page([_thread("T1", 101)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == expected
    assert post.resolved == (["T1"] if expected else [])


def test_a_null_thread_node_is_skipped(enabled):
    post = _graphql_double([_page([None, _thread("T1", 101)])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding(101)]) == 1
    assert post.resolved == ["T1"]


def test_matches_a_comment_id_beyond_53_bits(enabled):
    post = _graphql_double([_page([_thread("T1", "9007199254740992"), _thread("T2", "9007199254740993")])])

    assert _provider(post).resolve_threads_of_resolved_findings([_finding("9007199254740993")]) == 1
    assert post.resolved == ["T2"]


def test_review_reports_the_threads_github_resolved(enabled):
    post = _graphql_double([_page([_thread("T1", 101)])])
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = _provider(post)
    reviewer._review_state_result = MagicMock(resolved_ids=("f101",))
    reviewer._review_finding_previous_state = {"findings": [_finding(101), _finding(102)]}

    reviewer._resolve_threads_of_addressed_findings()

    assert reviewer._resolved_finding_threads == 1


def _dedup_store(post, comment_ids):
    provider = _provider(post)
    provider.pr = SimpleNamespace(get_comments=lambda: [
        SimpleNamespace(id=comment_id, body=f"x\n\n<!-- pr-agent-dedup: {comment_id:012x} -->")
        for comment_id in comment_ids])
    return InlineCommentStore(provider)


def test_finding_whose_thread_pr_agent_resolved_can_be_posted_again(enabled):
    post = _graphql_double([_page([
        _thread("T1", 101, resolved=True, resolved_by=BOT),
        _thread("T2", 102, resolved=True, resolved_by={"__typename": "User", "login": "alice"}),
        _thread("T3", 103),
        _thread("T4", 104, author={"__typename": "User", "login": "alice"}, resolved=True, resolved_by=BOT),
    ])])

    store = _dedup_store(post, [101, 102, 103, 104])

    assert not store.seen(f"{101:012x}")
    assert all(store.seen(f"{comment_id:012x}") for comment_id in (102, 103, 104))


def test_resolved_threads_keep_suppressing_when_resolution_is_off():
    post = MagicMock()

    store = _dedup_store(post, [101])

    assert store.seen(f"{101:012x}")
    post.assert_not_called()


def test_resolved_threads_keep_suppressing_when_the_thread_query_fails(enabled):
    post = _graphql_double([(200, {}, json.dumps({"errors": [{"type": "RATE_LIMITED"}]}))])

    store = _dedup_store(post, [101])

    assert store.seen(f"{101:012x}")
