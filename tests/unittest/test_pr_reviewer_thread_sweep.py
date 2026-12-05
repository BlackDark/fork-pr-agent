"""/review resolves PR-Agent's fixed and outdated inline threads even when it posts nothing new.

The provider sweeps before publishing inline findings, so a re-review with no new findings used
to leave threads open after their fix landed. The review now sweeps on its own.
"""

from unittest.mock import MagicMock, patch

import pytest

from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings


def _reviewer(provider):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://gitlab.example/group/repo/-/merge_requests/1"
    return reviewer


@pytest.fixture
def publish_output(monkeypatch):
    monkeypatch.setitem(get_settings().config, "publish_output", True)


def test_sweep_runs_both_cleanups(publish_output):
    provider = MagicMock()

    _reviewer(provider)._sweep_own_inline_threads()

    provider.resolve_outdated_inline_threads.assert_called_once_with()
    provider.reconcile_code_suggestion_threads.assert_called_once_with()


def test_a_failing_cleanup_does_not_stop_the_other_or_the_review(publish_output):
    provider = MagicMock()
    provider.resolve_outdated_inline_threads.side_effect = RuntimeError("discussions unavailable")

    _reviewer(provider)._sweep_own_inline_threads()

    provider.reconcile_code_suggestion_threads.assert_called_once_with()


def test_providers_without_cleanup_are_skipped(publish_output):
    provider = object()

    _reviewer(provider)._sweep_own_inline_threads()


def test_outdated_sweep_scans_discussions_once_per_head(monkeypatch):
    from pr_agent.git_providers.gitlab_provider import GitLabProvider

    monkeypatch.setitem(get_settings().gitlab, "resolve_outdated_inline_threads", True)
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_mr = 1
    provider.mr = MagicMock()
    provider.mr.discussions.list.return_value = []
    provider._get_own_user_id = MagicMock(return_value=50)
    provider._cleanup_command_head = MagicMock(return_value="head-sha")

    provider.resolve_outdated_inline_threads()
    provider.resolve_outdated_inline_threads()

    provider.mr.discussions.list.assert_called_once()
    provider._cleanup_command_head.return_value = "new-head"
    provider.resolve_outdated_inline_threads()
    assert provider.mr.discussions.list.call_count == 2


@pytest.mark.parametrize("inline_key_issues", [True, False])
def test_review_without_new_findings_still_sweeps_inline_threads(monkeypatch, inline_key_issues):
    from tests.unittest.test_pr_reviewer_finding_state import _reviewer as _state_reviewer
    from tests.unittest.test_pr_reviewer_finding_state import _settings

    _settings(monkeypatch)
    monkeypatch.setitem(get_settings().pr_reviewer, "inline_key_issues", inline_key_issues)
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = []
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _state_reviewer(provider)

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": []}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="No major issues detected"),
    ):
        reviewer._prepare_pr_review()

    provider.reconcile_code_suggestion_threads.assert_called_once_with()
    provider.resolve_outdated_inline_threads.assert_called_once_with()
    provider.publish_code_suggestions.assert_not_called()


def test_review_with_publish_output_off_does_not_touch_threads(monkeypatch):
    from tests.unittest.test_pr_reviewer_finding_state import _reviewer as _state_reviewer
    from tests.unittest.test_pr_reviewer_finding_state import _settings

    _settings(monkeypatch)
    monkeypatch.setitem(get_settings().config, "publish_output", False)
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = []
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _state_reviewer(provider)

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": []}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="No major issues detected"),
    ):
        reviewer._prepare_pr_review()

    provider.reconcile_code_suggestion_threads.assert_not_called()
    provider.resolve_outdated_inline_threads.assert_not_called()


def _gitlab_with_threads(threads, monkeypatch, enabled=True):
    from pr_agent.git_providers.gitlab_provider import GitLabProvider

    monkeypatch.setitem(get_settings().gitlab, "auto_resolve_fixed_inline_threads", enabled)
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_mr = 7
    provider.mr = MagicMock()
    provider.mr.discussions.list.return_value = threads
    provider._get_own_user_id = MagicMock(return_value=50)
    return provider


AGENT_BODY = "**SQL Injection**\n\nx\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->"


def _thread(author_id, path, line, resolved=False, body=AGENT_BODY, replies=()):
    notes = [{"id": 1, "author": {"id": author_id}, "resolvable": True, "resolved": resolved, "body": body,
              "position": {"new_path": path, "new_line": line}}]
    notes += [{"id": 2 + i, "author": {"id": 7}, "body": reply, "system": False} for i, reply in enumerate(replies)]
    thread = MagicMock()
    thread.attributes = {"notes": notes}
    return thread


def test_threads_of_addressed_findings_are_resolved_even_with_human_replies(monkeypatch):
    replied = _thread(50, "tools/a.py", 20, replies=["would a parameterized query fix this?"])
    untouched_line = _thread(50, "tools/a.py", 9)
    still_open = _thread(50, "tools/a.py", 22)
    provider = _gitlab_with_threads([replied, untouched_line, still_open], monkeypatch)

    count = provider.resolve_threads_of_resolved_findings([
        {"finding_id": "f1", "path": "tools/a.py", "line_start": 20},
        {"finding_id": "f2", "path": "tools/a.py", "line_start": 9},
    ])

    assert count == 2
    assert replied.resolved is True and untouched_line.resolved is True
    still_open.save.assert_not_called()


@pytest.mark.parametrize("thread", [
    _thread(7, "tools/a.py", 20),  # a person's thread on the same line
    _thread(7, "tools/a.py", 20, resolved=True),
    _thread(50, "tools/a.py", 20, body="a plain note without PR-Agent markers"),
    _thread(50, "tools/a.py", 9, resolved=True),  # PR-Agent's resolved thread on another line
])
def test_other_threads_on_the_line_stay_untouched(monkeypatch, thread):
    provider = _gitlab_with_threads([thread], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "f1", "path": "tools/a.py", "line_start": 20}]) == 0
    thread.save.assert_not_called()


def test_thread_an_earlier_sweep_resolved_counts_as_resolved(monkeypatch):
    swept = _thread(50, "tools/a.py", 20, resolved=True)
    unrelated = _thread(50, "tools/a.py", 30)
    provider = _gitlab_with_threads([swept, unrelated], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "f1", "path": "tools/a.py", "line_start": 20}]) == 1
    swept.save.assert_not_called()
    unrelated.save.assert_not_called()


def test_finding_based_resolution_follows_the_auto_resolve_setting(monkeypatch):
    thread = _thread(50, "tools/a.py", 20)
    provider = _gitlab_with_threads([thread], monkeypatch, enabled=False)

    assert provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "f1", "path": "tools/a.py", "line_start": 20}]) == 0
    provider.mr.discussions.list.assert_not_called()


def test_review_passes_the_previous_state_of_resolved_findings(publish_output):
    provider = MagicMock()
    reviewer = _reviewer(provider)
    reviewer._review_state_result = MagicMock(resolved_ids=("f1",))
    reviewer._review_finding_previous_state = {"findings": [
        {"finding_id": "f1", "path": "a.py", "line_start": 20},
        {"finding_id": "f2", "path": "a.py", "line_start": 22},
    ]}

    reviewer._resolve_threads_of_addressed_findings()

    provider.resolve_threads_of_resolved_findings.assert_called_once_with(
        [{"finding_id": "f1", "path": "a.py", "line_start": 20}])


def test_review_without_resolved_findings_resolves_nothing(publish_output):
    provider = MagicMock()
    reviewer = _reviewer(provider)
    reviewer._review_state_result = MagicMock(resolved_ids=())
    reviewer._review_finding_previous_state = {"findings": []}

    reviewer._resolve_threads_of_addressed_findings()

    provider.resolve_threads_of_resolved_findings.assert_not_called()


def test_a_range_finding_matches_a_thread_anchored_after_its_last_line(monkeypatch):
    anchored_after = _thread(50, "tools/a.py", 22)
    unrelated = _thread(50, "tools/a.py", 30)
    provider = _gitlab_with_threads([anchored_after, unrelated], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "f1", "path": "tools/a.py", "line_start": 16, "line_end": 21}]) == 1
    assert anchored_after.resolved is True
    unrelated.save.assert_not_called()
