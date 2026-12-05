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


def _thread(author_id, path, line, resolved=False, body=AGENT_BODY, replies=(), note_id=1):
    notes = [{"id": note_id, "author": {"id": author_id}, "resolvable": True, "resolved": resolved, "body": body,
              "position": {"new_path": path, "new_line": line}}]
    notes += [{"id": 1000 + i, "author": {"id": 7}, "body": reply, "system": False}
              for i, reply in enumerate(replies)]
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


def test_review_passes_the_resolved_findings_and_the_ones_still_open(publish_output):
    provider = MagicMock()
    reviewer = _reviewer(provider)
    still_open = {"finding_id": "f2", "state": "ACTIVE", "path": "a.py", "line_start": 22}
    reviewer._review_state_result = MagicMock(resolved_ids=("f1",), state={"findings": [
        {"finding_id": "f1", "state": "RESOLVED", "path": "a.py", "line_start": 20},
        still_open,
    ]})
    reviewer._review_finding_previous_state = {"findings": [
        {"finding_id": "f1", "path": "a.py", "line_start": 20},
        {"finding_id": "f2", "path": "a.py", "line_start": 22},
    ]}

    reviewer._resolve_threads_of_addressed_findings()

    provider.resolve_threads_of_resolved_findings.assert_called_once_with(
        [{"finding_id": "f1", "path": "a.py", "line_start": 20}],
        [still_open, {"finding_id": "f2", "path": "a.py", "line_start": 22}])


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


MR_URL = "https://gitlab.example/group/repo/-/merge_requests/7"


def test_line_match_leaves_the_overlapping_thread_of_an_open_finding_open(monkeypatch):
    fixed_thread = _thread(50, "app.py", 21, note_id=11)
    open_thread = _thread(50, "app.py", 15, note_id=12)
    provider = _gitlab_with_threads([fixed_thread, open_thread], monkeypatch)

    count = provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "a", "path": "app.py", "line_start": 10, "line_end": 20}],
        [{"finding_id": "b", "state": "ACTIVE", "path": "app.py", "line_start": 15}])

    assert count == 1
    assert fixed_thread.resolved is True
    open_thread.save.assert_not_called()


def test_note_id_resolves_only_the_fixed_findings_own_thread(monkeypatch):
    fixed_thread = _thread(50, "app.py", 21, note_id=11)
    overlapping = _thread(50, "app.py", 15, note_id=12)
    provider = _gitlab_with_threads([fixed_thread, overlapping], monkeypatch)

    count = provider.resolve_threads_of_resolved_findings([{
        "finding_id": "a", "path": "app.py", "line_start": 10, "line_end": 20, "url": f"{MR_URL}#note_11"}])

    assert count == 1
    assert fixed_thread.resolved is True
    overlapping.save.assert_not_called()


@pytest.mark.parametrize("thread", [
    _thread(7, "app.py", 21, note_id=11),  # a person's note with that id
    _thread(50, "other.py", 21, note_id=11),  # PR-Agent's note on another file
    _thread(50, "app.py", 21, note_id=11, body="a plain note without PR-Agent markers"),
])
def test_note_id_match_keeps_the_author_marker_and_file_checks(monkeypatch, thread):
    provider = _gitlab_with_threads([thread], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings([{
        "finding_id": "a", "path": "app.py", "line_start": 20, "url": f"{MR_URL}#note_11"}]) == 0
    thread.save.assert_not_called()


def test_note_id_match_counts_a_thread_that_is_already_resolved(monkeypatch):
    swept = _thread(50, "app.py", 21, resolved=True, note_id=11)
    provider = _gitlab_with_threads([swept], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings([{
        "finding_id": "a", "path": "app.py", "line_start": 20, "url": f"{MR_URL}#note_11"}]) == 1
    swept.save.assert_not_called()


def test_a_url_without_a_note_id_falls_back_to_the_line_match(monkeypatch):
    thread = _thread(50, "app.py", 20, note_id=11)
    provider = _gitlab_with_threads([thread], monkeypatch)
    line_link = "https://gitlab.example/group/repo/-/blob/feature/app.py?ref_type=heads#L20"

    assert provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "a", "path": "app.py", "line_start": 20, "url": line_link}]) == 1
    assert thread.resolved is True


@pytest.mark.parametrize("open_url", [None, f"{MR_URL}#note_12"])
def test_open_finding_moved_by_a_push_keeps_its_thread_open(monkeypatch, open_url):
    fixed_thread = _thread(50, "app.py", 21, note_id=11)
    open_thread = _thread(50, "app.py", 15, note_id=12)
    provider = _gitlab_with_threads([fixed_thread, open_thread], monkeypatch)
    reviewer = _reviewer(provider)
    url = {"url": open_url} if open_url else {}
    reviewer._review_finding_previous_state = {"findings": [
        {"finding_id": "a", "state": "ACTIVE", "path": "app.py", "line_start": 10, "line_end": 20},
        {"finding_id": "b", "state": "ACTIVE", "path": "app.py", "line_start": 15, **url},
    ]}
    reviewer._review_state_result = MagicMock(resolved_ids=("a",), state={"findings": [
        {"finding_id": "a", "state": "RESOLVED", "path": "app.py", "line_start": 10, "line_end": 20},
        {"finding_id": "b", "state": "ACTIVE", "path": "app.py", "line_start": 23, **url},
    ]})

    reviewer._resolve_threads_of_addressed_findings()

    assert reviewer._resolved_finding_threads == 1
    assert fixed_thread.resolved is True
    open_thread.save.assert_not_called()


def test_thread_of_an_open_finding_note_stays_open_inside_a_fixed_range(monkeypatch):
    fixed_thread = _thread(50, "app.py", 21, note_id=11)
    open_thread = _thread(50, "app.py", 15, note_id=12)
    provider = _gitlab_with_threads([fixed_thread, open_thread], monkeypatch)

    count = provider.resolve_threads_of_resolved_findings(
        [{"finding_id": "a", "path": "app.py", "line_start": 10, "line_end": 20}],
        [{"finding_id": "b", "state": "ACTIVE", "path": "app.py", "line_start": 40, "url": f"{MR_URL}#note_12"}])

    assert count == 1
    assert fixed_thread.resolved is True
    open_thread.save.assert_not_called()


def test_a_note_id_without_its_discussion_does_not_fall_back_to_the_lines(monkeypatch):
    thread_on_the_lines = _thread(50, "app.py", 20, note_id=11)
    provider = _gitlab_with_threads([thread_on_the_lines], monkeypatch)

    assert provider.resolve_threads_of_resolved_findings([{
        "finding_id": "a", "path": "app.py", "line_start": 20, "url": f"{MR_URL}#note_99"}]) == 0
    thread_on_the_lines.save.assert_not_called()
