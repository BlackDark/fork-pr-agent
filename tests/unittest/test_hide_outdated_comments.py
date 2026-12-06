"""Outdated PR-Agent comments are hidden after a newer result, and nothing else is touched."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from starlette_context import request_cycle_context

from pr_agent.agent import pr_agent as pr_agent_module
from pr_agent.algo.comment_identity import PRCommandNoticeIdentity, PRReviewIdentity, PRStatusIdentity
from pr_agent.algo.run_details import record_command_failure
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

FAILURE = PRCommandNoticeIdentity.REVIEW_FAILURE.value
UNCHANGED = PRCommandNoticeIdentity.UNCHANGED_DIFF.value
AUTO_SKIP = PRCommandNoticeIdentity.AUTO_SKIP.value
STATUS = PRStatusIdentity.STATUS.value
BOT = "pr-agent-bot"


def _comment(comment_id, body, login=BOT, node_id=None, created_at=None):
    return SimpleNamespace(
        id=comment_id,
        body=body,
        node_id=node_id or f"node-{comment_id}",
        created_at=created_at,
        user=SimpleNamespace(login=login),
    )


def _is_bot_comment(comment):
    if comment.user.login is None:
        raise RuntimeError("author cannot be verified")
    return comment.user.login == BOT


def _github_provider(comments):
    provider = GithubProvider.__new__(GithubProvider)
    provider.get_issue_comments_newest_first = lambda: list(comments)
    provider.is_comment_authored_by_pr_agent = _is_bot_comment
    return provider


def _graphql_response(status=200, payload=None):
    return status, {}, json.dumps(payload if payload is not None else {})


def _minimized_nodes_response(node_ids, minimized=()):
    nodes = [{"id": node_id, "isMinimized": node_id in minimized} for node_id in node_ids]
    return _graphql_response(payload={"data": {"nodes": nodes}})


def _mutation_response():
    return _graphql_response(payload={"data": {"minimizeComment": {"minimizedComment": {"isMinimized": True}}}})


def _graphql_double(minimized=()):
    """Answer the minimized-state query and each minimizeComment mutation like GitHub does."""
    calls = []

    def post(query, variables=None):
        calls.append(variables)
        if "nodes(ids:" in query:
            return _minimized_nodes_response(variables["ids"], minimized)
        return _mutation_response()

    post.calls = calls
    return post


def _minimized_ids(post):
    return [variables["id"] for variables in post.calls if "id" in variables]


def test_github_minimizes_older_bot_failure_notices_and_keeps_the_newest_and_others():
    comments = [
        _comment(4, f"{FAILURE}\n\n## Failed to review PR", node_id="new-failure"),
        _comment(3, f"{FAILURE}\n\n## Failed to review PR", node_id="old-failure"),
        _comment(2, f"{FAILURE}\n\n## Failed to review PR", login="human", node_id="human-copy"),
        _comment(1, f"{PRReviewIdentity.REGULAR.value}\n\n## PR Reviewer Guide", node_id="persistent"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    hidden = provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE])

    assert hidden == 2
    assert sorted(_minimized_ids(post)) == ["new-failure", "old-failure"]


def test_github_keeps_only_the_newest_notice_unless_its_identity_is_retired():
    comments = [
        _comment(3, f"{UNCHANGED}\n\nNo changes", node_id="new-unchanged"),
        _comment(2, f"{UNCHANGED}\n\nNo changes", node_id="old-unchanged"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([UNCHANGED], set()) == 1
    assert _minimized_ids(post) == ["old-unchanged"]


def test_github_skips_comments_that_are_already_minimized():
    comments = [
        _comment(3, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(2, f"{FAILURE}\n\nold", node_id="already"),
        _comment(1, f"{FAILURE}\n\nolder", node_id="older"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double(minimized={"already"})
    provider._post_graphql = post

    hidden = provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE])

    assert hidden == 2
    assert sorted(_minimized_ids(post)) == ["new", "older"]


def test_github_keeps_comments_listed_in_keep_ids_visible():
    comments = [
        _comment(3, f"{STATUS}\n\nstatus", node_id="status-new"),
        _comment(2, f"{STATUS}\n\nstatus", node_id="status-old"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([STATUS], {2}, retired_identities=[STATUS]) == 1
    assert _minimized_ids(post) == ["status-new"]


def test_github_comments_whose_author_cannot_be_verified_are_skipped():
    comments = [
        _comment(2, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(1, f"{FAILURE}\n\nold", login=None, node_id="unverifiable"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 1
    assert _minimized_ids(post) == ["new"]


def test_github_retired_identity_alone_hides_every_comment_of_it():
    comments = [
        _comment(2, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(1, f"{FAILURE}\n\nold", node_id="old"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([], set(), retired_identities=[FAILURE]) == 2
    assert _minimized_ids(post) == ["new", "old"]


@pytest.mark.parametrize("candidate", [FAILURE, STATUS])
def test_github_leaves_comments_that_carry_another_identity_alone(candidate):
    comments = [
        _comment(2, f"## PR Reviewer Guide\n\n{PRReviewIdentity.REGULAR.value}\n\n{candidate}\n\nquoted",
                 node_id="persistent-review"),
        _comment(1, f"{candidate}\n\nnotice", node_id="notice"),
    ]
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([candidate], set(), retired_identities=[candidate]) == 1
    assert _minimized_ids(post) == ["notice"]


def test_github_skips_comments_without_a_node_id():
    comments = [
        _comment(3, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(2, f"{FAILURE}\n\nno node id"),
        _comment(1, f"{FAILURE}\n\nold", node_id="old"),
    ]
    comments[1].node_id = None
    del comments[0].node_id
    provider = _github_provider(comments)
    post = _graphql_double()
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 1
    assert post.calls[0] == {"ids": ["old"]}
    assert _minimized_ids(post) == ["old"]


def test_github_reads_the_minimized_state_in_batches_of_one_hundred():
    comments = [_comment(index, f"{FAILURE}\n\nnotice {index}", node_id=f"n{index}") for index in range(205, 0, -1)]
    provider = _github_provider(comments)
    post = _graphql_double(minimized={"n1"})
    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 204
    batches = [variables["ids"] for variables in post.calls if "ids" in variables]
    assert [len(batch) for batch in batches] == [100, 100, 5]
    assert [node_id for batch in batches for node_id in batch] == [comment.node_id for comment in comments]


def test_providers_without_hiding_report_zero_and_make_no_calls():
    provider = MagicMock(name="provider")

    assert GitProvider.hide_outdated_agent_comments(provider, [FAILURE], set(), retired_identities=[FAILURE]) == 0
    assert provider.mock_calls == []


def test_github_api_errors_are_logged_and_reported_as_zero_hidden():
    comments = [
        _comment(2, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(1, f"{FAILURE}\n\nold", node_id="old"),
    ]
    provider = _github_provider(comments)
    provider._post_graphql = MagicMock(side_effect=RuntimeError("boom"))

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 0


def test_github_mutation_error_does_not_stop_the_remaining_comments():
    comments = [
        _comment(3, f"{FAILURE}\n\nnew", node_id="new"),
        _comment(2, f"{FAILURE}\n\nfirst", node_id="first"),
        _comment(1, f"{FAILURE}\n\nsecond", node_id="second"),
    ]
    provider = _github_provider(comments)
    base = _graphql_double()

    def post(query, variables=None):
        if variables and variables.get("id") == "first":
            return _graphql_response(status=200, payload={"errors": [{"message": "denied"}]})
        return base(query, variables)

    provider._post_graphql = post

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 2
    assert _minimized_ids(base) == ["new", "second"]


def _gitlab_note(note_id, body, login_id=1, created_at="2026-12-01T13:47:00.000Z"):
    return SimpleNamespace(id=note_id, body=body, created_at=created_at, author={"id": login_id})


class _NotesDouble:
    """A MR notes manager that keeps each note's body, so a second run sees the first run's edits."""

    def __init__(self, notes):
        self.notes = {note.id: note for note in notes}
        self.updates = []

    def update(self, note_id, data):
        self.updates.append((note_id, data["body"]))
        self.notes[note_id].body = data["body"]


def _gitlab_provider(notes, own_user_id=1):
    provider = GitLabProvider.__new__(GitLabProvider)
    double = _NotesDouble(notes)
    provider.mr = SimpleNamespace(notes=double)
    provider.get_issue_comments_newest_first = lambda: [double.notes[note.id] for note in notes]
    provider._get_own_user_id = lambda: own_user_id
    return provider, double


def test_gitlab_collapses_each_notice_with_its_marker_first_and_is_idempotent():
    notes = [
        _gitlab_note(2, f"{FAILURE}\n\n## Failed to review PR\n\nnew", created_at="2026-12-01T14:00:00.000Z"),
        _gitlab_note(1, f"{FAILURE}\n\n## Failed to review PR\n\nold", created_at="2026-12-01T13:47:00.000Z"),
    ]
    provider, double = _gitlab_provider(notes)

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 2
    collapsed = double.notes[1].body
    assert collapsed.splitlines()[0] == FAILURE
    assert collapsed.splitlines()[1].startswith("<details><summary>")
    assert "13:47 UTC" in collapsed.splitlines()[1]
    assert "## Failed to review PR\n\nold" in collapsed
    assert collapsed.count(FAILURE) == 1

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 0
    assert len(double.updates) == 2
    assert double.notes[1].body == collapsed


def test_gitlab_leaves_a_human_note_with_the_marker_and_the_persistent_review_alone():
    notes = [
        _gitlab_note(3, f"{FAILURE}\n\nnew"),
        _gitlab_note(2, f"{FAILURE}\n\nhuman copy", login_id=99),
        _gitlab_note(1, f"{PRReviewIdentity.REGULAR.value}\n\n## PR Reviewer Guide"),
    ]
    provider, double = _gitlab_provider(notes)

    assert provider.hide_outdated_agent_comments([FAILURE], set()) == 0
    assert double.updates == []


def test_gitlab_update_error_is_logged_and_reported_as_zero_hidden():
    notes = [_gitlab_note(2, f"{FAILURE}\n\nnew"), _gitlab_note(1, f"{FAILURE}\n\nold")]
    provider, double = _gitlab_provider(notes)
    double.update = MagicMock(side_effect=RuntimeError("500"))
    provider.mr.notes = double

    assert provider.hide_outdated_agent_comments([FAILURE], set(), retired_identities=[FAILURE]) == 0


@pytest.fixture
def settings_snapshot():
    snapshot = snapshot_settings(["config.hide_outdated_comments", "config.publish_output"])
    get_settings().set("config.hide_outdated_comments", True)
    get_settings().set("config.publish_output", True)
    yield
    restore_settings(snapshot)


def _recording_provider():
    return MagicMock(name="provider")


def test_hide_is_skipped_without_api_calls_when_the_key_is_off(settings_snapshot):
    get_settings().set("config.hide_outdated_comments", False)
    provider = _recording_provider()

    pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider))

    assert provider.mock_calls == []


def test_hide_is_skipped_when_output_is_not_published(settings_snapshot):
    get_settings().set("config.publish_output", False)
    provider = _recording_provider()

    pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider))

    assert provider.mock_calls == []


def test_review_that_settled_the_notices_retires_failure_and_auto_skip_notices(settings_snapshot):
    provider = _recording_provider()
    with patch.object(pr_agent_module.status_comment, "status_mode", return_value="separate"):
        pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider, failure_notices_settled=True))

    identities, keep_ids = provider.hide_outdated_agent_comments.call_args.args
    assert set(identities) == {FAILURE, UNCHANGED, AUTO_SKIP}
    assert keep_ids == set()
    assert set(provider.hide_outdated_agent_comments.call_args.kwargs["retired_identities"]) == {FAILURE, AUTO_SKIP}


@pytest.mark.parametrize("command_attributes", [{}, {"failure_notices_settled": False}])
def test_command_that_did_not_settle_the_notices_only_keeps_the_newest_of_each(command_attributes, settings_snapshot):
    provider = _recording_provider()
    with patch.object(pr_agent_module.status_comment, "status_mode", return_value="separate"):
        pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider, **command_attributes))

    assert set(provider.hide_outdated_agent_comments.call_args.args[0]) == {FAILURE, UNCHANGED, AUTO_SKIP}
    assert provider.hide_outdated_agent_comments.call_args.kwargs["retired_identities"] == []


def test_review_mode_status_is_a_candidate_and_always_retired(settings_snapshot):
    provider = _recording_provider()
    with patch.object(pr_agent_module.status_comment, "status_mode", return_value="review"):
        pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider))

    identities = provider.hide_outdated_agent_comments.call_args.args[0]
    assert STATUS in identities
    assert provider.hide_outdated_agent_comments.call_args.kwargs["retired_identities"] == [STATUS]


def test_a_failing_provider_never_raises_into_the_command(settings_snapshot):
    provider = _recording_provider()
    provider.hide_outdated_agent_comments.side_effect = RuntimeError("provider down")

    pr_agent_module._hide_outdated_comments(SimpleNamespace(git_provider=provider))


def _retired_after(command):
    with patch.object(pr_agent_module.status_comment, "status_mode", return_value="separate"):
        pr_agent_module._hide_outdated_comments(command)
    return command.git_provider.hide_outdated_agent_comments.call_args.kwargs["retired_identities"]


def test_reviewer_retires_the_notices_only_once_it_removed_them(settings_snapshot):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = _recording_provider()
    assert _retired_after(reviewer) == []

    with patch.object(reviewer, "_review_failure_notice_managed", return_value=False):
        reviewer._remove_review_failure_notices()

    assert set(_retired_after(reviewer)) == {FAILURE, AUTO_SKIP}


class _FakeCommand:
    outcome = None

    def __init__(self, pr_url, args=None, ai_handler=None, **kwargs):
        self.git_provider = MagicMock(name="provider")

    async def run(self):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if self.outcome == "failed":
            record_command_failure()
            return None
        return self.outcome


@pytest.fixture
def hide_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "flush_telemetry", lambda: None)
    monkeypatch.setattr(pr_agent_module, "_hide_outdated_comments", calls.append)
    for name in ("review", "describe", "add_docs"):
        monkeypatch.setitem(pr_agent_module.command2class, name, _FakeCommand)
    return calls


@pytest.mark.parametrize(("action", "outcome", "hidden"), [
    ("review", None, True),
    ("describe", None, True),
    ("add_docs", True, True),
    ("review", "failed", False),
    ("review", RuntimeError("model down"), False),
    ("add_docs", False, False),
])
async def test_handle_request_hides_outdated_comments_only_after_a_successful_command(
        hide_calls, monkeypatch, action, outcome, hidden):
    monkeypatch.setattr(_FakeCommand, "outcome", outcome)
    with request_cycle_context({"settings": copy.deepcopy(get_settings())}):
        await pr_agent_module.PRAgent()._handle_request("https://example/pr/1", f"/{action}")

    assert len(hide_calls) == int(hidden)
    if hidden:
        assert isinstance(hide_calls[0], _FakeCommand)


def _editable_comment(comment_id, body, node_id):
    comment = _comment(comment_id, body, node_id=node_id)
    comment.edit = MagicMock()
    return comment


def _edit_provider(post):
    provider = _github_provider([])
    provider.max_comment_chars = 65000
    provider._post_graphql = post
    return provider


def test_github_edit_of_a_minimized_failure_notice_shows_it_again_with_one_call(settings_snapshot):
    post = MagicMock(return_value=_graphql_response(
        payload={"data": {"unminimizeComment": {"unminimizedComment": {"isMinimized": False}}}}))
    provider = _edit_provider(post)
    comment = _editable_comment(5, f"{FAILURE}\n\nold", node_id="failure-node")

    assert provider.edit_comment(comment, f"{FAILURE}\n\nnew failure") is None

    comment.edit.assert_called_once()
    post.assert_called_once()
    assert "unminimizeComment" in post.call_args.args[0]
    assert post.call_args.args[1] == {"id": "failure-node"}


def test_github_edit_of_an_ordinary_comment_makes_no_graphql_call():
    post = MagicMock()
    provider = _edit_provider(post)
    review = _editable_comment(6, f"{PRReviewIdentity.REGULAR.value}\n\n## PR Reviewer Guide", node_id="review-node")

    provider.edit_comment(review, f"{PRReviewIdentity.REGULAR.value}\n\n## PR Reviewer Guide v2")

    review.edit.assert_called_once()
    post.assert_not_called()


@pytest.mark.parametrize("failure", [
    RuntimeError("boom"),
    "errors",
])
def test_github_unminimize_error_is_logged_and_the_edit_still_succeeds(failure, settings_snapshot):
    if failure == "errors":
        post = MagicMock(return_value=_graphql_response(payload={"errors": [{"message": "denied"}]}))
    else:
        post = MagicMock(side_effect=failure)
    provider = _edit_provider(post)
    comment = _editable_comment(7, f"{FAILURE}\n\nold", node_id="failure-node")

    with patch("pr_agent.git_providers.github_provider.get_logger") as logger:
        assert provider.edit_comment(comment, f"{FAILURE}\n\nnew failure") is None

    comment.edit.assert_called_once()
    logger.return_value.warning.assert_called_once()


@pytest.mark.parametrize("disabled", [False, "false"])
def test_github_edit_makes_no_graphql_call_when_hiding_is_off(disabled, settings_snapshot):
    get_settings().set("config.hide_outdated_comments", disabled)
    post = MagicMock()
    provider = _edit_provider(post)
    comment = _editable_comment(8, f"{FAILURE}\n\nold", node_id="failure-node")

    assert provider.edit_comment(comment, f"{FAILURE}\n\nnew failure") is None

    comment.edit.assert_called_once()
    post.assert_not_called()
