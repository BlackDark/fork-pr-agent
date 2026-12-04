"""PR-Agent mirrors the merge verdict in its GitLab reviewer state."""

from unittest.mock import MagicMock

import pytest
from gitlab import GitlabError

from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.config_security import is_repo_host_only_key
from pr_agent.git_providers.gitlab_provider import GitLabProvider

BOT_ID = 50


def _provider(reviewers=()):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = "group/repo"
    provider.id_mr = 6
    provider.mr = MagicMock()
    provider.mr.project_id = 390017
    provider.mr.iid = 6
    provider.mr.reviewers = [{"id": rid} for rid in reviewers]
    provider.gl = MagicMock()
    provider._get_own_user_id = MagicMock(return_value=BOT_ID)
    return provider


@pytest.mark.parametrize("verdict, state", [
    ("changes_required", "requested_changes"),
    ("needs_review", "reviewed"),
    ("no_concerns_found", "reviewed"),
])
def test_verdict_maps_to_reviewer_state(verdict, state):
    provider = _provider(reviewers=[BOT_ID])

    assert provider.set_own_reviewer_state(verdict) is True

    provider.gl.http_post.assert_called_once_with(
        "/projects/390017/merge_requests/6/draft_notes/bulk_publish", post_data={"reviewer_state": state})
    provider.mr.save.assert_not_called()


def test_pr_agent_adds_itself_as_reviewer_and_keeps_the_others():
    provider = _provider(reviewers=[7])

    provider.set_own_reviewer_state("changes_required")

    assert provider.mr.reviewer_ids == [7, BOT_ID]
    provider.mr.save.assert_called_once_with()


def test_unknown_verdict_changes_nothing():
    provider = _provider()

    assert provider.set_own_reviewer_state("approved") is False

    provider.gl.http_post.assert_not_called()


def test_api_error_is_reported_not_raised():
    provider = _provider(reviewers=[BOT_ID])
    provider.gl.http_post.side_effect = GitlabError("reviewer_state does not have a valid value")

    assert provider.set_own_reviewer_state("needs_review") is False


def test_unknown_own_user_changes_nothing():
    provider = _provider()
    provider._get_own_user_id.return_value = None

    assert provider.set_own_reviewer_state("changes_required") is False
    provider.mr.save.assert_not_called()


@pytest.fixture
def reviewer_settings(monkeypatch):
    monkeypatch.setitem(get_settings().config, "publish_output", True)

    def configure(enabled):
        monkeypatch.setitem(get_settings().gitlab, "reviewer_state_from_verdict", enabled)
    return configure


def _reviewer(verdict):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = MagicMock()
    reviewer._merge_recommendation_status = verdict
    return reviewer


def test_review_sets_the_state_when_enabled(reviewer_settings):
    reviewer_settings(True)
    reviewer = _reviewer("changes_required")

    reviewer._set_reviewer_state_from_verdict()

    reviewer.git_provider.set_own_reviewer_state.assert_called_once_with("changes_required")


@pytest.mark.parametrize("enabled, verdict", [(False, "changes_required"), ("false", "needs_review"), (True, None)])
def test_review_leaves_the_state_alone_when_off_or_without_verdict(reviewer_settings, enabled, verdict):
    reviewer_settings(enabled)
    reviewer = _reviewer(verdict)

    reviewer._set_reviewer_state_from_verdict()

    reviewer.git_provider.set_own_reviewer_state.assert_not_called()


def test_setting_is_host_only():
    assert is_repo_host_only_key("gitlab", "reviewer_state_from_verdict")


@pytest.mark.parametrize("state, gitlab_state", [("in_progress", "running"), ("review_failed", "failed")])
def test_progress_states_publish_as_commit_statuses(state, gitlab_state):
    provider = _provider()
    provider.mr.source_project_id = 9
    provider.get_pr_head_sha = MagicMock(return_value="abc")

    assert provider.publish_merge_recommendation_status(state) is True

    commit = provider.gl.projects.get.return_value.commits.get.return_value
    payload = commit.statuses.create.call_args.args[0]
    assert payload["state"] == gitlab_state
    assert payload["name"] == "PR Agent - Review"


@pytest.fixture
def status_settings(monkeypatch):
    monkeypatch.setitem(get_settings().config, "publish_output", True)

    def configure(verdict_status, progress_status):
        monkeypatch.setitem(get_settings().pr_reviewer, "publish_merge_recommendation_status", verdict_status)
        monkeypatch.setitem(get_settings().pr_reviewer, "publish_review_in_progress_status", progress_status)
    return configure


def test_progress_status_is_published_and_remembered(status_settings):
    status_settings(True, True)
    reviewer = _reviewer(None)
    reviewer._review_progress_status_published = False
    reviewer.git_provider.publish_merge_recommendation_status.return_value = True

    reviewer._publish_review_progress_status("in_progress")

    reviewer.git_provider.publish_merge_recommendation_status.assert_called_once_with("in_progress")
    assert reviewer._review_progress_status_published is True


@pytest.mark.parametrize("verdict_status, progress_status", [(True, False), (False, True), (False, False)])
def test_progress_status_needs_both_settings(status_settings, verdict_status, progress_status):
    status_settings(verdict_status, progress_status)
    reviewer = _reviewer(None)

    reviewer._publish_review_progress_status("in_progress")

    reviewer.git_provider.publish_merge_recommendation_status.assert_not_called()
