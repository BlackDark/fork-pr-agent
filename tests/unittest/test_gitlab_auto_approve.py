"""Tests for the GitLab auto-approval path (issue #4698).

The approval is pinned to the reviewed head and target revision, skipped when the
merge request moved after it was read, and withdrawn through the merge request
unapprove endpoint.
"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import gitlab

import pr_agent.git_providers.gitlab_provider as gp


def _mr(head_sha="aaa111", start_sha="start111", target_branch="main"):
    return Mock(
        diff_refs={"head_sha": head_sha, "start_sha": start_sha},
        target_branch=target_branch,
    )


def make_provider(reviewed_sha="aaa111", current_sha="aaa111",
                  start_sha="start111", target_branch="main"):
    provider = gp.GitLabProvider.__new__(gp.GitLabProvider)
    provider._diff_head_sha = reviewed_sha
    provider.mr = _mr(reviewed_sha, start_sha, target_branch)
    provider.gl = Mock()
    provider.approval_handle = provider.gl.projects.get.return_value.mergerequests.get.return_value
    provider._get_merge_request = Mock(return_value=_mr(current_sha, start_sha, target_branch))
    return provider


def test_auto_approve_pins_the_reviewed_head_sha():
    provider = make_provider()

    assert provider.auto_approve(body="verdict: no_concerns_found") is True
    provider.approval_handle.approve.assert_called_once_with(sha="aaa111")


def test_auto_approve_skips_when_no_reviewed_sha_to_pin():
    provider = gp.GitLabProvider.__new__(gp.GitLabProvider)
    provider.mr = Mock()
    provider.gl = Mock()
    provider._get_merge_request = Mock()

    assert provider.auto_approve() is False
    provider.gl.projects.get.assert_not_called()
    provider._get_merge_request.assert_not_called()


def test_auto_approve_skips_when_head_moved():
    provider = make_provider(current_sha="bbb222")

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_not_called()


def test_auto_approve_skips_when_the_target_branch_moved():
    provider = make_provider()
    provider._get_merge_request = Mock(return_value=_mr("aaa111", target_branch="release"))

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_not_called()


def test_auto_approve_skips_when_the_target_advanced():
    provider = make_provider()
    provider._get_merge_request = Mock(return_value=_mr("aaa111", start_sha="start999"))

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_not_called()


def test_auto_approve_withdraws_when_a_push_lands_during_approval():
    provider = make_provider()
    provider._get_merge_request = Mock(side_effect=[_mr("aaa111"), _mr("bbb222")])

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_called_once_with(sha="aaa111")
    provider.approval_handle.unapprove.assert_called_once()


def test_auto_approve_withdraws_when_a_retarget_lands_during_approval():
    provider = make_provider()
    provider._get_merge_request = Mock(
        side_effect=[_mr("aaa111"), _mr("aaa111", target_branch="release")])

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_called_once_with(sha="aaa111")
    provider.approval_handle.unapprove.assert_called_once()


def test_auto_approve_withdraws_when_the_recheck_fails():
    provider = make_provider()
    provider._get_merge_request = Mock(side_effect=[_mr("aaa111"), gp.GitlabError("bad gateway")])

    assert provider.auto_approve() is False
    provider.approval_handle.approve.assert_called_once_with(sha="aaa111")
    provider.approval_handle.unapprove.assert_called_once()


def test_auto_approve_reports_provider_errors():
    provider = make_provider()
    provider.approval_handle.approve.side_effect = gp.GitlabError("approvals disabled")

    assert provider.auto_approve() is False


def test_revoke_auto_approval_unapproves_the_merge_request():
    provider = make_provider()

    assert provider.revoke_auto_approval("stale") is True
    provider.approval_handle.unapprove.assert_called_once()


def test_revoke_auto_approval_skips_when_this_account_has_not_approved():
    provider = make_provider()
    provider._get_own_user_id = Mock(return_value=7)
    provider.mr.approvals.get.return_value = SimpleNamespace(
        approved_by=[{"user": {"id": 8}}]
    )

    assert provider.revoke_auto_approval("stale") is True
    provider.approval_handle.unapprove.assert_not_called()


def test_revoke_auto_approval_unapproves_this_accounts_approval():
    provider = make_provider()
    provider._get_own_user_id = Mock(return_value=7)
    provider.mr.approvals.get.return_value = SimpleNamespace(
        approved_by=[{"user": {"id": 7}}]
    )

    assert provider.revoke_auto_approval("stale") is True
    provider.approval_handle.unapprove.assert_called_once()


def test_revoke_auto_approval_reports_provider_errors():
    provider = make_provider()
    provider.approval_handle.unapprove.side_effect = gp.GitlabError("not approved")

    assert provider.revoke_auto_approval("stale") is False


def test_enable_auto_approval_is_repo_host_only():
    from pr_agent.config_security import is_repo_host_only_key

    assert is_repo_host_only_key("config", "enable_auto_approval") is True


class _Response:
    status_code = 200
    headers = {"Content-Type": "application/json"}
    encoding = "utf-8"
    reason = "OK"
    url = "https://example.invalid"
    links = {}

    def __init__(self, body):
        self.text = json.dumps(body)
        self.content = self.text.encode()
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        return None


def _provider_on_a_real_client(reviewed_sha="aaa111"):
    """Answer approve and unapprove with the short approval body GitLab returns, without description or branches."""

    def http_request(method, path, **kwargs):
        if path.endswith(("/approve", "/unapprove")):
            return _Response({"id": 7, "iid": 7, "project_id": 1, "approved": path.endswith("/approve")})
        if path.endswith("/approvals"):
            return _Response({"approved_by": []})
        return _Response({"id": 7, "iid": 7, "project_id": 1})

    client = gitlab.Gitlab("https://example.invalid", private_token="token")
    client.http_request = http_request
    provider = gp.GitLabProvider.__new__(gp.GitLabProvider)
    provider.gl = client
    provider._diff_head_sha = reviewed_sha
    provider.mr = client.projects.get(1, lazy=True).mergerequests.get(7, lazy=True)
    provider.mr._update_attrs({"id": 7, "iid": 7, "project_id": 1, "description": "d", "source_branch": "feat/x",
                               "diff_refs": {"head_sha": reviewed_sha, "start_sha": "start111"},
                               "target_branch": "main"})
    provider._get_merge_request = Mock(return_value=_mr(reviewed_sha))
    return provider


def test_withdrawing_an_approval_keeps_the_merge_request_details_for_the_rest_of_the_run():
    provider = _provider_on_a_real_client()

    assert provider.revoke_auto_approval("a new review started") is True

    assert provider.mr.description == "d"
    assert provider.mr.source_branch == "feat/x"


def test_approving_keeps_the_merge_request_details_for_the_rest_of_the_run():
    provider = _provider_on_a_real_client()

    assert provider.auto_approve() is True

    assert provider.mr.description == "d"
    assert provider.mr.source_branch == "feat/x"
