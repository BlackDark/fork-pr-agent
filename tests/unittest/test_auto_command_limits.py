"""Automatic commands are skipped on oversized PRs, and on PRs by ignored authors, with one visible notice.

Comment commands are not gated, and title, label and branch exclusions stay silent.
"""

from types import SimpleNamespace
from unittest import mock

import httpx
import pytest

from pr_agent.algo.auto_command_limits import exceeded_limits
from pr_agent.algo.comment_identity import PRCommandNoticeIdentity
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.servers import github_app, gitlab_webhook
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

MARKER = PRCommandNoticeIdentity.AUTO_SKIP.value
MR_URL = "https://gitlab.example.com/org/repo/-/merge_requests/7"
PR_URL = "https://api.github.com/repos/org/repo/pulls/7"
SETTING_KEYS = [
    "CONFIG.AUTO_COMMANDS_MAX_FILES",
    "CONFIG.AUTO_COMMANDS_MAX_CHANGED_LINES",
    "CONFIG.AUTO_COMMANDS_SKIP_NOTICE",
    "CONFIG.IGNORE_PR_AUTHORS",
    "CONFIG.IGNORE_PR_TITLE",
    "CONFIG.IGNORE_PR_LABELS",
    "GITLAB.URL",
    "GITHUB_APP.FEEDBACK_ON_DRAFT_PR",
    "CONFIG.DISABLE_AUTO_FEEDBACK",
]


def _files(count, lines_per_file=1):
    return [SimpleNamespace(filename=f"f{i}.py", num_plus_lines=lines_per_file, num_minus_lines=0)
            for i in range(count)]


class FakeProvider(GitProvider):
    """Records the comments a PR would carry and serves its diff; the persistent-comment logic is GitProvider's."""

    def __init__(self, files):
        self.files = files
        self.comments = []

    def get_diff_files(self):
        return self.files

    def get_issue_comments(self):
        return list(self.comments)

    def publish_comment(self, pr_comment, *args, **kwargs):
        comment = {"id": len(self.comments) + 1, "body": pr_comment}
        self.comments.append(comment)
        return comment

    def edit_comment(self, comment, body):
        comment["body"] = body if isinstance(body, str) else str(body)
        return True

    def get_latest_commit_url(self):
        return ""

    def get_comment_url(self, comment):
        return f"comment-{comment['id']}"

    def is_supported(self, capability):
        return False

    def notices(self):
        return [c["body"] for c in self.comments if MARKER in c["body"]]


# The abstract surface is irrelevant here: only the diff and comment calls above are exercised.
FakeProvider.__abstractmethods__ = frozenset()


class RecordingAgent:
    def __init__(self):
        self.commands = []

    async def handle_request(self, api_url, command, notify=None):
        self.commands.append(command)
        return True


@pytest.fixture
def settings():
    snapshot = snapshot_settings(SETTING_KEYS)
    settings = get_settings()
    settings.set("CONFIG.AUTO_COMMANDS_MAX_FILES", 100)
    settings.set("CONFIG.AUTO_COMMANDS_MAX_CHANGED_LINES", 3000)
    settings.set("CONFIG.AUTO_COMMANDS_SKIP_NOTICE", True)
    settings.set("CONFIG.IGNORE_PR_AUTHORS", [])
    settings.set("CONFIG.IGNORE_PR_TITLE", [])
    settings.set("CONFIG.IGNORE_PR_LABELS", [])
    settings.set("CONFIG.DISABLE_AUTO_FEEDBACK", False)
    yield settings
    restore_settings(snapshot)


@pytest.fixture
def provider(settings, monkeypatch):
    """The provider every auto-skip path reaches, whether through the GitLab, GitHub or shared helpers."""
    fake = FakeProvider(_files(2))
    monkeypatch.setattr("pr_agent.git_providers.get_git_provider_with_context", lambda **_: fake)
    monkeypatch.setattr("pr_agent.git_providers.get_git_provider", lambda: lambda url: fake)
    return fake


# ---------------------------------------------------------------- pure limit check


@pytest.mark.parametrize("files,max_files,max_lines,expected", [
    (_files(2), 100, 3000, None),
    (_files(101), 100, 3000, {"files": 101, "max_files": 100, "lines": 101, "max_lines": 3000}),
    (_files(1, lines_per_file=3001), 100, 3000,
     {"files": 1, "max_files": 100, "lines": 3001, "max_lines": 3000}),
    (_files(500), 0, 0, None),
    (_files(1, lines_per_file=10**6), 0, 0, None),
])
def test_exceeded_limits_reports_only_a_limit_that_is_passed(files, max_files, max_lines, expected):
    assert exceeded_limits(files, max_files, max_lines) == expected


def test_uncountable_lines_do_not_trigger_the_line_limit():
    unmeasured = [SimpleNamespace(filename="big.bin", num_plus_lines=-1, num_minus_lines=-1)]

    assert exceeded_limits(unmeasured, 100, 3000) is None


def test_unavailable_file_list_does_not_trigger_the_file_limit():
    assert exceeded_limits(None, 100, 3000) is None


# ---------------------------------------------------------------- GitLab: automatic commands


def _mr_data(author="alice", title="Add feature", action="open", oldrev=None, author_id=1):
    return {
        "object_kind": "merge_request",
        "event_type": "merge_request",
        "user": {"id": author_id, "username": author},
        "project": {"path_with_namespace": "org/repo"},
        "object_attributes": {
            "action": action, "url": MR_URL, "title": title, "author_id": author_id, "oldrev": oldrev,
            "source_branch": "feature", "target_branch": "main", "labels": [], "draft": False,
        },
        "labels": [],
    }


async def _auto_gitlab(agent, data=None):
    await gitlab_webhook._perform_commands_gitlab("pr_commands", agent, MR_URL, {}, data or _mr_data())


async def test_gitlab_mr_over_the_file_limit_runs_no_command_and_posts_one_notice(provider):
    provider.files = _files(101)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert agent.commands == []
    assert len(provider.notices()) == 1
    assert "**101 files** (limit 100)" in provider.notices()[0]


async def test_gitlab_mr_over_the_line_limit_is_skipped(provider):
    provider.files = _files(1, lines_per_file=3001)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert agent.commands == []
    assert "**3,001 lines** (limit 3,000)" in provider.notices()[0]


async def test_later_push_updates_the_same_notice(provider):
    agent = RecordingAgent()
    provider.files = _files(101)
    await _auto_gitlab(agent, _mr_data(action="update", oldrev="abc"))
    provider.files = _files(102)
    await _auto_gitlab(agent, _mr_data(action="update", oldrev="def"))

    assert len(provider.comments) == 1
    assert "**102 files**" in provider.comments[0]["body"]


async def test_mr_under_both_limits_runs_its_commands(provider):
    provider.files = _files(5)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert len(agent.commands) == 2
    assert provider.comments == []


async def test_file_limit_from_a_string_setting_is_honoured(provider, settings):
    settings.set("CONFIG.AUTO_COMMANDS_MAX_FILES", "2")
    provider.files = _files(3)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert agent.commands == []


async def test_zero_limits_disable_the_size_check(provider, settings):
    settings.set("CONFIG.AUTO_COMMANDS_MAX_FILES", 0)
    settings.set("CONFIG.AUTO_COMMANDS_MAX_CHANGED_LINES", 0)
    provider.files = _files(500, lines_per_file=10000)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert agent.commands != []
    assert provider.comments == []


async def test_skip_notice_off_skips_silently(provider, settings):
    settings.set("CONFIG.AUTO_COMMANDS_SKIP_NOTICE", False)
    provider.files = _files(101)
    agent = RecordingAgent()

    await _auto_gitlab(agent)

    assert agent.commands == []
    assert provider.comments == []


async def test_repo_settings_author_exclusion_posts_the_author_notice(provider, settings):
    settings.set("CONFIG.IGNORE_PR_AUTHORS", ["bot-user"])
    agent = RecordingAgent()

    await _auto_gitlab(agent, _mr_data(author="bot-user"))

    assert agent.commands == []
    assert "PRs by **bot-user** are excluded" in provider.notices()[0]


async def test_title_exclusion_stays_silent(provider, settings):
    settings.set("CONFIG.IGNORE_PR_TITLE", ["WIP"])
    agent = RecordingAgent()

    await _auto_gitlab(agent, _mr_data(title="WIP: add feature"))

    assert agent.commands == []
    assert provider.comments == []


# ---------------------------------------------------------------- GitLab: webhook prefilter


GITLAB_TOKEN = {"X-Gitlab-Token": "secret-id:webhook-token"}


@pytest.fixture
def webhook(settings, provider, monkeypatch):
    settings.set("GITLAB.URL", "https://gitlab.example.com")
    commands, comment_calls = [], []

    class Agent(RecordingAgent):
        async def handle_request(self, api_url, command, notify=None):
            commands.append(command)
            return True

    async def record_comment(url, body, log_context, sender_id, notify=None):
        comment_calls.append(body)

    monkeypatch.setattr(gitlab_webhook, "PRAgent", Agent)
    monkeypatch.setattr(gitlab_webhook, "handle_request", record_comment)
    monkeypatch.setattr(gitlab_webhook, "apply_repo_settings", lambda url: None)
    discussions = SimpleNamespace(get=lambda _id: SimpleNamespace(attributes={"notes": []}))
    monkeypatch.setattr(gitlab_webhook, "get_git_provider_with_context", lambda **_: SimpleNamespace(
        add_eyes_reaction=lambda *_: None, mr=SimpleNamespace(discussions=discussions)))
    monkeypatch.setattr(gitlab_webhook, "get_fork_safe_secret_provider", lambda: SimpleNamespace(
        get_secret=lambda _: '{"gitlab_token": "token", "webhook_token": "webhook-token"}'))
    return SimpleNamespace(module=gitlab_webhook, commands=commands, comment_calls=comment_calls)


async def _post(data):
    transport = httpx.ASGITransport(app=gitlab_webhook.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhook", headers=GITLAB_TOKEN, json=data)
    assert response.status_code == 200


async def test_ignored_author_on_an_automatic_event_posts_the_notice_and_runs_nothing(webhook, provider, settings):
    settings.set("CONFIG.IGNORE_PR_AUTHORS", ["bot-user"])

    await _post(_mr_data(author="bot-user", author_id=5))

    assert webhook.commands == []
    assert len(provider.notices()) == 1
    assert "PRs by **bot-user** are excluded" in provider.notices()[0]


async def test_title_excluded_mr_on_an_automatic_event_posts_nothing(webhook, provider, settings):
    settings.set("CONFIG.IGNORE_PR_TITLE", ["WIP"])

    await _post(_mr_data(title="WIP: add feature"))

    assert webhook.commands == []
    assert provider.comments == []


async def test_review_comment_on_an_oversized_mr_still_runs(webhook, provider):
    provider.files = _files(101)
    data = {
        "object_kind": "note", "event_type": "note",
        "user": {"username": "alice", "name": "Alice", "id": 1},
        "project": {"path_with_namespace": "org/repo"},
        "object_attributes": {"note": "/review", "discussion_id": "d", "id": 9, "type": None},
        "merge_request": {"url": MR_URL},
    }

    await _post(data)

    assert len(webhook.comment_calls) == 1
    assert provider.comments == []


async def test_comment_event_by_an_ignored_author_posts_no_notice(webhook, provider, settings):
    settings.set("CONFIG.IGNORE_PR_AUTHORS", ["alice"])
    data = {
        "object_kind": "note", "event_type": "note",
        "user": {"username": "alice", "name": "Alice", "id": 1},
        "project": {"path_with_namespace": "org/repo"},
        "object_attributes": {"note": "/review", "discussion_id": "d", "id": 9, "type": None},
        "merge_request": {"url": MR_URL},
    }

    await _post(data)

    assert len(webhook.comment_calls) == 1 and webhook.comment_calls[0].startswith("/review")
    assert provider.comments == []


# ---------------------------------------------------------------- GitHub App


def _pr_body(author="alice", title="Add feature"):
    return {
        "action": "synchronize",
        "sender": {"login": author, "type": "User", "id": 1},
        "repository": {"full_name": "org/repo"},
        "pull_request": {
            "url": PR_URL, "title": title, "draft": False, "state": "open", "user": {"login": author},
            "labels": [], "head": {"ref": "feature"}, "base": {"ref": "main"},
            "created_at": "2024-01-01T00:00:00Z", "updated_at": "2024-01-02T00:00:00Z",
        },
    }


@pytest.fixture
def github_provider(provider, monkeypatch):
    monkeypatch.setattr(github_app, "get_git_provider_with_context", lambda pr_url: provider)
    monkeypatch.setattr(github_app, "_check_run_provider", lambda api_url: None)
    monkeypatch.setattr(github_app, "get_pr_commands", lambda name: ["/review"])
    monkeypatch.setattr(github_app, "prepare_command", lambda command: command)
    monkeypatch.setattr(github_app, "_apply_repo_settings_or_skip", mock.AsyncMock(return_value=(True, None)))
    return provider


async def test_github_pr_over_the_file_limit_runs_no_command_and_posts_one_notice(github_provider):
    github_provider.files = _files(319)
    agent = RecordingAgent()

    await github_app._perform_auto_commands_github("pr_commands", agent, _pr_body(), PR_URL, {})

    assert agent.commands == []
    assert len(github_provider.notices()) == 1
    assert "**319 files** (limit 100)" in github_provider.notices()[0]


async def test_github_ignored_author_on_an_automatic_event_posts_the_notice(github_provider, settings):
    settings.set("CONFIG.IGNORE_PR_AUTHORS", ["bot-user"])
    body = _pr_body(author="bot-user")
    agent = RecordingAgent()

    result = await github_app._dispatch_request(body, "pull_request", "opened")

    assert result == {}
    assert agent.commands == []
    assert github_provider.notices()[0].startswith("> [!IMPORTANT]\n> Automatic review skipped: PRs by **bot-user**")


async def test_github_title_exclusion_on_an_automatic_event_posts_nothing(github_provider, settings):
    settings.set("CONFIG.IGNORE_PR_TITLE", ["WIP"])

    await github_app._dispatch_request(_pr_body(title="WIP: add feature"), "pull_request", "opened")

    assert github_provider.comments == []


async def test_github_ignored_author_on_a_draft_pr_posts_nothing(github_provider, settings):
    settings.set("CONFIG.IGNORE_PR_AUTHORS", ["bot-user"])
    body = _pr_body(author="bot-user")
    body["pull_request"]["draft"] = True

    await github_app._dispatch_request(body, "pull_request", "opened")

    assert github_provider.comments == []
