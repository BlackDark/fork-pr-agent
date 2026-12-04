"""The GitLab webhook dispatches opted-in mentions and replies in PR-Agent threads.

Everything up to ``handle_request`` runs for real: authentication, routing and the rewrite that
gives the command its discussion. The test records what the agent would be asked to do.
"""

import copy
import importlib
from types import SimpleNamespace

import httpx
import pytest

from pr_agent.algo.utils import decode_user_text_args
from pr_agent.config_loader import get_settings

BOT_ID = 50
HUMAN_ID = 7
MR_URL = "https://gitlab.com/org/repo/-/merge_requests/1"


@pytest.fixture
def webhook():
    settings = get_settings()
    original_git_provider = settings.config.get("git_provider", None)
    original_gitlab = copy.deepcopy(settings.get("GITLAB", None))
    settings.set("GITLAB.URL", "https://gitlab.com")
    try:
        yield importlib.import_module("pr_agent.servers.gitlab_webhook")
    finally:
        settings.config.git_provider = original_git_provider
        settings.set("GITLAB", original_gitlab)


def _thread(opener_author_id, reply_id=99):
    return [
        {"id": 1, "author": {"id": opener_author_id}, "system": False, "body": "**SQL Injection**"},
        {"id": reply_id, "author": {"id": HUMAN_ID}, "system": False, "body": "is this fixed?"},
    ]


async def _post_note(webhook, monkeypatch, note, note_type=None, thread_notes=None, settings=None,
                     author_id=HUMAN_ID):
    for key, value in (settings or {}).items():
        get_settings().set(f"GITLAB.{key}", value)
    calls = []

    async def record_request(url, body, log_context, sender_id, notify=None):
        calls.append(body)

    discussions = SimpleNamespace(get=lambda _id: SimpleNamespace(attributes={"notes": thread_notes or []}))
    provider = SimpleNamespace(add_eyes_reaction=lambda *_: None, mr=SimpleNamespace(discussions=discussions))

    async def bot_id():
        return BOT_ID

    monkeypatch.setattr(webhook, "handle_request", record_request)
    monkeypatch.setattr(webhook, "get_git_provider_with_context", lambda **_: provider)
    monkeypatch.setattr(webhook, "_get_bot_user_id", bot_id)
    monkeypatch.setattr(
        webhook, "get_fork_safe_secret_provider",
        lambda: SimpleNamespace(get_secret=lambda _: '{"gitlab_token": "token", "webhook_token": "webhook-token"}'),
    )
    data = {
        "object_kind": "note", "event_type": "note",
        "user": {"username": "alice", "name": "Alice", "id": author_id},
        "project": {"path_with_namespace": "org/repo"},
        "object_attributes": {"note": note, "discussion_id": "discussion-42", "id": 99, "type": note_type},
        "merge_request": {"url": MR_URL},
    }
    transport = httpx.ASGITransport(app=webhook.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhook", headers={"X-Gitlab-Token": "secret-id:webhook-token"}, json=data)
    assert response.status_code == 200
    return calls


@pytest.mark.asyncio
async def test_mention_runs_the_named_command_in_the_discussion(webhook, monkeypatch):
    calls = await _post_note(webhook, monkeypatch, "@pr-agent review", settings={"MENTION_ALIASES": ["pr-agent"]})

    assert calls == ["/review --comment_id=discussion-42"]


@pytest.mark.asyncio
async def test_mention_with_a_question_asks_it(webhook, monkeypatch):
    calls = await _post_note(
        webhook, monkeypatch, "@pr-agent why is --config.model=x here?", settings={"MENTION_ALIASES": ["pr-agent"]})

    assert len(calls) == 1 and calls[0][0] == "/ask"
    assert decode_user_text_args(calls[0][1:]) == "why is --config.model=x here?"


@pytest.mark.asyncio
async def test_mention_is_ignored_when_no_alias_is_configured(webhook, monkeypatch):
    calls = await _post_note(webhook, monkeypatch, "@pr-agent review", settings={"MENTION_ALIASES": []})

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("note_type", ["DiscussionNote", "DiffNote"])
async def test_reply_in_a_pr_agent_thread_is_asked_in_that_thread(webhook, monkeypatch, note_type):
    calls = await _post_note(
        webhook, monkeypatch, "is this fixed now?", note_type, thread_notes=_thread(BOT_ID),
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": True},
    )

    assert len(calls) == 1
    assert calls[0][:3] == ["/ask", "--comment_id=discussion-42", "--origin_comment_id=99"]
    assert decode_user_text_args(calls[0][3:]) == "is this fixed now?"


@pytest.mark.asyncio
async def test_reply_in_a_human_thread_is_ignored(webhook, monkeypatch):
    calls = await _post_note(
        webhook, monkeypatch, "looks good", "DiscussionNote", thread_notes=_thread(HUMAN_ID),
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": True},
    )

    assert calls == []


@pytest.mark.asyncio
async def test_reply_is_ignored_while_the_route_is_off(webhook, monkeypatch):
    calls = await _post_note(
        webhook, monkeypatch, "is this fixed now?", "DiscussionNote", thread_notes=_thread(BOT_ID),
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": False},
    )

    assert calls == []


@pytest.mark.asyncio
async def test_top_level_note_without_slash_is_still_ignored(webhook, monkeypatch):
    calls = await _post_note(
        webhook, monkeypatch, "nice work", None, thread_notes=_thread(BOT_ID),
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": True, "MENTION_ALIASES": ["pr-agent"]},
    )

    assert calls == []


@pytest.mark.asyncio
async def test_slash_commands_are_unchanged(webhook, monkeypatch):
    calls = await _post_note(
        webhook, monkeypatch, "/review", None,
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": True, "MENTION_ALIASES": ["pr-agent"]},
    )

    assert calls == ["/review --comment_id=discussion-42"]


@pytest.mark.asyncio
async def test_pr_agent_does_not_answer_its_own_reply(webhook, monkeypatch):
    own_reply = [
        {"id": 1, "author": {"id": BOT_ID}, "system": False, "body": "**SQL Injection**"},
        {"id": 99, "author": {"id": BOT_ID}, "system": False, "body": "It is fixed."},
    ]
    calls = await _post_note(
        webhook, monkeypatch, "It is fixed.", "DiscussionNote", thread_notes=own_reply,
        settings={"ANSWER_REPLIES_IN_OWN_THREADS": True}, author_id=BOT_ID,
    )

    assert calls == []
