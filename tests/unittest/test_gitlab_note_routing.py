"""Routing of GitLab notes that do not start with "/" (mentions and replies in PR-Agent threads)."""

import pytest

from pr_agent.algo.utils import decode_user_text_args
from pr_agent.config_loader import get_settings
from pr_agent.servers import gitlab_note_routing as routing

BOT_ID = 50
HUMAN_ID = 7


@pytest.fixture
def gitlab_settings():
    settings = get_settings()
    saved = {key: settings.get(f"GITLAB.{key}", None) for key in ("MENTION_ALIASES", "ANSWER_REPLIES_IN_OWN_THREADS")}
    yield settings
    for key, value in saved.items():
        settings.set(f"GITLAB.{key}", value)


def _note(note_id, author_id, system=False):
    return {"id": note_id, "author": {"id": author_id}, "system": system, "body": "text"}


@pytest.mark.parametrize("configured, expected", [
    (["pr-agent"], {"pr-agent"}),
    (["@PR-Agent", " review_bot "], {"pr-agent", "review_bot"}),
    ("pr-agent,other", {"pr-agent", "other"}),
    ([], set()),
    (["", "bad alias", "x" * 65, "-leading-dash"], set()),
])
def test_mention_aliases_normalizes_every_setting_form(gitlab_settings, configured, expected):
    gitlab_settings.set("GITLAB.MENTION_ALIASES", configured)

    assert routing.mention_aliases() == expected


@pytest.mark.parametrize("body, expected", [
    ("@pr-agent review", "/review"),
    ("@PR-Agent /improve", "/improve"),
    ("@pr-agent, describe --pr_description.publish_labels=true", "/describe --pr_description.publish_labels=true"),
    ("  @pr-agent: ask what changed?", "/ask what changed?"),
])
def test_mention_with_a_command_runs_it(body, expected):
    assert routing.mention_to_command(body, frozenset({"pr-agent"})) == expected


def test_mention_with_free_text_is_an_encoded_question():
    command = routing.mention_to_command("@pr-agent is this --config.model=x safe?", frozenset({"pr-agent"}))

    assert command[0] == "/ask"
    assert len(command) == 2
    assert decode_user_text_args(command[1:]) == "is this --config.model=x safe?"


@pytest.mark.parametrize("body", [
    "@pr-agent",
    "@pr-agent   ",
    "@someone-else review",
    "thanks @pr-agent review",
    "pr-agent review",
    None,
])
def test_notes_that_are_not_an_opening_mention_are_left_alone(body):
    assert routing.mention_to_command(body, frozenset({"pr-agent"})) is None


def test_mentions_are_ignored_without_configured_aliases():
    assert routing.mention_to_command("@pr-agent review", frozenset()) is None


@pytest.mark.parametrize("configured, expected", [(True, True), ("true", True), (False, False), (None, False)])
def test_reply_route_reads_the_setting_as_boolean(gitlab_settings, configured, expected):
    gitlab_settings.set("GITLAB.ANSWER_REPLIES_IN_OWN_THREADS", configured)

    assert routing.answer_replies_in_own_threads() is expected


def test_reply_to_a_pr_agent_thread_is_recognized():
    notes = [_note(1, BOT_ID), _note(2, HUMAN_ID)]

    assert routing.is_reply_in_own_thread(notes, 2, BOT_ID) is True


@pytest.mark.parametrize("notes, note_id", [
    ([_note(1, HUMAN_ID), _note(2, HUMAN_ID)], 2),  # a human opened the thread
    ([_note(1, BOT_ID), _note(2, BOT_ID)], 2),  # PR-Agent's own follow-up
    ([_note(1, BOT_ID)], 1),  # the opener itself, not a reply
    ([_note(1, BOT_ID), _note(2, HUMAN_ID)], 3),  # the note is not in this thread
    ([_note(1, BOT_ID, system=True), _note(2, HUMAN_ID)], 2),  # system note
    ([], 2),
])
def test_other_notes_are_not_replies_in_own_threads(notes, note_id):
    assert routing.is_reply_in_own_thread(notes, note_id, BOT_ID) is False


def test_unknown_bot_identity_fails_closed():
    assert routing.is_reply_in_own_thread([_note(1, BOT_ID), _note(2, HUMAN_ID)], 2, None) is False


def test_reply_becomes_an_ask_in_its_discussion_with_history_cut_at_the_reply():
    command = routing.reply_to_question("  Is this still a problem? --config.model=x  ", "disc-1", 99)

    assert command[:3] == ["/ask", "--comment_id=disc-1", "--origin_comment_id=99"]
    assert decode_user_text_args(command[3:]) == "Is this still a problem? --config.model=x"


@pytest.mark.parametrize("body", ["", "   ", None])
def test_empty_reply_is_not_a_question(body):
    assert routing.reply_to_question(body, "disc-1", 99) is None
