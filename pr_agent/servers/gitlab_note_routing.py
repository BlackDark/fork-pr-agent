"""Route GitLab notes that are not slash commands to a command.

Two opt-in routes, both off by default:

- ``gitlab.mention_aliases``: a note that opens with ``@<alias>`` runs the command that follows
  (``@pr-agent review``) or, when no command follows, asks the rest as a question.
- ``gitlab.answer_replies_in_own_threads``: a reply in a discussion PR-Agent opened is answered
  as ``/ask`` in that discussion, so a reviewer can talk to a finding without typing a command.

Both return a command or ``None``; the webhook then handles it like any other command note.
Free text (a mention question or a reply) is passed as one encoded argument, so it is never
parsed for ``--section.key=value`` overrides. A mention that names a command passes its arguments
through like a typed command does. Both settings are host-only: the reviewed repository must not
decide which of its notes trigger model calls.
"""

import re

from pr_agent.agent.command_registry import COMMAND_SPECS
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_settings

_MAX_ALIAS_LENGTH = 64
_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_COMMANDS = frozenset(COMMAND_SPECS)


def mention_aliases() -> frozenset[str]:
    """Lower-cased ``gitlab.mention_aliases`` without the leading ``@``; invalid entries are dropped."""
    aliases = set()
    for entry in normalize_setting_list(get_settings().get("gitlab.mention_aliases", []), split_commas=True):
        alias = str(entry).strip().removeprefix("@")
        if alias and len(alias) <= _MAX_ALIAS_LENGTH and _ALIAS_RE.match(alias):
            aliases.add(alias.lower())
    return frozenset(aliases)


def may_be_mention(body) -> bool:
    """Cheap pre-check, before any settings are loaded: does the note open with a mention?"""
    return isinstance(body, str) and body.lstrip().startswith("@")


def mention_to_command(body: str, aliases: frozenset[str]) -> str | list[str] | None:
    """Turn ``@alias review`` into ``/review`` and ``@alias why?`` into an ``/ask`` for "why?".

    Only a mention at the start of the note counts, so quoting the bot mid-sentence does nothing.
    """
    if not aliases or not may_be_mention(body):
        return None
    handle, _, rest = body.lstrip()[1:].partition(" ")
    # GitLab renders "@bot," and "@bot:" as mentions too.
    handle = handle.rstrip(",:")
    if handle.lower() not in aliases:
        return None
    rest = rest.strip()
    if not rest:
        return None
    first, _, tail = rest.partition(" ")
    command = first.lstrip("/").lower()
    if command in _COMMANDS:
        return f"/{command} {tail}".rstrip()
    return ["/ask", encode_user_text_arg(rest)]


def answer_replies_in_own_threads() -> bool:
    return _as_bool_setting(
        get_settings().get("gitlab.answer_replies_in_own_threads", False),
        setting_name="gitlab.answer_replies_in_own_threads",
    )


def is_reply_in_own_thread(discussion_notes: list, note_id, own_user_id) -> bool:
    """Whether ``note_id`` replies to a discussion whose first note PR-Agent wrote.

    ``discussion_notes`` is the GitLab discussion's ``notes`` list in chronological order. The
    reply itself must come from someone else, so PR-Agent never answers its own notes.
    """
    if own_user_id is None or not isinstance(discussion_notes, list) or len(discussion_notes) < 2:
        return False
    opener = discussion_notes[0]
    if not isinstance(opener, dict) or opener.get("system"):
        return False
    if note_id is None or opener.get("id") == note_id:
        return False
    reply = next((n for n in discussion_notes if isinstance(n, dict) and n.get("id") == note_id), None)
    if reply is None:
        return False
    return (_author_id(opener) == str(own_user_id)
            and _author_id(reply) != str(own_user_id))


def reply_to_question(body: str, discussion_id: str, note_id) -> list[str] | None:
    """The reply as an ``/ask`` answered in ``discussion_id``, or ``None`` for an empty reply.

    ``note_id`` marks where the discussion history ends, so the model reads the finding and
    earlier replies but not the question twice.
    """
    if not isinstance(body, str) or not body.strip():
        return None
    return ["/ask", f"--comment_id={discussion_id}", f"--origin_comment_id={note_id}",
            encode_user_text_arg(body.strip())]


def _author_id(note: dict) -> str | None:
    author = note.get("author")
    author_id = author.get("id") if isinstance(author, dict) else None
    return None if author_id is None else str(author_id)
