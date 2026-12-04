"""One status comment per pull request that tracks every PR-Agent command and its token usage.

Opt-in with ``config.status_comment``. The comment is created when the first command starts and
edited afterwards; it never posts a second note. It shows what is running, the last result of
each command, and the token totals over all commands on the pull request. Its state lives in a
hidden marker in the comment itself, so there is nothing to store elsewhere.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime

from pr_agent.algo.comment_identity import PRStatusIdentity
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.config_loader import get_bot_display_name, get_settings
from pr_agent.log import get_logger

STATUS_IDENTITY = PRStatusIdentity.STATUS.value
_STATE_PREFIX = "<!-- pr-agent-status-state:"
_STATE_SUFFIX = "-->"
_MAX_HISTORY = 20


def status_comment_enabled() -> bool:
    settings = get_settings()
    return (_as_bool_setting(settings.config.get("status_comment", False), setting_name="config.status_comment")
            and _as_bool_setting(settings.config.get("publish_output", True), default=True))


def _empty_state() -> dict:
    return {"version": 1, "running": None, "commands": [], "totals": {"input": 0, "output": 0, "calls": 0}}


def parse_state(body: str) -> dict:
    """The state stored in a status comment body, or a fresh state when it is missing or broken."""
    if not isinstance(body, str):
        return _empty_state()
    start = body.rfind(_STATE_PREFIX)
    if start < 0:
        return _empty_state()
    end = body.find(_STATE_SUFFIX, start + len(_STATE_PREFIX))
    if end < 0:
        return _empty_state()
    try:
        state = json.loads(base64.b64decode(body[start + len(_STATE_PREFIX):end].strip()))
    except (ValueError, TypeError):
        return _empty_state()
    if not isinstance(state, dict) or state.get("version") != 1:
        return _empty_state()
    totals = state.get("totals")
    if not isinstance(totals, dict) or not isinstance(state.get("commands"), list):
        return _empty_state()
    for key in ("input", "output", "calls"):
        if not isinstance(totals.get(key), int) or totals[key] < 0:
            return _empty_state()
    return state


def _encode_state(state: dict) -> str:
    # Base64 keeps "-->" and Markdown in user-controlled values out of the hidden comment.
    payload = base64.b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
    return f"{_STATE_PREFIX}{payload}{_STATE_SUFFIX}"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")


def mark_running(state: dict, command: str) -> dict:
    state["running"] = {"command": command, "since": _now()}
    return state


def record_result(state: dict, command: str, ok: bool, input_tokens: int, output_tokens: int, calls: int,
                  model: str | None) -> dict:
    state["running"] = None
    totals = state["totals"]
    totals["input"] += max(int(input_tokens or 0), 0)
    totals["output"] += max(int(output_tokens or 0), 0)
    totals["calls"] += max(int(calls or 0), 0)
    state["commands"].append({
        "command": command, "ok": bool(ok), "at": _now(),
        "input": int(input_tokens or 0), "output": int(output_tokens or 0), "model": model or "",
    })
    del state["commands"][:-_MAX_HISTORY]
    return state


def render(state: dict) -> str:
    """The visible status comment for ``state``, with the state marker at the end."""
    lines = [STATUS_IDENTITY, f"### {get_bot_display_name()} status", ""]
    running = state.get("running")
    if isinstance(running, dict):
        lines.append(f"⏳ Running `/{running.get('command', '')}` since {running.get('since', '')}")
    elif state.get("commands"):
        last = state["commands"][-1]
        mark = "✅" if last.get("ok") else "❌"
        lines.append(f"{mark} Last: `/{last.get('command', '')}` at {last.get('at', '')}")
    else:
        lines.append("Idle")
    totals = state["totals"]
    lines += ["", f"**Tokens on this merge request:** {totals['input']:,} in / {totals['output']:,} out "
                  f"({totals['input'] + totals['output']:,} total) in {totals['calls']:,} AI call(s)"]
    if state.get("commands"):
        lines += ["", "<details><summary>Command history</summary>", "",
                  "| Command | Result | When | Tokens in / out | Model |", "|---|---|---|---|---|"]
        for entry in reversed(state["commands"]):
            lines.append(
                f"| `/{entry.get('command', '')}` | {'✅' if entry.get('ok') else '❌'} | {entry.get('at', '')} "
                f"| {entry.get('input', 0):,} / {entry.get('output', 0):,} | {entry.get('model', '')} |")
        lines += ["", "</details>"]
    lines += ["", _encode_state(state)]
    return "\n".join(lines) + "\n"


def _find(git_provider):
    for comment in git_provider.get_issue_comments_newest_first():
        body = git_provider._get_comment_body(comment)
        if not isinstance(body, str) or STATUS_IDENTITY not in body.splitlines()[:2]:
            continue
        try:
            if not git_provider.is_comment_authored_by_pr_agent(comment):
                continue
        except Exception:
            continue
        return comment, body
    return None, ""


def update(git_provider, change) -> None:
    """Apply ``change(state)`` to the pull request's status comment, creating it if needed.

    Any failure is logged; the status comment must never break a command.
    """
    try:
        if not git_provider.supports_comment_editing():
            return
        comment, body = _find(git_provider)
        state = change(parse_state(body))
        rendered = render(state)
        if comment is None:
            git_provider.publish_comment(rendered)
        elif git_provider.edit_comment(comment, rendered) is False:
            get_logger().warning("Could not update the PR-Agent status comment")
    except Exception as e:
        get_logger().warning(f"PR-Agent status comment update failed: {type(e).__name__}: {e}")
