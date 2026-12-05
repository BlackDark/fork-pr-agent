"""One status comment per pull request that tracks every PR-Agent command and its token usage.

Opt-in with ``config.status_comment``. The comment is created when the first command starts and
edited afterwards; it never posts a second note. It shows what is running, the last result of
each command, and the token totals over all commands on the pull request. Its state lives in a
hidden marker in the comment itself, so there is nothing to store elsewhere.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from pr_agent.algo.comment_identity import PRStatusIdentity
from pr_agent.algo.i18n import t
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
    if not _valid_cost_totals(totals):
        return _empty_state()
    return state


def _valid_cost_totals(totals: dict) -> bool:
    if "cost" in totals and _money(totals["cost"]) is None:
        return False
    return "cost_complete" not in totals or isinstance(totals["cost_complete"], bool)


def _money(value) -> Decimal | None:
    if not isinstance(value, str):
        return None
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def _format_cost(cost: Decimal) -> str:
    """Two decimals, or as many as show one significant digit of a small amount."""
    if cost <= 0:
        return "$0.00"
    places = max(2, -cost.adjusted())
    return f"${cost.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):f}"


def _price_table_configured() -> bool:
    prices = get_settings().get("config.model_prices", {})
    if isinstance(prices, Mapping):
        return bool(prices)
    if prices is not None:
        get_logger().warning(f"config.model_prices must be a table, got {type(prices).__name__}; showing no cost")
    return False


def _encode_state(state: dict) -> str:
    # Base64 keeps "-->" and Markdown in user-controlled values out of the hidden comment.
    payload = base64.b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
    return f"{_STATE_PREFIX}{payload}{_STATE_SUFFIX}"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")


def mark_running(state: dict, command: str) -> dict:
    state["running"] = {"command": command, "since": _now()}
    return state


def _add_cost(state: dict, cost_usd: Decimal | None, partial_cost_usd: Decimal | None) -> None:
    totals = state["totals"]
    # A total starts out complete only when no earlier command lacks a cost, since those cannot be priced now.
    totals.setdefault("cost", "0")
    totals.setdefault("cost_complete", not state["commands"])
    if cost_usd is None:
        totals["cost_complete"] = False
    known_cost = cost_usd if cost_usd is not None else partial_cost_usd
    if known_cost is not None:
        totals["cost"] = str(_money(totals["cost"]) + known_cost)


def record_result(state: dict, command: str, ok: bool, input_tokens: int, output_tokens: int, calls: int,
                  model: str | None, cost_usd: Decimal | None = None,
                  partial_cost_usd: Decimal | None = None) -> dict:
    """Append one command's result. ``cost_usd`` is None when a call of the command was not priced; the row then
    shows n/a, and ``partial_cost_usd``, the priced part, still adds to the total as a lower bound."""
    state["running"] = None
    totals = state["totals"]
    totals["input"] += max(int(input_tokens or 0), 0)
    totals["output"] += max(int(output_tokens or 0), 0)
    totals["calls"] += max(int(calls or 0), 0)
    _add_cost(state, cost_usd, partial_cost_usd)
    state["commands"].append({
        "command": command, "ok": bool(ok), "at": _now(),
        "input": int(input_tokens or 0), "output": int(output_tokens or 0), "model": model or "",
        "cost": None if cost_usd is None else str(cost_usd),
    })
    del state["commands"][:-_MAX_HISTORY]
    return state


def _total_cost_text(totals: dict) -> str:
    if "cost" not in totals:
        return ""
    cost = _format_cost(_money(totals["cost"]) or Decimal(0))
    if totals.get("cost_complete"):
        return " " + t("status_comment.cost_total", cost=cost)
    return " " + t("status_comment.cost_total_lower_bound", cost=cost)


def _history_table(commands: list, show_cost: bool) -> list[str]:
    header = ["Command", "Result", "When", "Tokens in / out", "Model"]
    if show_cost:
        header.append(t("status_comment.cost_column"))
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for entry in reversed(commands):
        cells = [
            f"`/{entry.get('command', '')}`",
            "✅" if entry.get("ok") else "❌",
            entry.get("at", ""),
            f"{entry.get('input', 0):,} / {entry.get('output', 0):,}",
            entry.get("model", ""),
        ]
        if show_cost:
            cells.append(_entry_cost_text(entry))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _entry_cost_text(entry: dict) -> str:
    cost = _money(entry.get("cost"))
    return _format_cost(cost) if cost is not None else t("status_comment.cost_unknown")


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
    show_cost = _price_table_configured()
    cost_text = _total_cost_text(totals) if show_cost else ""
    lines += ["", f"**Tokens on this merge request:** {totals['input']:,} in / {totals['output']:,} out "
                  f"({totals['input'] + totals['output']:,} total) in {totals['calls']:,} AI call(s){cost_text}"]
    if state.get("commands"):
        lines += ["", "<details><summary>Command history</summary>", "",
                  *_history_table(state["commands"], show_cost), "", "</details>"]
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
