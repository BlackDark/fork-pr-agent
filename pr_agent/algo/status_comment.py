"""One status comment per pull request that tracks every PR-Agent command and its token usage.

Opt-in with ``config.status_comment``. With ``config.status_comment_mode = "review"`` (default) the status lives in
the persistent review comment, see status_render. Otherwise it is a comment of its own. Either way it never posts a
second note, and its state lives in a hidden marker in the comment itself, so there is nothing to store elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal

from pr_agent.algo.comment_identity import (
    PRReviewIdentity,
    PRStatusIdentity,
    comment_authorship_available,
    comment_matches_identity,
    get_review_heading,
    render_hidden_marker,
)
from pr_agent.algo.i18n import t
from pr_agent.algo.setting_utils import _as_bool_setting, review_published_as_check_run
from pr_agent.algo.status_render import (
    apply_to_review_body,
    encode_state,
    entry_cost_text,
    entry_model_text,
    money,
    parse_state,
    total_cost_text,
)
from pr_agent.config_loader import get_bot_display_name, get_settings
from pr_agent.log import get_logger

STATUS_IDENTITY = PRStatusIdentity.STATUS.value
_MAX_HISTORY = 20


def status_comment_enabled() -> bool:
    settings = get_settings()
    return (_as_bool_setting(settings.config.get("status_comment", False), setting_name="config.status_comment")
            and _as_bool_setting(settings.config.get("publish_output", True), default=True))


def status_mode(git_provider) -> str:
    """"review" when the status can live in the review comment, otherwise "separate"."""
    configured = get_settings().config.get("status_comment_mode", "review")
    if configured not in ("review", "separate"):
        get_logger().warning(f"Unknown config.status_comment_mode {configured!r}; using \"separate\"")
        return "separate"
    if configured == "separate" or not _review_comment_can_hold_status(git_provider):
        return "separate"
    return "review"


def _review_comment_can_hold_status(git_provider) -> bool:
    pr_reviewer = get_settings().pr_reviewer
    return (bool(git_provider.is_supported("gfm_markdown"))
            and _as_bool_setting(pr_reviewer.get("compact_layout", True))
            and _as_bool_setting(pr_reviewer.get("persistent_comment", True))
            and bool(git_provider.supports_comment_editing())
            and comment_authorship_available(git_provider)
            and not review_published_as_check_run(git_provider))


def review_mode_active(git_provider) -> bool:
    if not status_comment_enabled():
        return False
    try:
        return status_mode(git_provider) == "review"
    except Exception as e:
        get_logger().warning(f"PR-Agent status mode could not be resolved, error: {e}")
        return False


def prices_configured() -> bool:
    prices = get_settings().get("config.model_prices", {})
    if isinstance(prices, Mapping):
        return bool(prices)
    if prices is not None:
        get_logger().warning(f"config.model_prices must be a table, got {type(prices).__name__}; showing no cost")
    return False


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
        totals["cost"] = str(money(totals["cost"]) + known_cost)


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
        "input": int(input_tokens or 0), "output": int(output_tokens or 0), "calls": max(int(calls or 0), 0),
        "model": model or "", "cost": None if cost_usd is None else str(cost_usd),
    })
    del state["commands"][:-_MAX_HISTORY]
    return state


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
            entry_model_text(entry),
        ]
        if show_cost:
            cells.append(entry_cost_text(entry))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(state: dict) -> str:
    """The visible separate status comment for ``state``, with the state marker at the end."""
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
    show_cost = prices_configured()
    cost_text = total_cost_text(totals) if show_cost else ""
    lines += ["", f"**Tokens on this merge request:** {totals['input']:,} in / {totals['output']:,} out "
                  f"({totals['input'] + totals['output']:,} total) in {totals['calls']:,} AI call(s){cost_text}"]
    if state.get("commands"):
        lines += ["", "<details><summary>Command history</summary>", "",
                  *_history_table(state["commands"], show_cost), "", "</details>"]
    lines += ["", encode_state(state)]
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


def _find_review_comment(git_provider):
    for comment in git_provider.get_issue_comments_newest_first():
        body = git_provider._get_comment_body(comment)
        if not comment_matches_identity(body, PRReviewIdentity.REGULAR.value):
            continue
        try:
            if not git_provider.is_comment_authored_by_pr_agent(comment):
                continue
        except Exception:
            continue
        return comment, body
    return None, ""


def read_review_status(git_provider) -> dict:
    """The status state in the bot's review comment, with no command running; fresh when there is none."""
    _comment, body = _find_review_comment(git_provider)
    state = parse_state(body)
    state["running"] = None
    return state


def update(git_provider, change) -> None:
    """Apply ``change(state)`` to the pull request's status, creating its comment if needed.

    Any failure is logged; the status must never break a command.
    """
    try:
        if not git_provider.supports_comment_editing():
            return
        if status_mode(git_provider) == "review":
            _update_review_comment(git_provider, change)
        else:
            _update_status_comment(git_provider, change)
    except Exception as e:
        get_logger().warning(f"PR-Agent status comment update failed: {type(e).__name__}: {e}")


def _update_review_comment(git_provider, change) -> None:
    comment, body = _find_review_comment(git_provider)
    state = change(parse_state(body))
    if comment is None:
        marker = render_hidden_marker(PRReviewIdentity.REGULAR.value, git_provider)
        new_body = f"#### {get_review_heading()}\n\n{marker}\n"
        thread_kwargs = {"as_thread": True} if git_provider.should_publish_review_as_thread() else {}
        git_provider.publish_comment(apply_to_review_body(new_body, state, show_cost=prices_configured()),
                                     **thread_kwargs)
        return
    rendered = apply_to_review_body(body, state, show_cost=prices_configured(),
                                    max_chars=_provider_comment_limit(git_provider))
    if git_provider.edit_comment(comment, rendered) is False:
        get_logger().warning("Could not update the PR-Agent review comment with its status")


def _provider_comment_limit(git_provider) -> int | None:
    for attribute in ("max_comment_chars", "max_comment_length"):
        value = getattr(git_provider, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _update_status_comment(git_provider, change) -> None:
    comment, body = _find(git_provider)
    state = change(parse_state(body))
    rendered = render(state)
    if comment is None:
        git_provider.publish_comment(rendered)
    elif git_provider.edit_comment(comment, rendered) is False:
        get_logger().warning("Could not update the PR-Agent status comment")
