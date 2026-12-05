"""Pure rendering of the PR-Agent status: the state marker, cost text, and the review comment's status block.

The review comment carries the status as an alert under its heading, a collapsed run history above the hidden
markers, and the state marker. Nothing here reads settings or the provider; callers pass what they need.
"""

from __future__ import annotations

import base64
import json
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from pr_agent.algo.i18n import t
from pr_agent.algo.review_finding_state import split_review_state_marker

_STATE_PREFIX = "<!-- pr-agent-status-state:"
_STATE_SUFFIX = "-->"
_REVIEW_HISTORY_ROWS = 10
_ALERT_MARKER = "<!-- pr-agent-status-alert -->"
_HISTORY_MARKER = "<!-- pr-agent-run-history -->"
_EMPTY_CELL = "–"
_ALERT_RE = re.compile(rf"\n\n{re.escape(_ALERT_MARKER)}(?:\n>[^\n]*)+")
_HISTORY_RE = re.compile(rf"\n\n{re.escape(_HISTORY_MARKER)}\n<details>.*?\n</details>", re.DOTALL)
_STATE_RE = re.compile(r"\n\n<!-- pr-agent-status-state:[A-Za-z0-9+/=]*-->")
# The heading, and the review identity directly under it, so the running alert goes below the identity.
_HEADING_IDENTITY_RE = re.compile(r"[^\n]*(?:\n\n(?:<!-- pr-agent:[^\n]*? -->|\[pr-agent:[^\n]*?\]: [^\n]*))?")


def empty_state() -> dict:
    return {"version": 1, "running": None, "commands": [], "totals": {"input": 0, "output": 0, "calls": 0}}


def money(value) -> Decimal | None:
    if not isinstance(value, str):
        return None
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def format_cost(cost: Decimal) -> str:
    """Two decimals, or as many as show one significant digit of a small amount."""
    if cost <= 0:
        return "$0.00"
    places = max(2, -cost.adjusted())
    return f"${cost.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):f}"


def encode_state(state: dict) -> str:
    # Base64 keeps "-->" and Markdown in user-controlled values out of the hidden comment.
    payload = base64.b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
    return f"{_STATE_PREFIX}{payload}{_STATE_SUFFIX}"


def parse_state(body: str) -> dict:
    """The state stored in a status comment body, or a fresh state when it is missing or broken."""
    if not isinstance(body, str):
        return empty_state()
    start = body.rfind(_STATE_PREFIX)
    if start < 0:
        return empty_state()
    end = body.find(_STATE_SUFFIX, start + len(_STATE_PREFIX))
    if end < 0:
        return empty_state()
    try:
        state = json.loads(base64.b64decode(body[start + len(_STATE_PREFIX):end].strip()))
    except (ValueError, TypeError):
        return empty_state()
    if not isinstance(state, dict) or state.get("version") != 1:
        return empty_state()
    totals = state.get("totals")
    if not isinstance(totals, dict) or not isinstance(state.get("commands"), list):
        return empty_state()
    if not all(_valid_count(totals.get(key)) for key in ("input", "output", "calls")):
        return empty_state()
    if not _valid_cost_totals(totals) or not all(_valid_command(entry) for entry in state["commands"]):
        return empty_state()
    return state


def _valid_count(value) -> bool:
    return isinstance(value, int) and value >= 0


def _valid_command(entry) -> bool:
    if not isinstance(entry, dict):
        return False
    if any(not isinstance(entry.get(key, ""), str) for key in ("command", "at", "model")):
        return False
    if not all(_valid_count(entry.get(key, 0)) for key in ("input", "output", "calls")):
        return False
    return entry.get("cost") is None or money(entry["cost"]) is not None


def _valid_cost_totals(totals: dict) -> bool:
    if "cost" in totals and money(totals["cost"]) is None:
        return False
    return "cost_complete" not in totals or isinstance(totals["cost_complete"], bool)


def total_cost_text(totals: dict) -> str:
    if "cost" not in totals:
        return ""
    cost = format_cost(money(totals["cost"]) or Decimal(0))
    if totals.get("cost_complete"):
        return " " + t("status_comment.cost_total", cost=cost)
    return " " + t("status_comment.cost_total_lower_bound", cost=cost)


def _total_cost_cell(totals: dict) -> str:
    if "cost" not in totals:
        return t("status_comment.cost_unknown")
    cost = format_cost(money(totals["cost"]) or Decimal(0))
    if totals.get("cost_complete"):
        return t("status_comment.cost_estimate", cost=cost)
    return t("status_comment.cost_lower_bound", cost=cost)


def entry_cost_text(entry: dict) -> str:
    """The row's cost; n/a when a call was not priced, and a dash when the command called no model."""
    cost = money(entry.get("cost"))
    if cost is None:
        return t("status_comment.cost_unknown")
    return _EMPTY_CELL if _made_no_calls(entry) else format_cost(cost)


def entry_model_text(entry: dict) -> str:
    return entry.get("model") or _EMPTY_CELL


def _made_no_calls(entry: dict) -> bool:
    if "calls" in entry:
        return entry["calls"] == 0
    # Entries written before `calls` was stored. A call without reported tokens leaves the cost unpriced.
    return entry.get("input", 0) == 0 and entry.get("output", 0) == 0


def render_running_alert(state: dict) -> str:
    """The alert under the review heading: a note while a command runs, a caution after a failed one."""
    running = state.get("running")
    if isinstance(running, dict):
        kind = "NOTE"
        text = t("status_comment.running_alert", command=running.get("command", ""), since=running.get("since", ""))
    elif state.get("commands") and not state["commands"][-1].get("ok"):
        last = state["commands"][-1]
        kind = "CAUTION"
        text = t("status_comment.failed_alert", command=last.get("command", ""), at=last.get("at", ""))
    else:
        return ""
    return f"{_ALERT_MARKER}\n> [!{kind}]\n> {text}"


def render_run_history(state: dict, *, show_cost: bool, max_rows: int | None = None) -> str:
    """The collapsed run history, newest row first; ``max_rows`` keeps only the newest rows."""
    totals = state["totals"]
    total_tokens = totals["input"] + totals["output"]
    header = [t("status_comment.history_when"), t("status_comment.history_command"),
              t("status_comment.history_model"), t("status_comment.history_tokens")]
    summary = t("status_comment.history_summary", tokens=f"{total_tokens:,}")
    if show_cost:
        header.append(t("status_comment.cost_column"))
        summary += total_cost_text(totals)
    rows = [_history_row(entry, show_cost) for entry in list(reversed(state["commands"]))[:max_rows]]
    total = ["", f"**{t('status_comment.history_total')}**", "", f"**{total_tokens:,}**"]
    if show_cost:
        total.append(f"**{_total_cost_cell(totals)}**")
    return "\n".join([
        _HISTORY_MARKER,
        f"<details><summary>{summary}</summary>",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *rows,
        "| " + " | ".join(total) + " |",
        "",
        "</details>",
    ])


def _history_row(entry: dict, show_cost: bool) -> str:
    cells = [
        entry.get("at", "").removesuffix(" UTC"),
        f"`/{entry.get('command', '')}`",
        entry_model_text(entry),
        f"{entry.get('input', 0):,} / {entry.get('output', 0):,}",
    ]
    if show_cost:
        cells.append(entry_cost_text(entry))
    return "| " + " | ".join(cells) + " |"


def status_marker_reserve() -> int:
    """Characters a review body leaves free for the status marker, so the marker always fits."""
    return len(encode_state(empty_state())) + 128


def apply_to_review_body(body: str, state: dict, *, show_cost: bool, max_chars: int | None = None) -> str:
    """``body`` with the running alert, the run history and the state marker for ``state``.

    Replaces what an earlier call wrote and keeps the rest of the body. The status marker goes before the review
    state marker, which must stay last for the providers that split it off. When ``max_chars`` is given, the run
    history is dropped first (to its last rows, then entirely), and the oldest commands are dropped from the
    marker only if it still does not fit.
    """
    body = (body or "").replace("\r\n", "\n")
    content = _insert_alert(_strip_status_blocks(body), render_running_alert(state))
    for max_rows in (None, _REVIEW_HISTORY_ROWS, 0):
        rendered = _assemble(content, state, show_cost=show_cost, max_rows=max_rows)
        if max_chars is None or len(rendered) <= max_chars:
            return rendered
    trimmed = state
    while trimmed["commands"]:
        trimmed = {**trimmed, "commands": trimmed["commands"][1:]}
        rendered = _assemble(content, trimmed, show_cost=show_cost, max_rows=0)
        if len(rendered) <= max_chars:
            return rendered
    return content.rstrip() + "\n"


def _strip_status_blocks(body: str) -> str:
    body = _ALERT_RE.sub("", body)
    body = _HISTORY_RE.sub("", body)
    return _STATE_RE.sub("", body).rstrip()


def _insert_alert(content: str, alert: str) -> str:
    if not alert:
        return content
    end = _HEADING_IDENTITY_RE.match(content).end()
    return f"{content[:end]}\n\n{alert}{content[end:]}"


def _assemble(content: str, state: dict, *, show_cost: bool, max_rows: int | None) -> str:
    shows_history = bool(state["commands"]) and max_rows != 0
    history = render_run_history(state, show_cost=show_cost, max_rows=max_rows) if shows_history else ""
    head, tail = split_review_state_marker(content)
    body = "\n\n".join(part for part in (head.rstrip(), history, encode_state(state)) if part)
    if tail:
        body = f"{body}\n\n{tail}"
    return body.rstrip() + "\n"
