"""Compact review comment: heading, verdict alert, and collapsed sections for GFM providers."""

from __future__ import annotations

import html
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pr_agent.algo.findings import Finding
from pr_agent.algo.i18n import t
from pr_agent.algo.markdown_span import _markdown_code_span
from pr_agent.algo.review_finding_state import normalize_finding
from pr_agent.algo.utils import convert_to_markdown_v2, is_value_no

_ALERTS = {
    "changes_required": ("WARNING", "review.compact_alert_changes_requested"),
    "needs_review": ("NOTE", "review.compact_alert_needs_review"),
    "no_concerns_found": ("TIP", "review.compact_alert_no_concerns"),
}
_CHECK_KINDS = ("passed", "ignored", "failed")
_EMPTY_VALUES = (None, "", [], {})


def convert_to_compact_review_markdown(
    output_data: dict,
    *,
    title: str,
    commit_sha: str = "",
    commit_url: str = "",
    finding_urls: Mapping[str, str] | None = None,
    resolved_count: int = 0,
    threads_resolved: bool = False,
    show_reviewer_guide: bool = True,
    context_line: str = "",
    git_provider=None,
) -> str:
    """Render the review as a short heading, one verdict alert and collapsed sections.

    `output_data["review"]["key_issues_to_review"]` must hold every finding of the review, including
    the ones published as inline comments. `finding_urls` maps finding ids to their inline thread
    URLs; a finding without one links to its line when `git_provider` can build the link.
    """
    review = output_data.get("review") or {}
    findings = _open_findings(review.get("key_issues_to_review"))
    sections = [_heading(title, commit_sha, commit_url)]
    if context_line:
        sections.append(context_line)
    alert = _verdict_alert(review, len(findings))
    if alert:
        sections.append(alert)
    sections.append(_findings_section(findings, resolved_count, threads_resolved, finding_urls or {}, git_provider))
    checks = _merge_checks_section(review.get("merge_recommendation_checks"))
    if checks:
        sections.append(checks)
    if show_reviewer_guide:
        guide = _reviewer_guide_section(review, len(findings), risk_in_alert=bool(alert))
        if guide:
            sections.append(guide)
    blocks = _legacy_blocks(review, git_provider)
    if blocks:
        sections.append(blocks)
    return "\n\n".join(sections) + "\n"


def _heading(title: str, commit_sha: str, commit_url: str) -> str:
    if not commit_sha:
        return f"#### {title}"
    short_sha = commit_sha[:7]
    commit = f"[`{short_sha}`]({commit_url})" if commit_url else f"`{short_sha}`"
    return f"#### {title} · {commit}"


@dataclass(frozen=True)
class _Row:
    header: str
    path: str = ""
    line_start: int | None = None
    line_end: int | None = None
    confidence: int | None = None
    finding_id: str | None = None


def _open_findings(issues: Any) -> list[_Row]:
    """Return one row per open finding; a finding without a file stays in the table, unlinked."""
    if not isinstance(issues, list):
        return []
    rows = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        finding = Finding.from_review_issue(issue)
        if finding is not None:
            normalized = normalize_finding(finding)
            rows.append(_Row(header=finding.header or "Finding", path=finding.path, line_start=finding.line_start,
                             line_end=finding.line_end, confidence=finding.confidence,
                             finding_id=normalized["finding_id"] if normalized else None))
            continue
        header = str(issue.get("issue_header") or "").strip()
        content = str(issue.get("issue_content") or "").strip()
        if not (header or content):
            continue
        if header.lower() == "possible bug":
            header = "Possible Issue"
        rows.append(_Row(header=header or "Finding"))
    return rows


def _count_findings(count: int) -> str:
    if count == 1:
        return t("review.compact_open_finding_one")
    return t("review.compact_open_findings_many", count=count)


def _risk_text(value: Any) -> str:
    risk = str(value or "").strip().lower().replace("_", " ")
    return risk.capitalize()


def _verdict_alert(review: dict, open_count: int) -> str:
    recommendation = review.get("merge_recommendation")
    if recommendation not in _ALERTS:
        return ""
    kind, label_key = _ALERTS[recommendation]
    segments = [f"**{t(label_key)}**"]
    if recommendation != "no_concerns_found":
        segments.append(_count_findings(open_count))
    risk = _risk_text(review.get("risk_level"))
    if risk:
        segments.append(f"{t('review.compact_risk')}: {risk}")
    return f"> [!{kind}]\n> " + " · ".join(segments)


def _cell(text: str) -> str:
    escaped = " ".join(text.split()).replace("|", "\\|")
    return escaped.replace("[", "\\[").replace("]", "\\]")


def _confidence_marker(confidence: int | None) -> str:
    if confidence is None:
        return "🟠"
    if confidence >= 9:
        return "🔴"
    if confidence >= 7:
        return "🟠"
    return "🟡"


def _finding_link(row: _Row, finding_urls: Mapping[str, str], git_provider) -> str:
    header = _cell(row.header)
    url = finding_urls.get(row.finding_id or "")
    start = row.line_start
    if not url and row.path and git_provider is not None and start is not None and start > 0:
        url = git_provider.get_line_link(row.path, start, row.line_end or start)
    return f"[{header}]({url})" if url else header


def _location(row: _Row) -> str:
    if not row.path:
        return ""
    location = row.path
    if row.line_start:
        location += f":{row.line_start}"
        if row.line_end and row.line_end != row.line_start:
            location += f"-{row.line_end}"
    return _markdown_code_span(location)


def _findings_section(findings: list[_Row], resolved_count: int, threads_resolved: bool,
                      finding_urls: Mapping[str, str], git_provider) -> str:
    if not findings:
        if resolved_count and threads_resolved:
            return t("review.compact_no_open_findings_fixed", count=resolved_count)
        if resolved_count:
            return t("review.compact_no_open_findings_fixed_open_threads", count=resolved_count)
        return t("review.compact_no_open_findings")
    summary = t("review.compact_open_findings", count=len(findings))
    if resolved_count:
        summary += " · " + t("review.compact_fixed_by_last_push", count=resolved_count)
    lines = [
        f"<details><summary>{summary}</summary>",
        "",
        f"| | {t('review.compact_table_finding')} | {t('review.compact_table_where')} |",
        "|---|---|---|",
    ]
    for row in findings:
        link = _finding_link(row, finding_urls, git_provider)
        lines.append(f"| {_confidence_marker(row.confidence)} | {link} | {_location(row)} |")
    lines.append("")
    if resolved_count and threads_resolved:
        lines.extend([t("review.compact_threads_resolved"), ""])
    lines.append("</details>")
    return "\n".join(lines)


def _merge_checks_section(checks: Any) -> str:
    if not isinstance(checks, list):
        return ""
    rows = []
    counts = dict.fromkeys(_CHECK_KINDS, 0)
    for check in checks:
        if not isinstance(check, dict):
            continue
        name = _cell(str(check.get("name") or ""))
        if not name:
            continue
        if check.get("passed") is True:
            mark, kind = "✅", "passed"
        elif check.get("ignored") is True:
            mark, kind = "➖", "ignored"
        else:
            mark, kind = "⚠️", "failed"
        counts[kind] += 1
        rows.append(f"| {mark} {name} | {_cell(str(check.get('detail') or ''))} |")
    if not rows:
        return ""
    parts = [t(f"review.compact_checks_{kind}", count=counts[kind]) for kind in _CHECK_KINDS if counts[kind]]
    summary = " · ".join(parts)
    return "\n".join([
        f"<details><summary>{t('review.compact_merge_checks', summary=summary)}</summary>",
        "",
        f"| {t('review.compact_table_check')} | {t('review.compact_table_result')} |",
        "|---|---|",
        *rows,
        "",
        "</details>",
    ])


def _effort_text(value: Any) -> str | None:
    text = str(value).strip()
    if text.isnumeric():
        level = int(text)
    else:
        try:
            level = int(text.split(",")[0])
        except ValueError:
            return None
    level = max(1, min(5, level))
    return f"{level} {'🔵' * level}{'⚪' * (5 - level)}"


def _flatten(value: Any) -> str:
    if isinstance(value, Mapping):
        return "; ".join(f"{key}: {_flatten(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return "; ".join(_flatten(item) for item in value)
    return str(value)


def _priority_files_text(value: Any) -> str:
    files = [str(item).strip() for item in value] if isinstance(value, list) else []
    files = [file for file in files if file]
    return ", ".join(_markdown_code_span(file) for file in files) if files else t("review.compact_none")


def _guide_row(key: str, value: Any, open_count: int) -> tuple[str, str] | None:
    """Return the (label, cell) pair for one reviewer guide field, or None when it has no row."""
    name = key.lower()
    if name.startswith("estimated_effort_to_review"):
        text = _effort_text(value)
        return (f"⏱️ **{t('review.compact_effort_to_review')}**", text) if text else None
    if name == "review_priority_files":
        return f"📂 **{t('review.compact_priority_files')}**", _priority_files_text(value)
    if name == "relevant_tests":
        text = str(value).strip().lower()
        return f"🧪 **{t('review.compact_tests')}**", t("review.no_relevant_tests" if is_value_no(text)
                                                 else "review.contains_tests")
    if name == "security_concerns":
        if is_value_no(value):
            return f"🔒 **{t('review.compact_security')}**", t("review.no_security_concerns")
        return f"🔒 **{t('review.compact_security')}**", _cell(html.escape(_flatten(value)))
    if name == "key_issues_to_review":
        text = t("review.compact_key_issues_open", count=open_count) if open_count else t("review.compact_none")
        return f"⚡ **{t('review.compact_key_issues')}**", text
    if name == "risk_level":
        return f"⚠️ **{t('review.compact_risk')}**", _cell(html.escape(_risk_text(value)))
    label = key.replace("_", " ").capitalize()
    return f"**{label}**", _cell(html.escape(_flatten(value)))


# Rendered by the legacy converter as their own table rows, so the compact comment keeps their content.
_LEGACY_BLOCK_KEYS = ("structural_reach", "risk_checks", "deterministic_risk", "failure_modes", "artifact_findings")
_GUIDE_SKIPPED_KEYS = ("merge_recommendation", "merge_recommendation_checks", "todo_summary", *_LEGACY_BLOCK_KEYS)


def _legacy_blocks(review: dict, git_provider) -> str:
    blocks = {key: value for key, value in review.items() if key in _LEGACY_BLOCK_KEYS and value not in _EMPTY_VALUES}
    if not blocks:
        return ""
    rendered = convert_to_markdown_v2({"review": blocks}, True, git_provider=git_provider)
    _, found, rows = rendered.partition("<table>\n")
    return f"<table>\n{rows}" if found else ""


def _reviewer_guide_section(review: dict, open_count: int, *, risk_in_alert: bool) -> str:
    rows = []
    for key, value in review.items():
        if key in _GUIDE_SKIPPED_KEYS or (value in _EMPTY_VALUES and key != "key_issues_to_review"):
            continue
        if key == "risk_level" and risk_in_alert:
            continue
        row = _guide_row(key, value, open_count)
        if row is not None and row[1]:
            rows.append(f"| {row[0]} | {row[1]} |")
    if not rows:
        return ""
    return "\n".join([
        f"<details><summary>{t('review.compact_reviewer_guide')}</summary>",
        "",
        "| | |",
        "|---|---|",
        *rows,
        "",
        "</details>",
    ])
