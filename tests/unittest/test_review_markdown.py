from types import SimpleNamespace
from unittest.mock import MagicMock

from pr_agent.algo.findings import Finding
from pr_agent.algo.review_finding_state import (
    append_review_state,
    attach_finding_urls,
    finding_urls,
    normalize_finding,
    parse_review_state,
    reconcile_review_findings,
)
from pr_agent.algo.review_markdown import convert_to_compact_review_markdown
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider

SHA = "a71d2c0123456789abcdef0123456789abcdef01"
COMMIT_URL = "https://example.test/pr/1/commits/a71d2c0"


def _issue(path, header, start, end, confidence=None):
    issue = {
        "relevant_file": path,
        "issue_header": header,
        "issue_content": f"{header} content",
        "start_line": start,
        "end_line": end,
    }
    if confidence is not None:
        issue["confidence"] = confidence
    return issue


def _render(review, **kwargs):
    kwargs.setdefault("title", "PR Reviewer Guide")
    kwargs.setdefault("commit_sha", SHA)
    kwargs.setdefault("commit_url", COMMIT_URL)
    return convert_to_compact_review_markdown({"review": review}, **kwargs)


def test_changes_required_shows_verdict_once_in_warning_alert():
    review = {
        "merge_recommendation": "changes_required",
        "risk_level": "medium",
        "key_issues_to_review": [
            _issue("tools/changelog_stats.py", "SQL Injection", 20, 20, confidence=9),
            _issue("tools/changelog_stats.py", "Duplicate Data", 16, 21, confidence=7),
        ],
    }

    markdown = _render(review)

    assert "> [!WARNING]\n> **Changes requested** · 2 open findings · Risk: Medium" in markdown
    assert markdown.count("Risk:") == 1
    assert "<summary>Open findings: 2</summary>" in markdown
    assert "| 🔴 |" in markdown and "| 🟠 |" in markdown


def test_no_concerns_without_open_findings_reports_fixed_count():
    review = {"merge_recommendation": "no_concerns_found", "risk_level": "low", "key_issues_to_review": []}

    markdown = _render(review, resolved_count=4, threads_resolved=True)

    assert "> [!TIP]\n> **No concerns found** · Risk: Low" in markdown
    assert "No open findings. 4 fixed, threads resolved." in markdown
    assert "<summary>Open findings" not in markdown
    assert "approved" not in markdown


def test_fixed_findings_claim_resolved_threads_only_when_the_provider_resolved_them():
    clean = {"merge_recommendation": "no_concerns_found", "risk_level": "low", "key_issues_to_review": []}
    open_review = {"key_issues_to_review": [_issue("a.py", "Bug", 1, 1)]}

    assert "No open findings. 4 fixed.\n" in _render(clean, resolved_count=4)
    assert "threads resolved" not in _render(clean, resolved_count=4)
    assert "Threads of fixed findings are resolved." not in _render(open_review, resolved_count=1)
    assert "Threads of fixed findings are resolved." in _render(open_review, resolved_count=1, threads_resolved=True)


def test_finding_links_to_its_thread_url_or_to_the_line():
    review = {
        "merge_recommendation": "needs_review",
        "key_issues_to_review": [
            _issue("a.py", "Threaded", 3, 3),
            _issue("b.py", "Unthreaded", 5, 7),
        ],
    }
    first_id = _finding_id("a.py", "Threaded")
    git_provider = MagicMock()
    git_provider.get_line_link.return_value = "https://example.test/b.py#L5-L7"

    markdown = _render(review, finding_urls={first_id: "https://example.test/pr/1#note_9"},
                       git_provider=git_provider)

    assert "[Threaded](https://example.test/pr/1#note_9)" in markdown
    assert "[Unthreaded](https://example.test/b.py#L5-L7)" in markdown
    git_provider.get_line_link.assert_called_once_with("b.py", 5, 7)


def test_reviewer_guide_is_left_out_when_disabled():
    review = {
        "merge_recommendation": "no_concerns_found",
        "estimated_effort_to_review_[1-5]": "2",
        "review_priority_files": ["tools/changelog_stats.py"],
    }

    assert "Reviewer guide" not in _render(review, show_reviewer_guide=False)
    guide = _render(review, show_reviewer_guide=True)
    assert "<summary>Reviewer guide</summary>" in guide
    assert "2 🔵🔵⚪⚪⚪" in guide


def test_heading_is_level_four_with_short_sha_and_commit_link():
    markdown = _render({"merge_recommendation": "no_concerns_found"})

    assert markdown.splitlines()[0] == f"#### PR Reviewer Guide · [`a71d2c0`]({COMMIT_URL})"


def test_risk_level_moves_to_the_guide_when_no_verdict_alert_shows_it():
    without_alert = _render({"risk_level": "high"})
    with_alert = _render({"merge_recommendation": "needs_review", "risk_level": "high"})

    assert "> [!" not in without_alert
    assert "| ⚠️ **Risk** | High |" in without_alert
    assert "Risk: High" in with_alert
    assert "**Risk**" not in with_alert


def test_merge_checks_count_each_result_and_list_every_check():
    checks = [
        {"name": "Tests", "passed": True, "detail": "covered"},
        {"name": "Docs", "ignored": True, "detail": "n/a"},
        {"name": "Secrets", "passed": False, "detail": "token | leaked"},
        {"name": "Lint", "passed": True},
        "not a check",
        {"name": "", "passed": True},
    ]

    markdown = _render({"merge_recommendation_checks": checks})

    assert "<details><summary>Merge checks: 2 passed · 1 ignored · 1 failed</summary>" in markdown
    assert ("| Check | Result |\n|---|---|\n| ✅ Tests | covered |\n| ➖ Docs | n/a |\n"
            "| ⚠️ Secrets | token \\| leaked |\n| ✅ Lint |  |\n") in markdown


def test_merge_checks_summary_leaves_out_kinds_without_checks():
    markdown = _render({"merge_recommendation_checks": [{"name": "Tests", "passed": True},
                                                        {"name": "Secrets", "passed": False}]})

    assert "<summary>Merge checks: 1 passed · 1 failed</summary>" in markdown
    assert "ignored" not in markdown
    assert "Merge checks" not in _render({"merge_recommendation_checks": ["not a check"]})


def test_legacy_rows_pass_through_as_a_table_and_stay_out_of_the_guide():
    review = {
        "structural_reach": {"band": "High", "level": 2, "factors": [{"label": "Dependents", "value": "12 projects"}],
                             "driver": "reach"},
        "risk_checks": {"has_findings": True, "sensitive_paths": [{"file": "auth/token.py"}]},
        "deterministic_risk": {"has_findings": True, "deleted_files": ["old/config.py"]},
        "failure_modes": [{"what": "Cache never expires", "where": "cache.py", "trigger": "restart",
                           "detected_by": "none", "covered_in_this_pr": False}],
        "artifact_findings": [{"kind": "test_failure", "fact": "test_login fails",
                               "evidence": "FAILED tests/test_login.py", "quoted": True}],
        "estimated_effort_to_review_[1-5]": "2",
    }

    markdown = _render(review)
    _, _, table = markdown.partition("<table>\n")
    guide = markdown.partition("<summary>Reviewer guide</summary>")[2].partition("</details>")[0]

    assert table.rstrip().endswith("</table>")
    assert "<strong>Structural reach</strong>: <strong>High</strong><br>Dependents: 12 projects" in table
    assert "<strong>Sensitive paths (1):</strong> <code>auth/token.py</code>" in table
    assert "<strong>Deleted files (1):</strong> <code>old/config.py</code>" in table
    assert "<strong>What:</strong> Cache never expires<br>" in table
    assert "<strong>Test failure:</strong> test_login fails<br>" in table
    assert "2 🔵🔵⚪⚪⚪" in guide
    for name in ("Structural", "Risk checks", "Deterministic", "Failure", "Artifact"):
        assert name not in guide


def test_empty_legacy_rows_add_no_table():
    assert "<table>" not in _render({"structural_reach": {}, "failure_modes": [], "artifact_findings": None})


def test_resolved_section_is_absent_and_state_marker_still_parses():
    previous = reconcile_review_findings(
        None, [_finding("a.py", "Old", "old body")], allow_resolution=False, head_sha="head-1"
    ).state
    resolved = reconcile_review_findings(previous, [], allow_resolution=True, head_sha="head-2").state

    body = append_review_state("Current review", resolved, include_resolved=False)
    parsed = parse_review_state(body)

    assert "Resolved" not in body
    assert parsed.valid
    assert [finding["state"] for finding in parsed.state["findings"]] == ["RESOLVED"]


def test_stored_thread_url_survives_a_carried_over_finding_and_round_trips():
    first = reconcile_review_findings(None, [_finding("a.py", "Kept", "kept body")], allow_resolution=False,
                                      head_sha="head-1")
    linked = attach_finding_urls(first, {first.state["findings"][0]["finding_id"]: "https://example.test/pr/1#note_5"})
    second = reconcile_review_findings(linked.state, [_finding("a.py", "Kept", "kept body")],
                                       allow_resolution=False, head_sha="head-2")
    parsed = parse_review_state(append_review_state("Review", second.state))

    assert list(finding_urls(parsed.state).values()) == ["https://example.test/pr/1#note_5"]


def _finding_id(path, header):
    return normalize_finding(Finding.from_review_issue(_issue(path, header, 3, 3)))["finding_id"]


def _finding(path, header, body):
    return {"path": path, "body": f"**{header}**\n\n{body}", "line_start": 1, "line_end": 1}


def test_github_inline_comment_url_comes_from_the_created_review_comments():
    posted_body = "Finding body\n<!-- marker -->"
    html_url = "https://github.com/o/r/pull/1#discussion_r77"
    pr = MagicMock()
    pr.create_review.return_value = SimpleNamespace(id=12)
    pr.get_single_review_comments.return_value = [SimpleNamespace(body=posted_body, html_url=html_url)]
    provider = GithubProvider.__new__(GithubProvider)
    provider.pr = pr
    provider.last_commit_id = "head"
    provider.max_comment_chars = 65000
    comments = [{"path": "a.py", "position": 3, "body": posted_body}]

    assert provider.publish_inline_comments(comments) is True

    pr.get_single_review_comments.assert_called_once_with(12)
    assert provider.get_published_inline_comment_urls() == {posted_body: html_url}


def test_github_inline_comment_still_publishes_when_url_lookup_fails():
    pr = MagicMock()
    pr.create_review.return_value = SimpleNamespace(id=12)
    pr.get_single_review_comments.side_effect = RuntimeError("rate limited")
    provider = GithubProvider.__new__(GithubProvider)
    provider.pr = pr
    provider.last_commit_id = "head"
    provider.max_comment_chars = 65000

    assert provider.publish_inline_comments([{"path": "a.py", "position": 3, "body": "Finding"}]) is True
    assert provider.get_published_inline_comment_urls() == {}


def test_gitlab_live_discussion_url_links_its_first_note_on_the_mr():
    mr = MagicMock()
    mr.web_url = "https://gitlab.example.test/g/p/-/merge_requests/3"
    mr.discussions.create.return_value = SimpleNamespace(attributes={"notes": [{"id": 42}]})
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.mr = mr
    provider.id_mr = 3

    created = provider._create_suggestion_note(
        False, "Finding body", {"position_type": "text"}, MagicMock(), MagicMock(filename="a.py"),
        "a.py", None, None, None, None,
    )

    assert created is True
    assert provider.get_published_inline_comment_urls() == {
        "Finding body": "https://gitlab.example.test/g/p/-/merge_requests/3#note_42"
    }


def test_published_finding_records_the_thread_url_of_its_location_marker():
    from pr_agent.commands.pr_reviewer import PRReviewer

    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer._finding_thread_urls = {}
    issue = _issue('a.py', 'Threaded', 3, 3)
    posted = {'Finding body <!-- marker: loc123 -->': 'https://example.test/pr/1#note_9'}

    reviewer._remember_finding_thread_url([issue], 'loc123', posted)

    assert reviewer._finding_thread_urls == {_finding_id('a.py', 'Threaded'): 'https://example.test/pr/1#note_9'}
