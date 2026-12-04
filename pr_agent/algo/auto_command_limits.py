"""Size limits that stop automatic commands on PRs too large for an unattended review."""

from pr_agent.algo.i18n import t
from pr_agent.algo.merge_verdict import count_changed_lines


def _over(value: int | None, limit: int) -> bool:
    return limit > 0 and value is not None and value > limit


def exceeded_limits(diff_files, max_files: int, max_lines: int) -> dict | None:
    """Return the counts and limits when the diff exceeds a limit, else None.

    A limit of 0 or less is disabled. A count that cannot be determined never triggers its limit.
    """
    files = len(diff_files) if isinstance(diff_files, (list, tuple)) else None
    lines = count_changed_lines(diff_files)
    if not (_over(files, max_files) or _over(lines, max_lines)):
        return None
    return {"files": files, "max_files": max_files, "lines": lines, "max_lines": max_lines}


def render_size_notice(exceeded: dict) -> str:
    clauses = []
    if _over(exceeded["files"], exceeded["max_files"]):
        clauses.append(t("auto_skip.size_files", count=f"{exceeded['files']:,}", limit=f"{exceeded['max_files']:,}"))
    if _over(exceeded["lines"], exceeded["max_lines"]):
        clauses.append(t("auto_skip.size_lines", count=f"{exceeded['lines']:,}", limit=f"{exceeded['max_lines']:,}"))
    changes = t("auto_skip.size_both", files=clauses[0], lines=clauses[1]) if len(clauses) == 2 else clauses[0]
    return f"> [!IMPORTANT]\n> {t('auto_skip.size', changes=changes)}"


def render_author_notice(author: str) -> str:
    return f"> [!IMPORTANT]\n> {t('auto_skip.author', author=author)}"
