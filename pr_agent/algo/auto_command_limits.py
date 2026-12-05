"""Size limits that stop automatic commands on PRs too large for an unattended review."""

from pr_agent.algo.i18n import t
from pr_agent.algo.merge_verdict import count_changed_lines


def _over(value: int | None, limit: int) -> bool:
    return limit > 0 and value is not None and value > limit


def diff_size(diff_files) -> tuple[int | None, int | None]:
    """Return the changed file and line counts of a diff, None for a count that cannot be determined."""
    files = len(diff_files) if isinstance(diff_files, (list, tuple)) else None
    return files, count_changed_lines(diff_files)


def exceeded_limits(files: int | None, lines: int | None, max_files: int, max_lines: int) -> dict | None:
    """Return the counts and limits when a count exceeds its limit, else None.

    A limit of 0 or less is disabled. A count that cannot be determined (None) never triggers its limit.
    """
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
