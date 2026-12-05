from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger


def _as_bool_setting(value, default: bool = False, *, setting_name: str | None = None) -> bool:
    """Interpret a configured value as a boolean, warning when a named value is invalid."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes", "on"):
            return True
        if normalized in ("false", "0", "no", "off"):
            return False
    if setting_name:
        get_logger().warning(
            f"Unrecognized boolean value for {setting_name}: {value!r}; using default {default}"
        )
    return default


def hide_outdated_comments_enabled() -> bool:
    return _as_bool_setting(get_settings().config.get("hide_outdated_comments", True), default=True,
                            setting_name="config.hide_outdated_comments")


def get_writing_style_context() -> str:
    """Return the writing-style prompt block, or an empty string when concise_output is off."""
    settings = get_settings()
    if not _as_bool_setting(settings.config.get("concise_output", True), True, setting_name="config.concise_output"):
        return ""
    return settings.writing_style.text


def _as_ssl_verify_setting(value, default=True):
    """Interpret an SSL verify setting, leaving a custom CA bundle path unchanged.

    Env vars and TOML often deliver ``"false"`` as a string. requests treats any
    non-empty string as a CA bundle path, so that value would not disable
    verification unless it is converted to a bool first.
    """
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    if value is None:
        return default
    return value


def normalize_setting_list(value, *, split_commas: bool = False) -> list:
    """Return a setting value as a list without iterating plain strings by character."""
    if not value:
        return []
    if isinstance(value, str):
        if split_commas:
            return [item.strip() for item in value.split(",") if item.strip()]
        return [value]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def review_published_as_check_run(git_provider) -> bool:
    """Whether ``/review`` publishes to a GitHub Check Run instead of a comment."""
    return bool(getattr(getattr(get_settings(), "github", None), "publish_as_check_run", False)
                and callable(getattr(git_provider, "_publish_check_run", None)))
