"""Writing-style block in the /review, /describe (also its large-PR prompts), /ask and /ask_line system prompts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from jinja2 import Environment, StrictUndefined, select_autoescape

from pr_agent.algo.cli_args import CliArgs
from pr_agent.algo.setting_utils import get_writing_style_context
from pr_agent.commands import pr_description, pr_line_questions, pr_questions, pr_reviewer
from pr_agent.config_loader import get_settings
from pr_agent.config_security import is_repo_host_only_key
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

STYLE_MARKER = "Writing style (Simplified Technical English):"
STYLE_BLOCK = "{% if writing_style %}\n\n{{ writing_style }}{% endif %}"


def _provider():
    provider = MagicMock()
    provider.pr.title = "Title"
    provider.is_supported.return_value = True
    provider.supports_threaded_pr_questions.return_value = False
    provider.supports_thread_resolution.return_value = False
    provider.get_languages.return_value = {"Python": 100}
    provider.get_files.return_value = ["src/example.py"]
    provider.get_commit_messages.return_value = ""
    provider.get_pr_description.return_value = ("desc", [])
    provider.get_pr_branch.return_value = "feature"
    return provider


def _ai_handler():
    return lambda: SimpleNamespace(main_pr_language=None)


def _build_reviewer(monkeypatch):
    monkeypatch.setattr(pr_reviewer, "get_git_provider_with_context", lambda pr_url: _provider())
    monkeypatch.setattr(pr_reviewer, "get_main_pr_language", lambda languages, files: "Python")
    return pr_reviewer.PRReviewer("https://example/pr/1", ai_handler=_ai_handler())


def _build_description(monkeypatch):
    monkeypatch.setattr(pr_description, "get_git_provider_with_context", lambda pr_url: _provider())
    monkeypatch.setattr(pr_description, "get_main_pr_language", lambda languages, files: "Python")
    return pr_description.PRDescription("https://example/pr/1", ai_handler=_ai_handler())


def _build_questions(monkeypatch):
    monkeypatch.setattr(pr_questions, "get_git_provider_for_command", lambda url: _provider())
    monkeypatch.setattr(pr_questions, "get_main_pr_language", lambda languages, files: "Python")
    return pr_questions.PRQuestions("https://example/pr/1", args=["Why?"], ai_handler=_ai_handler())


def _build_line_questions(monkeypatch):
    monkeypatch.setattr(pr_line_questions, "get_git_provider_for_command", lambda url: _provider())
    return pr_line_questions.PR_LineQuestions("https://example/pr/1", args=["Why?"], ai_handler=_ai_handler())


def _render_system(template, variables):
    environment = Environment(autoescape=select_autoescape(default_for_string=False), undefined=StrictUndefined)
    return environment.from_string(template).render(variables)


COMMANDS = [
    pytest.param(_build_reviewer, lambda: get_settings().pr_review_prompt.system, id="review"),
    pytest.param(_build_description, lambda: get_settings().pr_description_prompt.system, id="describe"),
    pytest.param(_build_description, lambda: get_settings().pr_description_only_files_prompts.system,
                 id="describe_large_pr_files"),
    pytest.param(_build_description, lambda: get_settings().pr_description_only_description_prompts.system,
                 id="describe_large_pr_description"),
    pytest.param(_build_questions, lambda: get_settings().pr_questions_prompt.system, id="ask"),
    pytest.param(_build_line_questions, lambda: get_settings().pr_line_questions_prompt.system, id="ask_line"),
]


@pytest.fixture
def concise_output_setting():
    saved = snapshot_settings(("config.concise_output",))
    yield get_settings()
    restore_settings(saved)


@pytest.mark.parametrize("build, template", COMMANDS)
def test_default_prompt_includes_style_block_once(monkeypatch, concise_output_setting, build, template):
    command = build(monkeypatch)

    prompt = _render_system(template(), command.vars)

    assert prompt.count(STYLE_MARKER) == 1
    assert f"\n\n{STYLE_MARKER}" in prompt
    assert f"\n\n\n{STYLE_MARKER}" not in prompt
    assert get_settings().writing_style.text.strip() in prompt


@pytest.mark.parametrize("build, template", COMMANDS)
def test_disabled_prompt_omits_style_block(monkeypatch, concise_output_setting, build, template):
    concise_output_setting.set("config.concise_output", False)
    command = build(monkeypatch)

    prompt = _render_system(template(), command.vars)

    assert STYLE_MARKER not in prompt
    assert command.vars["writing_style"] == ""


@pytest.mark.parametrize("build, template", COMMANDS)
def test_disabled_prompt_is_unchanged_by_the_style_block(monkeypatch, concise_output_setting, build, template):
    concise_output_setting.set("config.concise_output", False)
    command = build(monkeypatch)
    without_block = template().replace(STYLE_BLOCK, "")

    assert without_block != template()
    assert _render_system(template(), command.vars) == _render_system(without_block, command.vars)


@pytest.mark.parametrize("value, expected", [(True, True), (False, False), ("false", False), ("off", False)])
def test_concise_output_reads_bool_or_string(concise_output_setting, value, expected):
    concise_output_setting.set("config.concise_output", value)

    assert bool(get_writing_style_context()) is expected


def test_repo_settings_may_set_concise_output():
    assert not is_repo_host_only_key("config", "concise_output")


def test_comment_arguments_may_not_set_concise_output():
    accepted, _ = CliArgs.validate_user_args(["--config.concise_output=false"])

    assert not accepted
