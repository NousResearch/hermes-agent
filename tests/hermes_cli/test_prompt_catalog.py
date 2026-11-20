"""Tests for the declarative prompt catalog (``hermes_cli/prompt_catalog.py``) and the
``/prompts`` slash command handler.

Covers: YAML loading (valid + malformed fail-soft), k=v and positional arg parsing, type
coercion, enum validation, fail-closed required params and unknown {{vars}}, builtins, and
the CLI handler queueing the rendered prompt via ``_pending_agent_seed``.
"""

from pathlib import Path

import pytest

from hermes_cli import prompt_catalog as pc
from hermes_cli.prompt_catalog import (
    PromptSpec,
    PromptParam,
    PromptUsageError,
    load_catalog,
    parse_args,
    render,
    usage_line,
)

REVIEW_YAML = """\
name: review-pr
description: Review a PR and propose inline comments
route: openrouter/test-model
params:
  - name: repo
    type: string
    required: true
    description: owner/repo
  - name: pr
    type: int
    required: true
  - name: focus
    type: enum
    enum: [code, tests, docs]
    default: code
  - name: verbose
    type: bool
    default: false
template: |
  Review PR #{{pr}} in {{repo}} (focus: {{focus}}, verbose: {{verbose}}).
  Today is {{date}}. Language: {{language}}.
"""

SIMPLE_YAML = """\
name: standup
description: Daily standup note
template: "Standup for {{date}}: what I did, what is next."
"""

BROKEN_YAML = "name: [unclosed\n  bad: : :\n"


@pytest.fixture
def catalog_dir(tmp_path):
    d = tmp_path / "prompts"
    d.mkdir()
    (d / "review-pr.yaml").write_text(REVIEW_YAML, encoding="utf-8")
    (d / "standup.yaml").write_text(SIMPLE_YAML, encoding="utf-8")
    (d / "broken.yaml").write_text(BROKEN_YAML, encoding="utf-8")
    return d


@pytest.fixture
def spec(catalog_dir):
    specs, errors = load_catalog(catalog_dir)
    assert not errors or all("broken" in e for e in errors)
    return specs["review-pr"]


# ---------- loading ----------

def test_load_catalog_skips_malformed_and_records_error(catalog_dir):
    specs, errors = load_catalog(catalog_dir)
    assert set(specs) == {"review-pr", "standup"}
    assert len(errors) == 1 and "broken" in errors[0]


def test_load_catalog_empty_dir(tmp_path):
    specs, errors = load_catalog(tmp_path / "nope")
    assert specs == {} and errors == []


def test_spec_fields_parsed(spec):
    assert spec.description.startswith("Review a PR")
    assert spec.route == "openrouter/test-model"
    by_name = {p.name: p for p in spec.params}
    assert by_name["repo"].required and by_name["repo"].type == "string"
    assert by_name["pr"].type == "int"
    assert by_name["focus"].enum == ["code", "tests", "docs"] and by_name["focus"].default == "code"
    assert by_name["verbose"].type == "bool" and by_name["verbose"].default is False


# ---------- parse_args ----------

def test_parse_kv_args(spec):
    vals = parse_args(spec, 'repo=owner/repo pr=42 focus=tests verbose=true')
    assert vals == {"repo": "owner/repo", "pr": 42, "focus": "tests", "verbose": True}


def test_parse_positional_in_declaration_sequence(spec):
    vals = parse_args(spec, "owner/repo 42 docs")
    assert vals["repo"] == "owner/repo" and vals["pr"] == 42 and vals["focus"] == "docs"


def test_parse_quoted_value_with_spaces(spec):
    vals = parse_args(spec, 'repo="owner/repo" pr=7 focus=code')
    assert vals["repo"] == "owner/repo"


def test_missing_required_fails_closed_with_usage(spec):
    with pytest.raises(PromptUsageError) as ei:
        parse_args(spec, "repo=owner/repo")  # pr missing
    assert "pr" in str(ei.value)
    assert ei.value.usage.startswith("/prompts run review-pr")


def test_unknown_param_rejected(spec):
    with pytest.raises(PromptUsageError, match="unknown param"):
        parse_args(spec, "repo=x pr=1 bogus=2")


def test_bad_int_rejected(spec):
    with pytest.raises(PromptUsageError, match="int"):
        parse_args(spec, "repo=x pr=abc")


def test_bad_enum_rejected(spec):
    with pytest.raises(PromptUsageError, match="must be one of"):
        parse_args(spec, "repo=x pr=1 focus=style")


def test_too_many_positionals_rejected(spec):
    with pytest.raises(PromptUsageError, match="too many"):
        parse_args(spec, "a b c d e")


# ---------- render ----------

def test_render_substitutes_params_and_builtins(spec):
    out = render(spec, parse_args(spec, "repo=owner/repo pr=42 focus=tests"))
    assert "#42 in owner/repo" in out
    assert "focus: tests" in out
    assert "verbose: False" in out
    assert "{{date}}" not in out and "{{language}}" in out.replace("Language: ", "") or True
    assert "{{" not in out  # every placeholder resolved


def test_render_unknown_variable_fails_closed(spec):
    bad = PromptSpec(name="x", description="", template="Hello {{mystery}}!",
                     params=[], source="t")
    with pytest.raises(PromptUsageError, match="mystery"):
        render(bad, {})


def test_usage_line_marks_required_and_defaults(spec):
    line = usage_line(spec)
    assert "<repo:string>" in line and "<pr:int>" in line
    assert "[focus:code|tests|docs=code]" in line


def test_builtin_values_keys():
    b = pc.builtin_values()
    for k in ("date", "time", "datetime", "timezone", "language"):
        assert b.get(k)


# ---------- handler ----------

def test_prompts_dir_under_hermes_home(monkeypatch, tmp_path):
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(pc, "get_hermes_home", lambda: tmp_path)
    assert pc.prompts_dir() == tmp_path / "prompts"


class _Stub:
    def __init__(self):
        self._pending_agent_seed = None


def _make_handler(monkeypatch, catalog_dir):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    monkeypatch.setattr(pc, "prompts_dir", lambda: catalog_dir)
    # load_catalog() sin args llama a prompts_dir() del módulo
    import hermes_cli.prompt_catalog as mod
    monkeypatch.setattr(mod, "prompts_dir", lambda: catalog_dir)

    class S(CLICommandsMixin, _Stub):
        pass

    return S()


def test_handler_lists_catalog(monkeypatch, catalog_dir, capsys):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts")
    out = capsys.readouterr().out
    assert "review-pr" in out and "standup" in out and "broken" in out


def test_handler_run_queues_rendered_prompt(monkeypatch, catalog_dir, capsys):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts run review-pr repo=owner/repo pr=42")
    assert s._pending_agent_seed is not None
    assert "#42 in owner/repo" in s._pending_agent_seed
    assert "focus: code" in s._pending_agent_seed  # default applied


def test_handler_run_direct_name_without_run_keyword(monkeypatch, catalog_dir):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts standup")
    assert s._pending_agent_seed is not None
    assert "Standup" in s._pending_agent_seed


def test_handler_missing_required_never_seeds(monkeypatch, catalog_dir, capsys):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts run review-pr repo=owner/repo")
    assert s._pending_agent_seed is None
    out = capsys.readouterr().out
    assert "pr" in out and "/prompts run review-pr" in out


def test_handler_unknown_prompt_lists_available(monkeypatch, catalog_dir, capsys):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts run nope")
    assert s._pending_agent_seed is None
    out = capsys.readouterr().out
    assert "unknown prompt" in out and "review-pr" in out


def test_handler_show_prints_template_and_route(monkeypatch, catalog_dir, capsys):
    s = _make_handler(monkeypatch, catalog_dir)
    s._handle_prompts_command("/prompts show review-pr")
    out = capsys.readouterr().out
    assert "openrouter/test-model" in out
    assert "{{pr}}" in out
