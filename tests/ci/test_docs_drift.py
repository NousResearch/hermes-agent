"""Docs drift ratchet: every DEFAULT_CONFIG key and slash command is documented, or baselined.

The checker lives in scripts/ci/check_docs_drift.py; this test is how CI runs it (the Python lane
already carries the repo's dependencies). Only NEW gaps fail."""
from __future__ import annotations

import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

from cron import after_trigger
from cron.jobs import parse_schedule
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.main import _build_cli_parser

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "apps" / "docs" / "content"
SCRIPT = ROOT / "scripts" / "ci" / "check_docs_drift.py"


@pytest.fixture(scope="module")
def drift():
    spec = importlib.util.spec_from_file_location("check_docs_drift", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_docs_drift"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gaps(drift):
    return drift.find_gaps()


def test_no_new_undocumented_config_keys_or_slash_commands(drift, gaps):
    new, _ = drift.compare(gaps, drift._load_baseline())
    assert not any(new.values()), drift.failure_message(new)
    # Documenting a baselined key never fails a PR (that would punish the fix); the script
    # prints a note and `--update` prunes the baseline whenever someone gets to it.


def test_detects_each_documentation_form(drift, monkeypatch):
    docs = (
        "Set `agent.max_turns` to cap a run.\n"
        "Every `auxiliary.<task>.timeout` is in seconds; `display.pet.*` tunes the pet.\n"
        "Per model: `providers.<id>.models.<model>.timeout_seconds`.\n"
        "```yaml\ncompression:\n  threshold: 0.5\n```\n"
        "This sentence has emphasis on *agent.* things.\n"
    )
    monkeypatch.setattr(drift, "_docs_text", lambda: docs)
    monkeypatch.setattr(drift, "config_leaves", lambda: [
        "agent.max_turns", "auxiliary.vision.timeout", "display.pet.size",
        "compression.threshold", "agent.secret_knob", "auxiliary.vision.api_key",
        "providers.nous.models.hermes.timeout_seconds"])
    monkeypatch.setattr(drift, "slash_commands", list)
    assert drift.find_gaps()["config"] == ["agent.secret_knob", "auxiliary.vision.api_key"]


def _defaults(mapping, prefix=""):
    # Some resource attribute names contain literal dots; flatten from the config side.
    for name, value in mapping.items():
        key = prefix + name
        if isinstance(value, dict) and value:
            yield from _defaults(value, key + ".")
        else:
            yield key, value


def test_advanced_settings_show_current_defaults():
    defaults = dict(_defaults(DEFAULT_CONFIG))
    for lang in ("en", "zh-Hans"):
        page = CONTENT / lang / "reference/advanced-settings.md"
        rows = [line for line in page.read_text(encoding="utf-8").splitlines() if line.startswith("| `")]
        assert rows, page
        for row in rows:
            key, literal = re.findall(r"`([^`]+)`", row)[:2]
            value = json.loads(literal)
            assert type(value) is type(defaults[key]) and value == defaults[key], (page, key, defaults[key])


def test_reference_lists_advertised_tool_actions():
    """Use the stock tool schemas, not the plugins installed on the developer's machine."""
    reference = (CONTENT / "en/reference/tools-reference.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `([a-z_]+)` \| (.*)$", reference, re.MULTILINE))
    for path in (ROOT / "tests/fixtures/prompt_surface/tools").glob("*.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        actions = schema["parameters"].get("properties", {}).get("action", {}).get("enum", [])
        if actions:
            name = schema["name"]
            documented = re.findall(r"[`'\"]([a-z_]+)[`'\"]", rows[name])
            missing = set(actions).difference(documented)
            assert not missing, f"{name} actions missing from tools-reference.md: {sorted(missing)}"


def test_automation_cli_examples_parse_without_dispatch(monkeypatch):
    parser, _ = _build_cli_parser()
    for lang in ("en", "zh-Hans"):
        for guide in ("user-guide/features/cron.md", "guides/pipe-script-output.md"):
            page = CONTENT / lang / guide
            text = page.read_text(encoding="utf-8").replace("\\\n", " ")
            examples = re.findall(r"^hermes ((?:cron|send) .+)$", text, re.MULTILINE)
            assert examples, page
            created: dict = {}
            for line in examples:
                if "[..." in line:
                    continue  # Synopsis, not an invocation.
                try:
                    # Stop at a shell comment, not a channel like discord:#ops or a quoted prompt.
                    lexer = shlex.shlex(line, posix=True)
                    lexer.whitespace_split = True
                    lexer.commenters = ""
                    args = []
                    for token in lexer:
                        if token in {"#", "||"}:
                            break
                        args.append(token)
                    parsed = parser.parse_args(args)
                    if args[:2] == ["cron", "create"]:
                        if parsed.schedule.startswith("after "):  # names a job an earlier example creates
                            monkeypatch.setattr(after_trigger, "_find", lambda ref: created.get(ref))
                        parse_schedule(parsed.schedule)
                        created[parsed.name] = {"id": "example", "name": parsed.name}
                except (SystemExit, ValueError) as exc:
                    pytest.fail(f"{page}: invalid CLI example: hermes {line} ({exc})")
