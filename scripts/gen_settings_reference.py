#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Regenerate apps/docs/content/en/reference/settings.md: every setting, its default, where to override it.

Rows come from ``DEFAULT_CONFIG`` and the maps the code itself reads. Only two tables are kept by hand,
because the code has no map for them: :data:`FLAGS` (one-launch flags) and :data:`SINGLE_ENV` (variables
read at one place). tests/ci/test_settings_reference.py checks both against the parser and the readers,
and fails when the page is stale.

Usage: scripts/gen_settings_reference.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hermes_agent.compat.paths import current_path
from scripts.ci.check_docs_drift import _yaml_paths

DOCS = ROOT / "apps" / "docs" / "content" / "en"
OUTPUT = DOCS / "reference" / "settings.md"

# Flags that override one setting for one launch -> the setting. Not listed: a flag that saves its value
# (``hermes webapp --port``) or that has no setting behind it.
FLAGS: dict[str, str] = {
    "--model": "model.default",
    "--provider": "model.provider",
    "--reasoning": "agent.reasoning_effort",
    "--max-turns": "agent.max_turns",
    "--run-budget": "agent.run_budget_seconds",
    "--toolsets": "platform_toolsets",
    "--checkpoints": "checkpoints.enabled",
    "--accept-hooks": "hooks_auto_accept",
    "--yolo": "approvals.mode",
    "--tui": "display.interface",
    "--cli": "display.interface",
    "--native": "display.tui_native",
}

# Fields of the ``model:`` section. DEFAULT_CONFIG ships it as an empty string, so its walk cannot see them.
MODEL_FIELDS = (
    "aliases", "api_key", "api_mode", "auth_mode", "base_url", "codex_bin", "context_length", "default",
    "default_headers", "entra", "extra_headers", "key_env", "lmstudio_load_mode", "ollama_num_ctx", "openai_runtime",
    "persist_switch_by_default", "provider", "reasoning_efforts", "streaming", "supports_vision",
    "switch_context_confirm_tokens")

# The gateway applies config.yaml at startup, then reloads .env on each turn.
_RELOADED = "a value in `.env` wins again after the gateway's first message, unless it serves several profiles"

# (setting, variable, the variable beats config.yaml or a note when neither side always wins, file that reads it)
SINGLE_ENV: tuple[tuple[str, str, bool | str, str], ...] = (
    ("agent.max_turns", "HERMES_MAX_ITERATIONS", False, "gateway/run.py"),
    ("auxiliary.vision.model", "AUXILIARY_VISION_MODEL", False, "tools/vision_tools.py"),
    ("cron.max_parallel_jobs", "HERMES_CRON_MAX_PARALLEL", True, "cron/scheduler.py"),
    ("cron.media_send_timeout_seconds", "HERMES_CRON_MEDIA_SEND_TIMEOUT", True, "cron/scheduler_script.py"),
    ("cron.script_timeout_seconds", "HERMES_CRON_SCRIPT_TIMEOUT", True, "cron/scheduler_script.py"),
    ("cron.session_db_timeout_seconds", "HERMES_CRON_SESSION_DB_TIMEOUT", True, "cron/scheduler_script.py"),
    ("display.busy_steer_ack_enabled", "HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", True, "gateway/run.py"),
    ("display.language", "HERMES_LANGUAGE", True, "agent/i18n.py"),
    ("model.provider", "HERMES_INFERENCE_PROVIDER", False, "hermes_cli/runtime_provider.py"),
    ("gateway.platform_connect_timeout", "HERMES_GATEWAY_PLATFORM_CONNECT_TIMEOUT", True, "gateway/run.py"),
    ("gateway.respawn_storm.max_starts", "HERMES_GATEWAY_MAX_STARTS", True, "hermes_cli/gateway.py"),
    ("gateway.respawn_storm.window_seconds", "HERMES_GATEWAY_START_WINDOW_S", True, "hermes_cli/gateway.py"),
    ("gateway.startup_watchdog", "HERMES_STARTUP_WATCHDOG", True, "hermes_startup_watchdog.py"),
    ("gateway.startup_watchdog_timeout_seconds", "HERMES_STARTUP_WATCHDOG_TIMEOUT_S", True, "hermes_startup_watchdog.py"),
    ("gateway.trust_recent_files_seconds", "HERMES_MEDIA_TRUST_RECENT_SECONDS", _RELOADED, "gateway/run.py"),
    ("hooks_auto_accept", "HERMES_ACCEPT_HOOKS", "can only turn it on", "agent/shell_hooks/consent.py"),
    ("openrouter.response_cache", "HERMES_OPENROUTER_CACHE", True, "agent/auxiliary_client.py"),
    ("openrouter.response_cache_ttl", "HERMES_OPENROUTER_CACHE_TTL", True, "agent/auxiliary_client.py"),
    ("security.redact_secrets", "HERMES_REDACT_SECRETS", "wins in terminal commands", "gateway/run.py"),
    ("timezone", "HERMES_TIMEZONE", "wins outside the gateway", "hermes_time.py"),
    ("vertex.project_id", "VERTEX_PROJECT_ID", True, "agent/vertex_adapter.py"),
    ("vertex.region", "VERTEX_REGION", True, "agent/vertex_adapter.py"),
)

# gateway/run.py's bridge maps. The file runs the gateway's startup when imported, so they are read as source.
_GATEWAY_BRIDGES = {"_AGENT_ENV_BRIDGE": "agent", "_SESSIONS_ENV_BRIDGE": "sessions", "_DISPLAY_ENV_BRIDGE": "display"}
# Written by the gateway for its own processes; a value set by the user is overwritten at startup.
_INTERNAL_ENV = frozenset({"HERMES_TURN_LEASE_TIMEOUT"})

_INTRO = """\
---
title: "All Settings"
description: "Every Hermes setting with its default and the places you can override it"
---

<!-- GENERATED by scripts/gen_settings_reference.py from the code's own defaults: DO NOT EDIT. -->

# All Settings

Every setting below already has a default, so you never need to set any of them. To change one, use whichever of these suits you:

```bash
# 1. One command. It writes ~/.hermes/config.yaml for you.
hermes config set checkpoints.enabled true
```

```yaml
# 2. The same setting, written by hand in ~/.hermes/config.yaml.
checkpoints:
  enabled: true
```

```yaml
# 3. A value from the environment or ~/.hermes/.env. It takes the setting's own type.
checkpoints:
  enabled: ${MY_CHECKPOINTS}
```

- **See the value in use:** `hermes config get checkpoints.enabled`
- **Go back to the default:** `hermes config unset checkpoints.enabled`

**Which one wins:** a flag on the command you launch, then a value [managed by your administrator](../user-guide/managed-scope.md), then `config.yaml`, then the default. A variable in the Environment column fills in when `config.yaml` does not have the setting; one marked **(wins)** beats `config.yaml`, so remove the variable before you change the setting here. Other marks say what the variable does.

A flag lasts for one launch. API keys and other secrets are variables, not settings: see [Environment Variables](./environment-variables.md).
"""


def settings() -> list[tuple[tuple[str, ...], Any]]:
    """``(path, default)`` for every setting; bookkeeping keys (``_config_version``) are left out."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    def walk(node: dict, prefix: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], Any]]:
        for key, value in node.items():
            path = (*prefix, str(key))
            if path[0].startswith("_"):
                continue
            if isinstance(value, dict) and value:
                yield from walk(value, path)
            else:
                yield path, value

    return sorted(walk(DEFAULT_CONFIG, ()))


def without_default(defaults: set[str]) -> list[str]:
    """Settings Hermes reads that ``DEFAULT_CONFIG`` leaves out: the known roots, the ``model:`` fields, the
    declared runtime keys, and any key that has a flag or a variable."""
    from hermes_cli.config import _EXTRA_KNOWN_ROOT_KEYS
    from hermes_cli.config_runtime_keys import CORE_RUNTIME_KEYS, CORE_RUNTIME_SUBTREES
    from tools.tool_backend_helpers import selection_config_keys

    sections = {key.split(".")[0] for key in defaults}
    read = {*_EXTRA_KNOWN_ROOT_KEYS, *CORE_RUNTIME_KEYS, *CORE_RUNTIME_SUBTREES, *selection_config_keys(), *environment(), *FLAGS.values(),
            *(f"model.{field}" for field in MODEL_FIELDS)}
    return sorted(key for key in read - defaults if key not in sections)


def spelled(path: tuple[str, ...]) -> str:
    """The key as ``hermes config set`` takes it: a dot inside a name is escaped."""
    return ".".join(part.replace(".", "\\.") for part in path)


def _source_dict(source: str, name: str) -> dict[str, str]:
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"gateway/run.py no longer defines {name}: update {Path(__file__).name}")


def environment() -> dict[str, list[tuple[str, bool | str]]]:
    """setting -> ``(variable, it beats config.yaml)``, or a note in place of the bool."""
    from gateway.media_policy import _ALLOW_DIRS_ENV, _FLAG_ENVS
    from hermes_cli.terminal_env import TERMINAL_CONFIG_ENV_MAP

    rows: list[tuple[str, str, bool | str]] = [
        (f"terminal.{key}", env, "used unless `config.yaml` names a real folder" if key == "cwd" else False)
        for key, env in TERMINAL_CONFIG_ENV_MAP.items()]
    source = (ROOT / current_path("gateway/run.py")).read_text(encoding="utf-8-sig")
    # config.yaml wins at startup; each turn reloads .env, then restores only max_turns and sessions.*
    rows += [(f"{section}.{key}", env, False if section == "sessions" else _RELOADED) for name, section in _GATEWAY_BRIDGES.items()
             for key, env in _source_dict(source, name).items() if env not in _INTERNAL_ENV]
    rows += [(f"gateway.{key}", env, "wins, except in a profile the gateway also serves") for key, env in (*_FLAG_ENVS, ("media_delivery_allow_dirs", _ALLOW_DIRS_ENV))]
    rows += [(key, env, wins) for key, env, wins, _reader in SINGLE_ENV]
    found: dict[str, list[tuple[str, bool | str]]] = {}
    for key, env, wins in rows:
        found.setdefault(key, []).append((env, wins))
    return found


def _page_rank(rel: str) -> tuple[int, str]:
    order = ("user-guide/configuration.mdx", "user-guide/", "reference/")
    return next((i for i, prefix in enumerate(order) if rel.startswith(prefix)), len(order)), rel


def explained_in(keys: set[str]) -> dict[str, str]:
    """key -> the docs page to link: the best-ranked one that writes the exact key, else
    the best-ranked one that nests it in a YAML example."""
    word = re.compile(r"(?<![\w.<>$/-])[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)*(?![\w<*/-]|\.[\w<*])")
    code = re.compile(r"`([A-Za-z_][\w-]*)(?::[^`\n]*)?`")
    pages = sorted((p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md*") if p != OUTPUT), key=_page_rank)
    found: dict[str, str] = {}
    in_yaml: dict[str, str] = {}
    for rel in pages:
        if rel.startswith("user-guide/skills/"):  # generated skill pages describe the skill, not the setting
            continue
        text = (DOCS / rel).read_text(encoding="utf-8-sig")
        # A one-word key (`timezone`) is also an ordinary word, so it only counts as inline code.
        seen = {m for m in word.findall(text) if "." in m} | set(code.findall(text))
        for key in seen & keys:
            found.setdefault(key, rel)
        for key in _yaml_paths(text) & keys:
            in_yaml.setdefault(key, rel)
    return {**in_yaml, **found}


def _title(rel: str) -> str:
    head = (DOCS / rel).read_text(encoding="utf-8-sig")
    match = re.search(r"^title:\s*(.+?)\s*$", head.split("\n---", 1)[0], re.MULTILINE) or re.search(r"^# (.+?)\s*$", head, re.MULTILINE)
    return (match.group(1).strip("\"'") if match else rel).replace("|", "\\|").replace("[", "(").replace("]", ")")


def _code(text: str) -> str:
    fence = "``" if "`" in text else "`"
    pad = " " if fence == "``" else ""
    return f"{fence}{pad}{text}{pad}{fence}".replace("|", "\\|")


def _default(value: Any) -> str:
    if value is None:
        return "unset"
    if value in ("", [], {}) and not isinstance(value, (bool, int, float)):
        return "empty"
    return _code(json.dumps(value, ensure_ascii=False))


def build() -> str:
    leaves = settings()
    bare = without_default({".".join(path) for path, _ in leaves})
    env = environment()
    flags: dict[str, list[str]] = {}
    for flag, key in FLAGS.items():
        flags.setdefault(key, []).append(flag)
    pages = explained_in({".".join(path) for path, _ in leaves} | set(bare))
    titles = {rel: _title(rel) for rel in set(pages.values())}

    def row(key: str, shown: str, default: str) -> str:
        names = ", ".join(_code(name) + (f" **({wins if isinstance(wins, str) else 'wins'})**" if wins else "") for name, wins in env.get(key, ()))
        link = f"[{titles[pages[key]]}]({_relative(pages[key])})" if key in pages else ""
        return f"| {_code(shown)} | {default} | {names} | {', '.join(map(_code, flags.get(key, ())))} | {link} |"

    head = "| Setting | Default | Environment | Flag | Explained in |\n|---|---|---|---|---|"
    sections: dict[str, list[str]] = {}
    for path, value in leaves:
        sections.setdefault(path[0], []).append(row(".".join(path), spelled(path), _default(value)))
    names = sorted(sections)
    # No totals: two branches that add one setting each write the same new number, which merges cleanly and is wrong.
    out = [_INTRO, "## Sections\n\n[Settings without a default](#settings-without-a-default) are listed last.\n",
           " · ".join(f"[{name}](#{name})" for name in names) + "\n"]
    for name in names:
        out.append(f"## {name} [#{name}]\n\n{head}\n" + "\n".join(sections[name]) + "\n")
    out.append("## Settings without a default [#settings-without-a-default]\n\n"
               "Hermes also reads these. No value ships for them: each part of Hermes that uses one decides what unset means.\n\n"
               f"{head}\n" + "\n".join(row(key, key, "no default") for key in bare) + "\n")
    return "\n".join(out)


def _relative(rel: str) -> str:
    return "./" + rel.removeprefix("reference/") if rel.startswith("reference/") else "../" + rel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="write nothing; fail when the committed page is stale")
    args = parser.parse_args()
    text, shown = build(), OUTPUT.relative_to(ROOT).as_posix()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8-sig") != text:
            print(f"{shown} is stale: run scripts/gen_settings_reference.py")
            return 1
        return 0
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {shown} ({len(settings())} settings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
