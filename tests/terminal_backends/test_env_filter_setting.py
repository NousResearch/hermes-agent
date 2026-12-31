"""``terminal.env_filter: strict`` keeps credential-looking variables from the commands an agent runs.

The local terminal withholds names it knows. A secret under any other name (``MY_SERVICE_SECRET_KEY``, a
registry token, ``DATABASE_URL`` from a vault) reached every command, while ``execute_code`` withheld it.
Strict applies that rule to commands. It is off by default; ``terminal.env_passthrough`` allows single names.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from agent import secret_scope
from cron.scheduler_script import _run_job_script
from hermes_cli import config, config_effective, env_loader, managed_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import command_env, env_passthrough, local
from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_job, observe_terminal, run_code

VALUE = "value-TEST"
# Names Hermes does not know, among them the package-registry tokens and Microsoft Graph names people report.
CREDENTIALS = ["MY_SERVICE_SECRET_KEY", "DEPLOY_WEBHOOK_SECRET", "NPM_TOKEN", "NODE_AUTH_TOKEN", "PYPI_TOKEN",
               "TWINE_PASSWORD", "CARGO_REGISTRY_TOKEN", "MS_GRAPH_TOKEN", "MS_GRAPH_REFRESH_TOKEN", "LEGACY_DB_PASS"]
ORDINARY = ["MY_SETTING", "COMPASS_DIR", "HERMES_SESSION_KEY"]
DB_URL = "postgres://app:value-TEST@db.internal/app"
VALUES = {**dict.fromkeys(CREDENTIALS + ORDINARY, VALUE), "DATABASE_URL": DB_URL, "CACHE_URL": "redis://cache:6379/0"}
STRICT = {**VALUES, **dict.fromkeys(CREDENTIALS), "DATABASE_URL": None}


@pytest.fixture
def home(_isolated_child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    home = _isolated_child_env / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(command_env, "_LAST_STRICT", {})
    monkeypatch.setattr(command_env, "_LAST_MANAGED", {})
    managed_scope.invalidate_managed_cache()
    yield home
    managed_scope.invalidate_managed_cache()


def _config(folder: Path, setting: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(f"terminal: {{{setting}}}\n", encoding="utf-8")
    env_passthrough._config_passthrough.clear()


def _pick(env, names=VALUES) -> dict:
    return {name: env.get(name) for name in names}


def _foreground(home: Path) -> dict:
    env = local.LocalEnvironment(cwd=str(home.parent), timeout=30)
    try:
        return observe_terminal(env, VALUES)
    finally:
        env.cleanup()


def _cron_script(home: Path) -> dict:
    """The script prints names only: its output is redacted."""
    (home / "scripts").mkdir(exist_ok=True)
    (home / "scripts" / "probe.py").write_text(
        f"import json, os\nprint(json.dumps([k for k in {[*VALUES]!r} if k in os.environ]))\n", encoding="utf-8")
    ok, output = _run_job_script("probe.py", interpreter=sys.executable)
    assert ok, output
    return _pick({name: VALUES[name] for name in json.loads(output)})


SURFACES = {"foreground": _foreground, "background": lambda home: observe_job(VALUES, home.parent),
            "pty": lambda home: observe_job(VALUES, home.parent, use_pty=True), "cron_script": _cron_script}
if os.name == "nt":
    del SURFACES["pty"]  # needs pywinpty


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("setting, expected", [
    ("timeout: 60", VALUES),
    ("env_filter: default", VALUES),
    ("env_filter: strict", STRICT),
    ("env_filter: strict, env_passthrough: [NPM_TOKEN, DATABASE_URL]", {**STRICT, "NPM_TOKEN": VALUE, "DATABASE_URL": DB_URL}),
], ids=["unset", "default", "strict", "strict-passthrough"])
def test_env_filter(home, surface, setting, expected):
    _config(home, setting)
    before = dict(os.environ)
    assert SURFACES[surface](home) == expected
    assert dict(os.environ) == before


@pytest.mark.parametrize("value, strict", [("' Strict '", True), ("stirct", True), ("true", True), ("0", True), ("false", False),
                                           ("''", False), ("'  '", False), ("null", False)])
def test_a_misspelt_value_is_strict_and_an_empty_one_is_not(home, value, strict):
    _config(home, f"env_filter: {value}")
    assert _pick(local._make_run_env({})) == (STRICT if strict else VALUES)


def test_turning_it_on_reaches_a_running_shell(home):
    """The session captured the values first. What a command exports itself still reaches the next one."""
    env = local.LocalEnvironment(cwd=str(home.parent), timeout=30)
    try:
        assert observe_terminal(env, VALUES) == VALUES
        _config(home, "env_filter: strict")
        assert observe_terminal(env, VALUES) == STRICT
        env.execute("export STEP_ONE_TOKEN=made-by-a-command")
        assert observe_terminal(env, ["STEP_ONE_TOKEN"]) == {"STEP_ONE_TOKEN": "made-by-a-command"}
    finally:
        env.cleanup()


def test_turning_it_on_reaches_a_served_profiles_running_shell(home):
    """The captured value came from that profile's own ``.env``, which never enters the process environment."""
    secret_scope.set_multiplex_active(True)
    scope_token = secret_scope.set_secret_scope({"SERVED_VENDOR_TOKEN": VALUE})
    env = local.LocalEnvironment(cwd=str(home.parent), timeout=30)
    try:
        assert observe_terminal(env, ["SERVED_VENDOR_TOKEN"]) == {"SERVED_VENDOR_TOKEN": VALUE}
        _config(home, "env_filter: strict")
        assert observe_terminal(env, ["SERVED_VENDOR_TOKEN"]) == {"SERVED_VENDOR_TOKEN": None}
    finally:
        env.cleanup()
        secret_scope.reset_secret_scope(scope_token)
        secret_scope.set_multiplex_active(False)


def test_a_name_from_a_secret_source_is_withheld_whatever_it_looks_like(home, monkeypatch):
    monkeypatch.setattr(env_loader, "_SOURCE_SUPPLIED_NAMES", {"MY_SETTING", "COMPASS_DIR", "LANG"})
    _config(home, "env_filter: strict")
    child = local._make_run_env({})
    assert _pick(child) == {**STRICT, "MY_SETTING": None, "COMPASS_DIR": None}
    assert child["LANG"] == "C.UTF-8"  # a source may print a whole environment


@pytest.mark.parametrize("setting, seen", [
    ("env_filter: default", ["XDG_DATA_HOME"]),
    ("env_filter: strict", []),
    ("env_filter: strict, env_passthrough: [XDG_DATA_HOME]", ["XDG_DATA_HOME"]),
])
def test_strict_keeps_a_source_supplied_name_from_execute_code_too(home, monkeypatch, setting, seen):
    """``XDG_`` is a prefix ``execute_code`` lets through; it starts from the terminal's environment."""
    monkeypatch.setenv("XDG_DATA_HOME", VALUE)
    monkeypatch.setattr(env_loader, "_SOURCE_SUPPLIED_NAMES", {"XDG_DATA_HOME"})
    _config(home, setting)
    assert run_code("import json, os\nprint(json.dumps([k for k in ['XDG_DATA_HOME'] if k in os.environ]))") == seen


def test_served_profiles_own_env_is_filtered_by_its_own_setting(home):
    served = home / "profiles" / "other"
    _config(home, "env_filter: strict")
    _config(served, "env_filter: default")
    secret_scope.set_multiplex_active(True)
    scope_token = secret_scope.set_secret_scope({"SERVED_VENDOR_TOKEN": VALUE})
    seen = {}
    try:
        for profile in (home, served):
            token = set_hermes_home_override(profile)
            try:
                seen[profile.name] = local._make_run_env({}).get("SERVED_VENDOR_TOKEN")
            finally:
                reset_hermes_home_override(token)
    finally:
        secret_scope.reset_secret_scope(scope_token)
        secret_scope.set_multiplex_active(False)
    assert seen == {home.name: None, "other": VALUE}


def test_the_administrators_strict_survives_a_failed_read(home, monkeypatch, tmp_path):
    managed = tmp_path / "managed"
    _config(managed, "env_filter: strict")
    _config(home, "env_filter: default")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert _pick(local._make_run_env({})) == STRICT
    (managed / "config.yaml").write_text("terminal: [\n", encoding="utf-8")
    assert _pick(local._make_run_env({})) == STRICT
    _config(managed, "env_filter: default")
    assert _pick(local._make_run_env({})) == VALUES


BROKEN = "terminal: {env_filter: strict\n"


@pytest.fixture
def layers(home, monkeypatch, tmp_path):
    """Writes the raw text of the ``user`` or ``managed`` config; ``None`` removes the file."""
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))

    def write(layer, text):
        path = (managed if layer == "managed" else home) / "config.yaml"
        path.unlink(missing_ok=True) if text is None else path.write_text(text, encoding="utf-8")
        env_passthrough._config_passthrough.clear()
    return write


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text, strict", [
    (BROKEN, True), ("- terminal: {env_filter: strict}\n", True), ("terminal: [\n", False), ("[]\n", False),
    ("# env_filter: strict\nterminal: [\n", False), ("", False), (None, False),
], ids=["broken", "not-a-mapping", "broken-without-it", "empty-list", "broken-template", "empty", "missing"])
def test_a_config_unreadable_from_the_start_is_strict_if_it_may_say_so(layers, layer, text, strict):
    """Somebody who never used the setting keeps their commands' variables when their file breaks."""
    layers(layer, text)
    assert _pick(local._make_run_env({})) == (STRICT if strict else VALUES)


@pytest.mark.parametrize("layer", ["user", "managed"])
def test_a_config_that_cannot_be_opened_is_strict(layers, home, layer):
    folder = Path(os.environ["HERMES_MANAGED_DIR"]) if layer == "managed" else home
    (folder / "config.yaml").mkdir()  # opening it fails on every system, for root too
    assert _pick(local._make_run_env({})) == STRICT


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("text", ["terminal: [\n", "[]\n"])
def test_a_config_that_breaks_keeps_its_last_value(layers, layer, text):
    layers(layer, "terminal: {env_filter: strict}\n")
    assert _pick(local._make_run_env({})) == STRICT
    layers(layer, text)
    assert _pick(local._make_run_env({})) == STRICT
    layers(layer, "terminal: {env_filter: default}\n")
    assert _pick(local._make_run_env({})) == VALUES


def test_what_the_administrator_removed_does_not_come_back(layers):
    layers("managed", "terminal: {env_filter: strict}\n")
    assert _pick(local._make_run_env({})) == STRICT
    for text in ("", BROKEN):
        layers("managed", text)
        assert _pick(local._make_run_env({})) == VALUES


def test_the_last_value_is_kept_as_it_was_resolved(layers, monkeypatch):
    monkeypatch.setenv("FILTER_MODE", "default")
    layers("managed", "terminal: {env_filter: '${FILTER_MODE}'}\n")
    assert _pick(local._make_run_env({})) == VALUES
    layers("managed", BROKEN)
    assert _pick(local._make_run_env({})) == VALUES


@pytest.mark.parametrize("good, broken, strict", [("{env_filter: strict}", "terminal: [\n", True), ("{timeout: 60}", BROKEN, False)])
def test_a_new_process_goes_by_the_last_good_backup(layers, monkeypatch, good, broken, strict):
    layers("user", f"terminal: {good}\n")
    assert _pick(local._make_run_env({})) == (STRICT if strict else VALUES)
    monkeypatch.setattr(command_env, "_LAST_STRICT", {})
    config_effective._LAST_GOOD_USER_RAW.clear()
    config._RAW_CONFIG_CACHE.clear()
    layers("user", broken)
    assert _pick(local._make_run_env({})) == (STRICT if strict else VALUES)


@pytest.mark.parametrize("value, strict", [("strict", True), ("default", False)])
def test_the_administrators_value_wins_while_the_users_file_is_broken(layers, value, strict):
    layers("user", f"terminal: {{env_filter: {'default' if strict else 'strict'}}}\n")
    assert _pick(local._make_run_env({})) == (VALUES if strict else STRICT)
    layers("user", BROKEN)
    layers("managed", f"terminal: {{env_filter: {value}}}\n")
    assert _pick(local._make_run_env({})) == (STRICT if strict else VALUES)


def test_an_explicit_value_for_one_command_is_kept(home):
    """A value the backend itself passes for a command is not inherited: the filter leaves it."""
    _config(home, "env_filter: strict")
    assert local._make_run_env({"NPM_TOKEN": "explicit"})["NPM_TOKEN"] == "explicit"
