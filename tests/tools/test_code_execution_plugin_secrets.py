"""A plugin's own secrets stay out of ``execute_code`` scripts unless passed through.

The terminal scrub withholds the names a plugin keeps its secrets under (a ``config_schema`` field
with ``type: secret``, a ``requires_env`` entry marked ``secret``). ``execute_code`` drops names that
look like credentials and then admits the rest by prefix, so a plugin secret with an ordinary-looking
name (``USERBASE_PIN``, an ``env:`` name under ``XDG_``) reached every script while a terminal
command in the same session did not see it. ``terminal.env_passthrough`` or a skill's
``required_environment_variables`` remains the opt-in, as for the terminal.
"""

import os
import shutil
import sys
from pathlib import Path

import pytest

from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_multiplex_active, set_secret_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools._child_env_fixtures import child_env, project_python  # the fixtures, taken by name below
from tests.tools._child_env_fixtures import run_code
from tools.code_execution_env import _scrub_child_env

VALUE = "tok-TEST-plugin-value"
KEPT_VALUE = "kept-value"
# Declared by the manifest below; none has a credential-looking part and each starts with a prefix
# execute_code admits (``USER``, ``XDG_``, ``LANG``).
PLUGIN_SECRETS = ["USERBASE_PIN", "XDG_PROBE_SEAT", "LANGTOOL_REQUIRED_PHRASE"]
# Not secrets the plugin declares: a plain setting, an unmarked requires_env entry, an operator variable.
KEPT = ["USERBASE_REGION", "LANGTOOL_PLAIN_ENV", "USER_PLAIN_VAR"]
NAMES = PLUGIN_SECRETS + KEPT
EXPECTED = {**dict.fromkeys(PLUGIN_SECRETS), **dict.fromkeys(KEPT, KEPT_VALUE)}

MANIFEST = (
    "name: userbase\nversion: 0.0.1\ndescription: test\n"
    "requires_env:\n"
    "  - {name: LANGTOOL_REQUIRED_PHRASE, secret: true}\n"
    "  - LANGTOOL_PLAIN_ENV\n"
    "config_schema:\n"
    "  pin: {type: secret}\n"
    "  seat: {type: secret, env: XDG_PROBE_SEAT}\n"
    "  region: {type: str, default: eu}\n"
    "  shell: {type: secret, env: GOPROBE_SEAT}\n"
)
READ_NAMES = f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {NAMES!r}}}))"


@pytest.fixture
def plugin_home(child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    for name in PLUGIN_SECRETS:
        monkeypatch.setenv(name, VALUE)
    for name in KEPT:
        monkeypatch.setenv(name, KEPT_VALUE)
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    return home


def _install_plugin(home: Path) -> None:
    plugin = home / "plugins" / "userbase"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(MANIFEST, encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")


def test_script_does_not_see_plugin_secrets(plugin_home):
    """The same names reach the script until the plugin that declares them is installed."""
    assert run_code(READ_NAMES, mode="strict") == {**EXPECTED, **dict.fromkeys(PLUGIN_SECRETS, VALUE)}
    _install_plugin(plugin_home)
    assert run_code(READ_NAMES, mode="strict") == EXPECTED


def test_env_passthrough_opts_a_plugin_secret_back_in(plugin_home):
    from terminal_backends.env_passthrough import register_env_passthrough
    _install_plugin(plugin_home)
    register_env_passthrough([PLUGIN_SECRETS[0]])
    assert run_code(READ_NAMES, mode="strict") == {**EXPECTED, PLUGIN_SECRETS[0]: VALUE}


def test_client_toolchain_name_is_not_an_opt_in(plugin_home, monkeypatch):
    """A local session's client environment carries the toolchain names it lists; one a plugin
    declares secret stays out, the others travel."""
    monkeypatch.setenv("GOPROBE_SEAT", VALUE)
    monkeypatch.setenv("GOPROBE_ROOT", KEPT_VALUE)
    toolchain = frozenset({"GOPROBE_SEAT", "GOPROBE_ROOT"})
    assert _scrub_child_env(dict(os.environ), toolchain=toolchain)["GOPROBE_SEAT"] == VALUE
    _install_plugin(plugin_home)
    child = _scrub_child_env(dict(os.environ), toolchain=toolchain)
    assert {k: child.get(k) for k in sorted(toolchain)} == {"GOPROBE_ROOT": KEPT_VALUE, "GOPROBE_SEAT": None}


# One process serves several profiles: its environment holds the LAUNCH profile's ``.env`` values,
# and a script run for another served profile must not get them (the terminal drops them first).
SERVED_VALUE = "served-own-value"
READ_PREFIX = "import json, sys; print(json.dumps(sys.prefix))"


def _write_launch_env(launch: Path, **extra: str) -> None:
    values = {**dict.fromkeys(PLUGIN_SECRETS, VALUE), **extra}
    (launch / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


@pytest.fixture
def served_profile(plugin_home):
    """The plugin and its secrets belong to the launch profile; the turn runs for ``second``."""
    _install_plugin(plugin_home)
    _write_launch_env(plugin_home)
    second = plugin_home / "profiles" / "second"
    second.mkdir(parents=True)
    token = set_hermes_home_override(str(second))
    try:
        yield second
    finally:
        reset_hermes_home_override(token)


def test_served_profile_script_does_not_see_launch_profile_secrets(served_profile):
    assert run_code(READ_NAMES, mode="strict") == EXPECTED


@pytest.fixture
def bound_scope():
    """Bind a served profile's own values as a multiplexed turn does, once its ``.env`` is written."""
    tokens = []
    set_multiplex_active(True)
    try:
        yield lambda home: tokens.append(set_secret_scope(build_profile_secret_scope(home)))
    finally:
        for token in reversed(tokens):
            reset_secret_scope(token)
        set_multiplex_active(False)


def test_served_profile_passthrough_gets_its_own_value(served_profile, bound_scope):
    """An opted-in name arrives with the served profile's value, never the launch profile's."""
    from terminal_backends.env_passthrough import register_env_passthrough
    (served_profile / ".env").write_text(f"{PLUGIN_SECRETS[0]}={SERVED_VALUE}\n", encoding="utf-8")
    register_env_passthrough([PLUGIN_SECRETS[0]])
    bound_scope(served_profile)
    assert run_code(READ_NAMES, mode="strict") == {**EXPECTED, PLUGIN_SECRETS[0]: SERVED_VALUE}


def test_served_profile_script_gets_its_own_ordinary_values(served_profile, bound_scope):
    """The served profile's own values replace the dropped ones, and its own secrets stay out."""
    from terminal_backends.env_passthrough import register_env_passthrough
    _install_plugin(served_profile)
    own = ["XDG_SECOND_ONLY", "USER_BOTH", "TERMINAL_OPTED_IN"]
    _write_launch_env(served_profile.parent.parent, USER_BOTH=VALUE, TERMINAL_OPTED_IN=VALUE)
    os.environ.update(USER_BOTH=VALUE, TERMINAL_OPTED_IN=VALUE)
    (served_profile / ".env").write_text(
        "".join(f"{name}={SERVED_VALUE}\n" for name in [*own, *PLUGIN_SECRETS, "USER_API_KEY"]), encoding="utf-8")
    register_env_passthrough(["TERMINAL_OPTED_IN"])
    bound_scope(served_profile)
    names = [*own, *PLUGIN_SECRETS, "USER_API_KEY"]
    seen = run_code(f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {names!r}}}))", mode="strict")
    assert seen == {**dict.fromkeys(names), **dict.fromkeys(own, SERVED_VALUE)}


def test_served_profile_project_mode_uses_its_own_conda_prefix(
        served_profile, bound_scope, project_python):  # health: allow F811 -- pytest fixture name doubles as the test parameter
    _python, root = project_python
    (served_profile / ".env").write_text(f"CONDA_PREFIX={root}\n", encoding="utf-8")
    bound_scope(served_profile)
    assert Path(run_code(READ_PREFIX, mode="project")).resolve() == root.resolve()


def test_served_profile_project_interpreter_starts_without_launch_profile_secrets(
        served_profile, project_python, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter
    """The project interpreter runs its own startup code when it is probed and again as the
    script's kernel; neither start carries the launch profile's values."""
    _python, root = project_python
    seen = served_profile / "startup-seen.txt"
    site = next(root.rglob("project_only_probe.py")).parent
    (site / "sitecustomize.py").write_text(
        "import os\n"
        f"with open({str(seen)!r}, 'a', encoding='utf-8') as fh:\n"
        f"    fh.write(repr(os.environ.get({PLUGIN_SECRETS[0]!r})) + '\\n')\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(root))
    assert Path(run_code(READ_PREFIX, mode="project")).resolve() == root.resolve()
    starts = seen.read_text(encoding="utf-8").split()
    assert len(starts) >= 2 and set(starts) == {"None"}


def test_served_profile_project_mode_ignores_launch_profile_conda_prefix(
        served_profile, project_python, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter
    """``CONDA_PREFIX`` from the launch profile's ``.env`` does not pick the served profile's interpreter."""
    _python, root = project_python
    _write_launch_env(served_profile.parent.parent, CONDA_PREFIX=str(root))
    monkeypatch.setenv("CONDA_PREFIX", str(root))
    assert Path(run_code(READ_PREFIX, mode="project")).resolve() == Path(sys.prefix).resolve()


def test_served_profile_script_keeps_the_process_wide_names(served_profile, bound_scope, project_python, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter
    """``PATH``, ``PYTHONPATH`` and ``VIRTUAL_ENV`` stay the process's: a served profile's partial or
    broken ones cost its scripts neither the system commands, nor the launcher's packages, nor the interpreter."""
    _python, root = project_python
    launcher, broken = served_profile / "launcher", served_profile / "broken"
    for folder, module, code in ((launcher, "launcher_dep", "VALUE = 7"), (broken, "sitecustomize", "import os; os._exit(3)")):
        folder.mkdir()
        (folder / f"{module}.py").write_text(code + "\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(root))
    monkeypatch.setenv("PYTHONPATH", str(launcher))
    (served_profile / ".env").write_text(
        f"PATH={broken}\nPYTHONPATH={broken}\nVIRTUAL_ENV={broken}\nLC_ALL=xx\n", encoding="utf-8")
    bound_scope(served_profile)
    code = ("import json, os, shutil, sys, launcher_dep; "
            "print(json.dumps([os.path.realpath(sys.prefix), shutil.which('git'), launcher_dep.VALUE, os.environ.get('LC_ALL')]))")
    git = shutil.which("git")
    assert git and run_code(code, mode="project") == [str(root.resolve()), git, 7, None]
