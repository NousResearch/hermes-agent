"""Commands do not get the Entra ID sign-in of a profile that signs in to Azure Foundry with it.

``model.auth_mode: entra_id`` makes ``azure-identity`` read ``AZURE_CLIENT_SECRET`` and its siblings from
the environment, and every command inherited them. Other profiles keep them: Terraform and Azure SDK
scripts sign in with the same names. ``terminal.env_passthrough`` allows them again.
"""

import json
import os
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import secret_scope
from agent.terminal_env_provider import HostSandbox, ShellBackend
from cron import scheduler
from cron.scheduler_script import _run_job_script
from gateway import systemd_scope
from gateway.session_managed_worker import _worker_env
from hermes_cli import main_tui_launch, web_server_chat, web_server_profiles
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import env_passthrough, local
from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_job, observe_terminal, run_code

VALUE = "azure-TEST-value"
SIGN_IN = ["AZURE_CLIENT_SECRET", "AZURE_CLIENT_CERTIFICATE_PASSWORD", "AZURE_CLIENT_CERTIFICATE_PATH",
           "AZURE_FEDERATED_TOKEN_FILE"]
IDS = ["AZURE_CLIENT_ID", "AZURE_TENANT_ID"]
NAMES = SIGN_IN + IDS
ENTRA = "model: {provider: azure-foundry, auth_mode: entra_id}\n"
API_KEY = "model: {provider: azure-foundry, auth_mode: api_key}\n"
SWITCHED = "model: {provider: openrouter, auth_mode: entra_id}\n"  # what a switch away from Azure Foundry saves
KEPT = dict.fromkeys(NAMES, VALUE)
WITHHELD = {**KEPT, **dict.fromkeys(SIGN_IN)}


@pytest.fixture
def home(_isolated_child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    home = _isolated_child_env / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        monkeypatch.setenv(name, VALUE)
    return home


def _config(home: Path, text: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")
    env_passthrough._config_passthrough.clear()


def _pick(env, names=NAMES) -> dict:
    return {name: env.get(name) for name in names}


def _foreground(home: Path) -> dict:
    env = local.LocalEnvironment(cwd=str(home.parent), timeout=30)
    try:
        return observe_terminal(env, NAMES)
    finally:
        env.cleanup()


def _cron_script(home: Path) -> dict:
    """The script prints names only: its output is redacted."""
    (home / "scripts").mkdir(exist_ok=True)
    (home / "scripts" / "probe.py").write_text(
        f"import json, os\nprint(json.dumps([k for k in {NAMES!r} if os.environ.get(k) == {VALUE!r}]))\n", encoding="utf-8")
    ok, output = _run_job_script("probe.py", interpreter=sys.executable)
    assert ok, output
    return _pick(dict.fromkeys(json.loads(output), VALUE))


SURFACES = {"foreground": _foreground, "background": lambda home: observe_job(NAMES, home.parent),
            "pty": lambda home: observe_job(NAMES, home.parent, use_pty=True), "cron_script": _cron_script}
if os.name == "nt":
    del SURFACES["pty"]  # needs pywinpty


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("config, expected", [
    (ENTRA, WITHHELD),
    ("model: {provider: azure-foundry, auth_mode: ' Entra_ID '}\n", WITHHELD),
    (ENTRA + "terminal: {env_passthrough: [AZURE_CLIENT_SECRET]}\n", {**WITHHELD, "AZURE_CLIENT_SECRET": VALUE}),
    (API_KEY, KEPT),
    (SWITCHED, KEPT),
    ("display: {skin: default}\n", KEPT),
], ids=["entra", "entra-spelling", "entra-passthrough", "api-key", "switched-away", "no-azure"])
def test_only_an_entra_profile_withholds_its_sign_in(home, surface, config, expected):
    _config(home, config)
    before = dict(os.environ)
    assert SURFACES[surface](home) == expected
    assert dict(os.environ) == before


def test_execute_code_gets_only_what_is_passed_through(home):
    """The script prints names only: its output is redacted."""
    code = f"import json, os\nprint(json.dumps([k for k in {SIGN_IN!r} if k in os.environ]))"
    _config(home, ENTRA)
    assert run_code(code) == []
    _config(home, ENTRA + "terminal: {env_passthrough: [AZURE_CLIENT_SECRET]}\n")
    assert run_code(code) == ["AZURE_CLIENT_SECRET"]


def test_switching_to_entra_reaches_a_running_shell_and_its_startup_file(home):
    """The session captured the values before the switch, and the login profile exports one itself."""
    (home.parent / ".bash_profile").write_text(f"export AZURE_CLIENT_SECRET={VALUE}\n", encoding="utf-8")
    _config(home, API_KEY)
    env = local.LocalEnvironment(cwd=str(home.parent), timeout=30)
    try:
        assert observe_terminal(env, NAMES) == KEPT
        _config(home, ENTRA)
        assert observe_terminal(env, NAMES) == WITHHELD
    finally:
        env.cleanup()


def test_a_profile_suffixed_spelling_is_withheld_too(home, monkeypatch):
    work = home / "profiles" / "work"
    _config(work, ENTRA)
    monkeypatch.setenv("HERMES_HOME", str(work))
    names = ["AZURE_CLIENT_SECRET_WORK", "AZURE_CLIENT_ID_WORK"]
    for name in names:
        monkeypatch.setenv(name, VALUE)
    assert _pick(local._make_run_env({}), names) == {"AZURE_CLIENT_SECRET_WORK": None, "AZURE_CLIENT_ID_WORK": VALUE}


@pytest.fixture
def served(home):
    """The profile ``other``, which does not use Entra ID, served by the process of one that does."""
    _config(home, ENTRA)
    served = home / "profiles" / "other"
    _config(served, API_KEY)
    secret_scope.set_multiplex_active(True)
    token = set_hermes_home_override(served)
    yield served
    reset_hermes_home_override(token)
    secret_scope.set_multiplex_active(False)


@contextmanager
def _own(secrets: dict):
    """The served profile's own secrets."""
    token = secret_scope.set_secret_scope(secrets)
    try:
        yield
    finally:
        secret_scope.reset_secret_scope(token)


@pytest.mark.parametrize("own", [None, "served-profile-value"])
def test_served_profile_gets_its_own_values_not_the_launch_sign_in(served, own):
    """The launch profile signs in with Entra; the served one does not and may use the names itself."""
    with _own({"AZURE_CLIENT_SECRET": own} if own else {}):
        assert _pick(local._make_run_env({})) == {**WITHHELD, "AZURE_CLIENT_SECRET": own}


def test_served_profile_keeps_the_values_when_the_launch_profile_switched_away(home, served):
    _config(home, SWITCHED)
    with _own({}):
        assert _pick(local._make_run_env({})) == KEPT


def test_served_profile_keeps_its_own_suffixed_secret(served):
    """A vault may hold the profile's secret only as ``<NAME>_<PROFILE>``."""
    names = ["AZURE_CLIENT_SECRET", "AZURE_CLIENT_SECRET_OTHER"]
    (served / "scripts").mkdir()
    (served / "scripts" / "probe.py").write_text(
        f"import json, os\nprint(json.dumps([k for k in {names!r} if k in os.environ]))\n", encoding="utf-8")
    with _own({"AZURE_CLIENT_SECRET_OTHER": "own"}):
        ok, output = _run_job_script("probe.py", interpreter=sys.executable)
        assert ok and json.loads(output) == names[1:], output
        env = local.LocalEnvironment(cwd=str(served), timeout=30)
        try:
            assert observe_terminal(env, names) == {names[0]: None, names[1]: "own"}
            env.execute("export AZURE_CLIENT_SECRET=typed AZURE_CLIENT_SECRET_OTHER=typed")
            assert observe_terminal(env, names) == {names[0]: None, names[1]: "typed"}
        finally:
            env.cleanup()


def _cron_worker(served: Path, monkeypatch) -> dict:
    class Launched(Exception):
        pass

    def launch(env):
        raise Launched(env)
    monkeypatch.setattr(systemd_scope, "restart_safe_gateway_child_argv",
                        lambda command, **_: systemd_scope.GatewayChildDispatch("scoped", command))
    monkeypatch.setattr(scheduler, "mark_execution_handoff_pending", lambda _id: {})
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", launch)
    with pytest.raises(Launched) as launched:
        scheduler._launch_external_cron_worker({"id": "job", "execution_id": uuid.uuid4().hex, "prompt": "work"})
    return launched.value.args[0]


def _dashboard_chat(served: Path, monkeypatch) -> dict:
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv", lambda *_a, **_k: (["node"], str(served)))
    monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", lambda _name: served)
    return web_server_chat._resolve_chat_argv(profile="other")[2]


WORKERS = {"turn": lambda served, _: _worker_env(SimpleNamespace(profile_id=str(served))),
           "slash_or_relay": lambda served, _: local.served_profile_child_env(target_home=served, inherit_credentials=True),
           "cron": _cron_worker, "dashboard_chat": _dashboard_chat}


@pytest.mark.parametrize("worker", WORKERS)
def test_a_served_profiles_worker_starts_without_the_launch_sign_in(served, monkeypatch, worker):
    """In the worker the served profile is the launch profile, so its commands inherit what it was given."""
    assert _pick(WORKERS[worker](served, monkeypatch)) == WITHHELD
    _config(served, ENTRA)  # it signs in this way itself
    assert _pick(WORKERS[worker](served, monkeypatch)) == KEPT


def test_a_served_profiles_worker_gets_the_profiles_own_values(served, monkeypatch):
    (served / ".env").write_text("AZURE_CLIENT_SECRET=own\n", encoding="utf-8")
    monkeypatch.setenv("AZURE_CLIENT_SECRET_OTHER", VALUE)
    for worker in ("turn", "slash_or_relay"):
        env = WORKERS[worker](served, monkeypatch)
        assert _pick(env) == {**WITHHELD, "AZURE_CLIENT_SECRET": "own"} and env["AZURE_CLIENT_SECRET_OTHER"] == VALUE


def test_a_served_profiles_worker_starts_without_the_suffixed_launch_secret(home, monkeypatch):
    launch, served = home / "profiles" / "work", home / "profiles" / "other"
    _config(launch, ENTRA)
    _config(served, API_KEY)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("AZURE_CLIENT_SECRET_WORK", VALUE)
    env = local.served_profile_child_env(target_home=served, inherit_credentials=True)
    assert "AZURE_CLIENT_SECRET_WORK" not in env and _pick(env) == WITHHELD


def test_a_gateway_started_for_another_profile_keeps_the_sign_in(served):
    """It may serve the Entra ID profile too."""
    assert _pick(local.gateway_child_env(served)) == KEPT


class _Box(HostSandbox):
    def prefix(self, launch):
        return ("env", "IN_BOX=yes")


class _Image(ShellBackend):
    def exec_prefix(self, *, user=None, interactive=True):
        return ("env", "AZURE_CLIENT_CERTIFICATE_PATH=image")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sandbox, supplied", [(_Box, None), (_Image, "image")])
def test_a_sandbox_session_keeps_what_its_commands_export(home, sandbox, supplied):
    _config(home, ENTRA)
    env = sandbox().open(cwd=str(home), timeout=30, scratch=str(home))
    inside = {**WITHHELD, "AZURE_CLIENT_CERTIFICATE_PATH": supplied}
    try:
        assert observe_terminal(env, NAMES) == inside
        env.execute("export AZURE_CLIENT_SECRET=typed")
        assert observe_terminal(env, NAMES) == {**inside, "AZURE_CLIENT_SECRET": "typed"}
    finally:
        env.cleanup()


@pytest.mark.parametrize("last_good, expected", [(None, WITHHELD), (ENTRA, WITHHELD), (API_KEY, KEPT)])
def test_a_broken_config_is_judged_by_its_last_good_copy(home, last_good, expected):
    if last_good:
        _config(home, last_good)
        assert _pick(local._make_run_env({})) == expected
    _config(home, "model: {provider: [\n")
    assert _pick(local._make_run_env({})) == expected


def test_an_unreadable_config_withholds(home, monkeypatch):
    from terminal_backends import command_env

    def unreadable(*_args, **_kwargs):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(command_env, "load_user_config_effective", unreadable)
    assert _pick(local._make_run_env({})) == WITHHELD


def test_hermes_own_worker_can_still_sign_in(home):
    """The turn's worker process signs in itself; only the commands it runs go without."""
    _config(home, ENTRA)
    secret_scope.set_multiplex_active(True)
    try:
        worker = _worker_env(SimpleNamespace(profile_id=str(home)))
    finally:
        secret_scope.set_multiplex_active(False)
    assert worker is not None and _pick(worker) == KEPT
