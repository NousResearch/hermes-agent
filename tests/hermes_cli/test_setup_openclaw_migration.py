"""Tests for OpenClaw migration integration in the setup wizard."""

import json
import shlex
import shutil
import subprocess
import warnings
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import yaml

from hermes_cli import setup as setup_mod
from hermes_cli import setup_migration


# ---------------------------------------------------------------------------
# Autouse teardown for state-store compose projects bootstrapped by a test
# ---------------------------------------------------------------------------

_STATE_STORE_PROJECT_PREFIX = "hermes-state-store-"
_DOCKER_TIMEOUT_SECONDS = 120


def _docker(argv):
    """Run ``argv`` (never via a shell) and return (returncode, stdout, stderr). Never raises."""
    try:
        result = subprocess.run(
            argv, capture_output=True, text=True, timeout=_DOCKER_TIMEOUT_SECONDS, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"
    return result.returncode, result.stdout or "", (result.stderr or "").strip()


def _is_missing(stderr):
    """True when docker merely reported that the object is already gone.

    The daemon words differ per object: "No such container", "no such volume",
    but "network ... not found".
    """
    lowered = stderr.lower()
    return "no such" in lowered or "not found" in lowered


def _list_state_store_projects():
    """Names of the ``hermes-state-store-*`` compose projects docker currently knows about."""
    returncode, stdout, _ = _docker(["docker", "compose", "ls", "-a", "--format", "json"])
    if returncode != 0:
        return set()
    try:
        entries = json.loads(stdout or "[]")
    except json.JSONDecodeError:
        return set()
    if isinstance(entries, dict):
        entries = [entries]
    projects = set()
    for entry in entries or []:
        if isinstance(entry, dict):
            name = str(entry.get("Name", ""))
            if name.startswith(_STATE_STORE_PROJECT_PREFIX):
                projects.add(name)
    return projects


def _compose_project_name(compose_path):
    """The top-level ``name:`` of a compose file, or "" when it cannot be determined."""
    try:
        document = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return ""
    name = document.get("name") if isinstance(document, dict) else None
    return name if isinstance(name, str) else ""


def _warn_teardown_failure(test_id, argv, stderr):
    warnings.warn(
        f"state-store compose project may have been left behind by {test_id}: "
        f"`{shlex.join(argv)}` exited non-zero: {stderr}",
        stacklevel=2,
    )


def _teardown_compose_project(test_id, project, compose_path):
    """Bring compose project ``project`` down, falling back to raw docker commands."""
    if compose_path:
        argv = [
            "docker", "compose", "-p", project, "-f", compose_path,
            "down", "--volumes", "--remove-orphans",
        ]
        returncode, _, stderr = _docker(argv)
        if returncode == 0:
            return
        if not _is_missing(stderr):
            _warn_teardown_failure(test_id, argv, stderr)
    containers = [
        "docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={project}",
    ]
    returncode, stdout, stderr = _docker(containers)
    if returncode != 0:
        _warn_teardown_failure(test_id, containers, stderr)
    else:
        container_ids = stdout.split()
        if container_ids:
            argv = ["docker", "rm", "-f", *container_ids]
            returncode, _, stderr = _docker(argv)
            if returncode != 0 and not _is_missing(stderr):
                _warn_teardown_failure(test_id, argv, stderr)
    for argv in (
        ["docker", "network", "rm", f"{project}_default"],
        ["docker", "volume", "rm", f"{project}_data"],
    ):
        returncode, _, stderr = _docker(argv)
        if returncode != 0 and not _is_missing(stderr):
            _warn_teardown_failure(test_id, argv, stderr)


def _remove_new_state_store_projects(test_id, tmp_path, before):
    """Tear down every hermes-state-store-* project that appeared since ``before``."""
    targets = {name: "" for name in _list_state_store_projects() - before}
    # ``compose ls`` only shows projects that still own containers, so also derive
    # targets from the compose files the test wrote beneath tmp_path.
    try:
        compose_paths = sorted(tmp_path.rglob("state-store/postgresql/compose.yaml"))
    except OSError as exc:
        warnings.warn(f"could not scan {tmp_path} for state-store compose files: {exc!r}")
        compose_paths = []
    for compose_path in compose_paths:
        name = _compose_project_name(compose_path)
        if name.startswith(_STATE_STORE_PROJECT_PREFIX):
            targets.setdefault(name, str(compose_path))
    for project, compose_path in sorted(targets.items()):
        _teardown_compose_project(test_id, project, compose_path)


@pytest.fixture(autouse=True, scope="function")
def _teardown_bootstrapped_state_store(tmp_path, request):
    """Remove every ``hermes-state-store-*`` compose project the test bootstrapped.

    ``bootstrap_postgresql_state_store`` deliberately keeps the service running
    (``restart: unless-stopped``) and never runs ``compose down``. Wizard-level tests
    that point HERMES_HOME at ``tmp_path`` would otherwise leak one container, network
    and volume per test, all of which come back on every docker restart.
    """
    if shutil.which("docker") is None:
        yield
        return
    before = _list_state_store_projects()
    yield
    try:
        _remove_new_state_store_projects(request.node.nodeid, tmp_path, before)
    except Exception as exc:  # teardown must never mask the test outcome
        warnings.warn(f"state-store teardown for {request.node.nodeid} failed: {exc!r}")


# ---------------------------------------------------------------------------
# _offer_openclaw_migration — unit tests
# ---------------------------------------------------------------------------


class TestOfferOpenclawMigration:
    """Test the _offer_openclaw_migration helper in isolation."""



    def test_skips_when_user_declines(self, tmp_path):
        """Should return False when user declines the migration prompt."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        script = tmp_path / "openclaw_to_hermes.py"
        script.write_text("# placeholder")
        with (
            patch("hermes_cli.setup.Path.home", return_value=tmp_path),
            patch.object(setup_migration, "_OPENCLAW_SCRIPT", script),
            patch.object(setup_mod, "prompt_yes_no", return_value=False),
        ):
            assert setup_mod._offer_openclaw_migration(tmp_path / ".hermes") is False

    def test_runs_migration_when_user_accepts(self, tmp_path):
        """Should run dry-run preview first, then execute after confirmation."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()

        # Create a fake hermes home with config
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        config_path = hermes_home / "config.yaml"
        config_path.write_text("agent:\n  max_turns: 90\n")

        # Build a fake migration module
        fake_mod = ModuleType("openclaw_to_hermes")
        fake_mod.resolve_selected_options = MagicMock(return_value={"soul", "memory"})
        fake_migrator = MagicMock()
        fake_migrator.migrate.return_value = {
            "summary": {"migrated": 3, "skipped": 1, "conflict": 0, "error": 0},
            "items": [{"kind": "config", "status": "migrated", "destination": "/tmp/x"}],
            "output_dir": str(hermes_home / "migration"),
        }
        fake_mod.Migrator = MagicMock(return_value=fake_migrator)

        script = tmp_path / "openclaw_to_hermes.py"
        script.write_text("# placeholder")

        with (
            patch("hermes_cli.setup.Path.home", return_value=tmp_path),
            patch.object(setup_migration, "_OPENCLAW_SCRIPT", script),
            # Both prompts answered Yes: preview offer + proceed confirmation
            patch.object(setup_mod, "prompt_yes_no", return_value=True),
            patch.object(setup_mod, "get_config_path", return_value=config_path),
            patch("importlib.util.spec_from_file_location") as mock_spec_fn,
        ):
            # Wire up the fake module loading
            mock_spec = MagicMock()
            mock_spec.loader = MagicMock()
            mock_spec_fn.return_value = mock_spec

            def exec_module(mod):
                mod.resolve_selected_options = fake_mod.resolve_selected_options
                mod.Migrator = fake_mod.Migrator

            mock_spec.loader.exec_module = exec_module

            result = setup_mod._offer_openclaw_migration(hermes_home)

        assert result is True
        fake_mod.resolve_selected_options.assert_called_once_with(
            None, None, preset="full"
        )
        # Migrator called twice: once for dry-run preview, once for execution
        assert fake_mod.Migrator.call_count == 2

        # First call: dry-run preview (execute=False, overwrite=True to show all)
        preview_kwargs = fake_mod.Migrator.call_args_list[0][1]
        assert preview_kwargs["execute"] is False
        assert preview_kwargs["overwrite"] is True
        assert preview_kwargs["migrate_secrets"] is True
        assert preview_kwargs["preset_name"] == "full"

        # Second call: actual execution (execute=True, overwrite=False to preserve)
        exec_kwargs = fake_mod.Migrator.call_args_list[1][1]
        assert exec_kwargs["execute"] is True
        assert exec_kwargs["overwrite"] is False
        assert exec_kwargs["migrate_secrets"] is True
        assert exec_kwargs["preset_name"] == "full"

        # migrate() called twice (once per Migrator instance)
        assert fake_migrator.migrate.call_count == 2


    def test_handles_migration_error_gracefully(self, tmp_path):
        """Should catch exceptions and return False."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        config_path = hermes_home / "config.yaml"
        config_path.write_text("")

        script = tmp_path / "openclaw_to_hermes.py"
        script.write_text("# placeholder")

        with (
            patch("hermes_cli.setup.Path.home", return_value=tmp_path),
            patch.object(setup_migration, "_OPENCLAW_SCRIPT", script),
            patch.object(setup_mod, "prompt_yes_no", return_value=True),
            patch.object(setup_mod, "get_config_path", return_value=config_path),
            patch(
                "importlib.util.spec_from_file_location",
                side_effect=RuntimeError("boom"),
            ),
        ):
            result = setup_mod._offer_openclaw_migration(hermes_home)

        assert result is False


# ---------------------------------------------------------------------------
# Integration with run_setup_wizard — first-time flow
# ---------------------------------------------------------------------------


def _first_time_args() -> Namespace:
    return Namespace(
        section=None,
        non_interactive=False,
        reset=False,
    )




# ---------------------------------------------------------------------------
# _get_section_config_summary / _skip_configured_section — unit tests
# ---------------------------------------------------------------------------


class TestGetSectionConfigSummary:
    """Test the _get_section_config_summary helper."""

    def test_model_returns_none_without_api_key(self):
        with patch.object(setup_mod, "get_env_value", return_value=""):
            result = setup_migration._get_section_config_summary({}, "model")
        assert result is None




    # Regression tests for issue #13025: the model / gateway summaries used
    # stale, hardcoded env-var allowlists that drifted from the real setup +
    # status flows.  Every case below would previously return ``None`` and
    # force OpenClaw migration to re-run setup for an already-configured
    # section.




    def test_model_ignores_claude_code_oauth_token(self):
        """CLAUDE_CODE_OAUTH_TOKEN is set by Claude Code itself and must not
        trigger skip — mirrors the _IMPLICIT_ENV_VARS guard in
        is_provider_explicitly_configured()."""
        def env_side(key):
            return "sk-ant-oat01-xxx" if key == "CLAUDE_CODE_OAUTH_TOKEN" else ""

        with patch.object(setup_mod, "get_env_value", side_effect=env_side):
            result = setup_migration._get_section_config_summary({}, "model")
        assert result is None




class TestSkipConfiguredSection:
    """Test the _skip_configured_section helper."""


    def test_returns_true_when_user_skips(self):
        def env_side(key):
            return "sk-xxx" if key == "OPENROUTER_API_KEY" else ""

        with (
            patch.object(setup_mod, "get_env_value", side_effect=env_side),
            patch.object(setup_mod, "prompt_yes_no", return_value=False),
        ):
            result = setup_mod._skip_configured_section(
                {"model": "openai/gpt-4"}, "model", "Model"
            )
        assert result is True


class TestSetupWizardSkipsConfiguredSections:
    """After migration, already-configured sections should offer skip."""

    def test_sections_skipped_when_migration_imported_settings(self, tmp_path):
        """When migration ran and API key exists, model section should be skippable.

        Simulates the real flow: get_env_value returns "" during the is_existing
        check (before migration), then returns a key after migration imported it.
        """
        args = _first_time_args()

        # Track whether migration has "run" — after it does, API key is available
        migration_done = {"value": False}

        def env_side(key):
            if migration_done["value"] and key == "OPENROUTER_API_KEY":
                return "sk-xxx"
            return ""

        def fake_migration(hermes_home):
            migration_done["value"] = True
            return True

        reloaded_config = {"model": "openai/gpt-4"}

        # _platform_status (called by the gateway summary path) reads env
        # vars via hermes_cli.gateway.get_env_value, NOT setup_mod's. Patch
        # both so sibling tests can't leak a TELEGRAM_BOT_TOKEN /
        # WHATSAPP_* / etc. through and trick the wizard into thinking the
        # gateway section is already configured (which would skip it).
        import hermes_cli.gateway as gateway_mod

        with (
            patch.object(setup_mod, "ensure_hermes_home"),
            patch.object(
                setup_mod, "load_config",
                side_effect=[{}, reloaded_config],
            ),
            patch.object(setup_mod, "get_hermes_home", return_value=tmp_path),
            patch.object(setup_mod, "get_env_value", side_effect=env_side),
            patch.object(gateway_mod, "get_env_value", side_effect=env_side),
            patch.object(setup_mod, "is_interactive_stdin", return_value=True),
            patch("hermes_cli.auth.get_active_provider", return_value=None),
            patch("builtins.input", return_value=""),
            patch.object(setup_mod, "prompt_choice", return_value=1),
            # Migration succeeds and flips the env_side flag
            patch.object(
                setup_mod, "_offer_openclaw_migration",
                side_effect=fake_migration,
            ),
            # User says No to all reconfig prompts
            patch.object(setup_mod, "prompt_yes_no", return_value=False),
            patch.object(setup_mod, "setup_model_provider") as mock_model,
            patch.object(setup_mod, "setup_terminal_backend") as mock_terminal,
            patch.object(setup_mod, "setup_agent_settings") as mock_agent,
            patch.object(setup_mod, "setup_gateway") as mock_gateway,
            patch.object(setup_mod, "setup_tools") as mock_tools,
            patch.object(setup_mod, "save_config"),
            patch.object(setup_mod, "_print_setup_summary"),
        ):
            setup_mod.run_setup_wizard(args)

        # Model has API key → skip offered, user said No → section NOT called
        mock_model.assert_not_called()
        # Terminal/agent always have a summary → skip offered, user said No
        mock_terminal.assert_not_called()
        mock_agent.assert_not_called()
        # Gateway has no tokens (env_side returns "" for gateway keys) → section runs
        mock_gateway.assert_called_once()
        # Tools have no keys → section runs
        mock_tools.assert_called_once()
