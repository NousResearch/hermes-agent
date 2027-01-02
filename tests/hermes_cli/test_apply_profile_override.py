"""Regression tests for _apply_profile_override HERMES_HOME guard (issue #22502).

When HERMES_HOME is set to the hermes root (e.g. systemd hardcodes
HERMES_HOME=/root/.hermes), _apply_profile_override must still read
active_profile and update HERMES_HOME to the profile directory.

When HERMES_HOME is already a profile directory (.../profiles/<name>),
_apply_profile_override must trust it and return without re-reading
active_profile (child-process inheritance contract).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from tests.fixtures.child_env import hermes_child_env


@pytest.fixture(autouse=True)
def _platform_home(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_constants._get_platform_default_hermes_home", lambda: tmp_path / ".hermes")


def _run_apply_profile_override(
    tmp_path, monkeypatch, *, hermes_home: str | None, active_profile: str | None,
    argv: list[str] | None = None, extra_env: dict[str, str] | None = None,
    create_active_profile: bool = True,
):
    """Run _apply_profile_override in isolation.

    Returns the value of os.environ["HERMES_HOME"] after the call,
    or None if unset.
    """
    hermes_root = tmp_path / ".hermes"
    hermes_root.mkdir(parents=True, exist_ok=True)

    if active_profile is not None:
        (hermes_root / "active_profile").write_text(active_profile, encoding="utf-8")

    if create_active_profile and active_profile and active_profile != "default":
        (hermes_root / "profiles" / active_profile).mkdir(parents=True, exist_ok=True)
        (hermes_root / "profiles" / active_profile / "config.yaml").write_text(
            "{}\n", encoding="utf-8")  # identity marker

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if hermes_home is not None:
        monkeypatch.setenv("HERMES_HOME", hermes_home)
    else:
        monkeypatch.delenv("HERMES_HOME", raising=False)

    monkeypatch.setattr(sys, "argv", argv or ["hermes", "gateway", "start"])

    # Scrub supervisor markers the host environment may carry (systemd-run
    # CI runners export INVOCATION_ID) so each test controls them explicitly.
    for var in (
        "HERMES_SUPERVISED_CHILD",
        "HERMES_S6_SUPERVISED_CHILD",
        "INVOCATION_ID",
        "HERMES_GATEWAY_EXTERNAL_SUPERVISOR",
        "HERMES_SESSION_PROFILE",
        "HERMES_DELEGATED_CHILD_CONTEXT",
    ):
        monkeypatch.delenv(var, raising=False)

    for key, value in (extra_env or {}).items():
        monkeypatch.setenv(key, value)

    from hermes_cli.main import _apply_profile_override
    _apply_profile_override()

    return os.environ.get("HERMES_HOME")


@pytest.mark.parametrize("argv", [
    ["hermes", "-p", "work", "config", "path"],  # explicit flag
    ["hermes", "config", "path"],  # sticky active_profile file
])
def test_unexpected_profile_lookup_failure_exits_nonzero(
    tmp_path, monkeypatch, capsys, argv,
):
    """An unexpected failure resolving a REQUESTED profile must exit non-zero,
    not silently fall back to the default profile (#152716): the fallback
    would read and write the default profile's config, .env and state.db."""
    import hermes_cli.profiles as profiles_mod

    def _broken_lookup(_name):
        raise RuntimeError("boom")

    monkeypatch.setattr(profiles_mod, "resolve_profile_env", _broken_lookup)
    monkeypatch.setattr("hermes_cli._startup_fast.live_profile_home", _broken_lookup)
    with pytest.raises(SystemExit) as exc:
        _run_apply_profile_override(
            tmp_path, monkeypatch, hermes_home=None, active_profile="work", argv=argv,
        )
    assert exc.value.code == 1
    assert "profile override failed" in capsys.readouterr().err


def test_broken_profile_lookup_ignored_when_no_profile_requested(
    tmp_path, monkeypatch,
):
    """With no profile requested, a broken profile lookup must not block
    startup: the silent fallback survives only for the unrequested case
    (#152716)."""
    import hermes_cli.profiles as profiles_mod

    def _broken_lookup(_name):
        raise RuntimeError("boom")

    monkeypatch.setattr(profiles_mod, "resolve_profile_env", _broken_lookup)
    result = _run_apply_profile_override(
        tmp_path, monkeypatch, hermes_home=None, active_profile=None,
        argv=["hermes", "config", "path"],
    )
    assert result is None


@pytest.mark.parametrize("argv", [
    ["hermes", "profile", "list"],
    ["hermes", "profile", "use", "default"],
    ["hermes", "uninstall"],
    ["hermes", "uninstall", "--dry-run"],
    ["hermes", "uninstall", "--help"],
])
@pytest.mark.parametrize("exported_home", [False, True])
def test_missing_sticky_profile_allows_recovery_commands(
    tmp_path, monkeypatch, capsys, argv, exported_home,
):
    root = tmp_path / ".hermes"
    result = _run_apply_profile_override(
        tmp_path, monkeypatch, hermes_home=str(root) if exported_home else None,
        active_profile="ray",
        create_active_profile=False, argv=argv,
    )

    assert result == str(root)
    assert "saved profile 'ray' no longer exists; running this recovery command" in capsys.readouterr().err
    if argv[1:3] == ["profile", "use"]:
        from hermes_cli.profile_cmd import cmd_profile

        cmd_profile(SimpleNamespace(profile_action="use", profile_name="default"))
        assert not (root / "active_profile").exists()
    else:
        assert (root / "active_profile").read_text(encoding="utf-8-sig") == "ray"


@pytest.mark.parametrize("argv, expect_hint", [
    (["hermes", "chat"], True),
    (["hermes", "uninstall", "--data"], True),
    (["hermes", "uninstall", "--dat", "--yes"], True),
    (["hermes", "uninstall", "--full", "--yes"], True),
    (["hermes", "uninstall", "--fu"], True),
    (["hermes", "uninstall", "--full", "--data"], True),
    (["hermes", "-p", "ray", "uninstall"], False),  # explicit -p keeps the create hint
])
def test_missing_profile_still_blocks_other_or_explicit_commands(
    tmp_path, monkeypatch, capsys, argv, expect_hint,
):
    with pytest.raises(SystemExit) as exc:
        _run_apply_profile_override(
            tmp_path, monkeypatch, hermes_home=str(tmp_path / ".hermes"),
            active_profile="ray", create_active_profile=False, argv=argv,
        )
    assert exc.value.code == 1
    assert ("hermes profile use default" in capsys.readouterr().err) is expect_hint


class TestApplyProfileOverrideHermesHomeGuard:
    """Regression guard for issue #22502.

    Verifies that HERMES_HOME pointing to the hermes root does NOT suppress
    the active_profile check, while HERMES_HOME already pointing to a
    profile directory IS trusted as-is.
    """

    def test_hermes_home_at_root_with_active_profile_is_redirected(
        self, tmp_path, monkeypatch
    ):
        """HERMES_HOME=/root/.hermes + active_profile=coder must redirect
        HERMES_HOME to .../profiles/coder.

        Bug scenario from #22502: systemd sets HERMES_HOME to the hermes root
        and the user switches to a profile via `hermes profile use`.
        Before the fix, the guard returned early and active_profile was ignored.
        """
        hermes_root = tmp_path / ".hermes"
        hermes_root.mkdir(parents=True, exist_ok=True)

        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="coder",
        )

        assert result is not None, "HERMES_HOME must be set after profile redirect"
        assert "profiles" in result, (
            f"Expected HERMES_HOME to point into profiles/ dir, got: {result!r}"
        )
        assert result.endswith("coder"), (
            f"Expected HERMES_HOME to end with 'coder', got: {result!r}"
        )

    @pytest.mark.parametrize("custom_root", [False, True])
    def test_profile_home_spelled_with_dotdot_is_trusted_as_is(self, tmp_path, monkeypatch, custom_root):
        """<root>/profiles/x/../w is the profile w: the root's sticky active_profile does not re-home it."""
        root = tmp_path / "deployment" if custom_root else tmp_path / ".hermes"
        for name in ("x", "w", "coder"):
            (root / "profiles" / name).mkdir(parents=True)
            (root / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
        (root / "config.yaml").write_text("{}\n", encoding="utf-8")
        (root / "active_profile").write_text("coder", encoding="utf-8")
        spelled = f"{root}/profiles/x/../w"

        result = _run_apply_profile_override(
            tmp_path, monkeypatch, hermes_home=spelled, active_profile=None, argv=["hermes", "config", "path"],
        )

        assert result == spelled


    @pytest.mark.platforms("posix")
    def test_sudo_explicit_profile_resolves_invoking_users_profile(self, tmp_path, monkeypatch):
        """sudo elias ... should resolve `-p elias` under SUDO_USER, not root."""
        root_home = tmp_path / "root"
        user_home = tmp_path / "home" / "hermes"
        profile_dir = user_home / ".hermes" / "profiles" / "elias"
        profile_dir.mkdir(parents=True, exist_ok=True)
        (profile_dir / "config.yaml").write_text(
            "{}\n", encoding="utf-8")  # identity marker: a bare dir does not resolve
        (root_home / ".hermes").mkdir(parents=True, exist_ok=True)

        monkeypatch.setattr(Path, "home", lambda: root_home)
        monkeypatch.setenv("SUDO_USER", "hermes")
        monkeypatch.delenv("HERMES_HOME", raising=False)
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        monkeypatch.setattr(sys, "argv", ["hermes", "-p", "elias", "gateway", "install", "--system"])

        import pwd

        monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(pw_dir=str(user_home)))

        from hermes_cli.main import _apply_profile_override, _resolve_sudo_user_profile_env
        _apply_profile_override()

        assert os.environ.get("HERMES_HOME") == str(profile_dir)
        assert sys.argv == ["hermes", "gateway", "install", "--system"]
        # Same identity gate as ``-p`` without sudo: a marker-less shell is not a profile.
        (user_home / ".hermes" / "profiles" / "ghost" / "cron").mkdir(parents=True)
        assert _resolve_sudo_user_profile_env("ghost") is None




class TestSupervisedChildIgnoresStickyProfile:
    """The reserved default gateway s6 slot must not follow active_profile.

    Inside the Docker s6 image the ``gateway-default`` service slot runs a
    bare ``hermes gateway run`` (no ``-p``) to mean "the root HERMES_HOME
    profile". The run-script exports ``HERMES_S6_SUPERVISED_CHILD=1``.
    Without a guard, ``_apply_profile_override`` would read the sticky
    ``active_profile`` file (set by e.g. the dashboard profile switcher) and
    redirect the reserved default gateway into that profile — producing a
    duplicate gateway for the active profile and no real default gateway.
    """


    def test_non_supervised_run_still_follows_active_profile(
        self, tmp_path, monkeypatch
    ):
        """Without the sentinel, a normal `hermes gateway run` still honors
        active_profile — the guard is scoped strictly to supervised children."""
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=None,
            active_profile="briefer",
            argv=["hermes", "gateway", "run"],
        )

        assert result is not None
        assert result.endswith("briefer")

    def test_supervised_named_profile_flag_still_wins(self, tmp_path, monkeypatch):
        """A supervised named-profile slot passes ``-p <name>`` explicitly;
        that must still resolve (the sentinel guard only skips the sticky
        active_profile fallback, never an explicit flag)."""
        hermes_root = tmp_path / ".hermes"
        hermes_root.mkdir(parents=True, exist_ok=True)
        (hermes_root / "active_profile").write_text("briefer", encoding="utf-8")
        for name in ("briefer", "coder"):
            (hermes_root / "profiles" / name).mkdir(parents=True, exist_ok=True)
            (hermes_root / "profiles" / name / "config.yaml").write_text(
                "{}\n", encoding="utf-8")  # identity marker

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.delenv("HERMES_HOME", raising=False)
        monkeypatch.setenv("HERMES_S6_SUPERVISED_CHILD", "1")
        monkeypatch.setattr(sys, "argv", ["hermes", "-p", "coder", "gateway", "run"])

        from hermes_cli.main import _apply_profile_override
        _apply_profile_override()

        result = os.environ.get("HERMES_HOME")
        assert result is not None
        assert result.endswith("coder")



class TestGeneralizedSupervisorMarkers:
    """Regression tests for issue #74872.

    A systemd/launchd/Scheduled-Task supervised gateway launch pins its
    profile identity via the unit's HERMES_HOME (root home for the default
    profile). It must NEVER follow the sticky ``active_profile`` file —
    otherwise the default-profile gateway silently assumes another profile's
    identity (logs + Telegram bot token) and double-polls that profile's
    token. Markers: HERMES_SUPERVISED_CHILD (generalized, exported by
    generated units), INVOCATION_ID (systemd, gateway commands only), and
    HERMES_GATEWAY_EXTERNAL_SUPERVISOR (explicit opt-in).
    """

    def _root_home(self, tmp_path):
        hermes_root = tmp_path / ".hermes"
        hermes_root.mkdir(parents=True, exist_ok=True)
        return hermes_root

    def test_supervised_child_marker_skips_active_profile(
        self, tmp_path, monkeypatch
    ):
        """HERMES_SUPERVISED_CHILD=1 + root HERMES_HOME must keep the
        default profile's home even when active_profile names another
        profile (the #74872 identity-assumption vector)."""
        hermes_root = self._root_home(tmp_path)
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="telegram_nick",
            argv=["hermes", "gateway", "run"],
            extra_env={"HERMES_SUPERVISED_CHILD": "1"},
        )
        assert result == str(hermes_root), (
            f"supervised default gateway was redirected to {result!r}"
        )

    def test_systemd_invocation_id_skips_active_profile_for_gateway(
        self, tmp_path, monkeypatch
    ):
        """INVOCATION_ID (systemd service child) must suppress the sticky
        redirect for gateway commands — covers units installed before the
        HERMES_SUPERVISED_CHILD marker existed."""
        hermes_root = self._root_home(tmp_path)
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="telegram_nick",
            argv=["hermes", "gateway", "run"],
            extra_env={"INVOCATION_ID": "deadbeef" * 4},
        )
        assert result == str(hermes_root)

    def test_invocation_id_does_not_affect_non_gateway_commands(
        self, tmp_path, monkeypatch
    ):
        """INVOCATION_ID leaks into every descendant of a systemd-launched
        process (CI runners, user services). Non-gateway commands must keep
        honoring the sticky active_profile."""
        hermes_root = self._root_home(tmp_path)
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="coder",
            argv=["hermes", "chat"],
            extra_env={"INVOCATION_ID": "deadbeef" * 4},
        )
        assert result is not None
        assert result.endswith("coder")

    def test_external_supervisor_marker_skips_active_profile(
        self, tmp_path, monkeypatch
    ):
        hermes_root = self._root_home(tmp_path)
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="telegram_nick",
            argv=["hermes", "gateway", "run"],
            extra_env={"HERMES_GATEWAY_EXTERNAL_SUPERVISOR": "1"},
        )
        assert result == str(hermes_root)

    def test_desktop_ssh_serve_child_skips_active_profile(self, tmp_path, monkeypatch):
        """A Desktop-owned `serve --ssh-session-token-file` child names its profile explicitly
        (or none for the root home); the remote host's sticky active_profile must not re-home
        it, or Settings read one profile's config.yaml while the user edits another."""
        hermes_root = self._root_home(tmp_path)
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(hermes_root),
            active_profile="telegram_nick",
            argv=["hermes", "serve", "--isolated", "--host", "127.0.0.1", "--port", "0",
                  "--ssh-session-token-file", "/tmp/x/y.token"],
        )
        assert result == str(hermes_root)

    def test_generated_systemd_unit_exports_supervised_marker(
        self, tmp_path, monkeypatch
    ):
        """The generated systemd unit must carry the marker so fresh installs
        are protected without relying on the INVOCATION_ID heuristic."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        (tmp_path / "home").mkdir()
        from hermes_cli.gateway import generate_systemd_unit

        unit = generate_systemd_unit()
        assert 'Environment="HERMES_SUPERVISED_CHILD=1"' in unit

    @pytest.mark.platforms("posix")
    def test_generated_launchd_plist_exports_supervised_marker(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        (tmp_path / "home").mkdir()
        from hermes_cli.gateway import generate_launchd_plist

        plist = generate_launchd_plist()
        assert "<key>HERMES_SUPERVISED_CHILD</key>" in plist


class TestS6ContainerGatewayRun:
    """Inside the s6 image a bare ``gateway run`` (the image's CMD) redirects to the supervised
    ``gateway-default`` slot. It must keep that root identity whatever ``active_profile`` says;
    otherwise every container boot starts the named slot the reconciler registered down."""

    def test_the_redirected_run_keeps_the_root_home_despite_the_active_profile(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("hermes_cli.service_manager._s6_running", lambda: True)
        root = tmp_path / ".hermes"
        result = _run_apply_profile_override(
            tmp_path, monkeypatch, hermes_home=str(root), active_profile="coder",
            argv=["hermes", "gateway", "run"],
        )
        assert result == str(root)

    def test_a_foreground_run_and_other_verbs_still_follow_the_active_profile(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("hermes_cli.service_manager._s6_running", lambda: True)
        root = tmp_path / ".hermes"
        for argv in (["hermes", "gateway", "run", "--no-supervise"], ["hermes", "chat"]):
            result = _run_apply_profile_override(
                tmp_path, monkeypatch, hermes_home=str(root), active_profile="coder", argv=argv,
            )
            assert result == str(root / "profiles" / "coder"), argv


def test_module_entry_keeps_an_explicit_default_profile_over_the_sticky_one(tmp_path):
    """`python -m hermes_cli.main --profile default` (how Hermes spawns its own CLI) stays on the root
    home while active_profile names another profile: a second import of the module must not re-read
    the stripped argv and fall to the sticky profile."""
    import subprocess
    root = tmp_path / ".hermes"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "profiles" / "work" / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    env = hermes_child_env(lambda k: not k.startswith("HERMES_"))
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(root),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))

    out = subprocess.run([sys.executable, "-m", "hermes_cli.main", "--profile", "default", "config", "path"],
                         env=env, capture_output=True, text=True, timeout=120, check=True).stdout

    assert Path(out.strip().splitlines()[-1]).resolve() == (root / "config.yaml").resolve()


class TestSessionProfileOverridesStickyProfile:
    """Regression tests for #159008.

    A bare ``hermes <cmd>`` spawned from inside an agent session must act on that
    session's profile rather than following ``~/.hermes/active_profile`` into an
    unrelated profile, while preserving explicit ``-p`` flags and profile-routed
    subagent ``HERMES_HOME`` bindings.
    """

    @pytest.mark.parametrize("exported_root", [True, False])
    def test_default_session_profile_ignores_sticky_active_profile(
        self, tmp_path, monkeypatch, exported_root,
    ):
        root = tmp_path / ".hermes"
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(root) if exported_root else None,
            active_profile="someprofile",
            argv=["hermes", "config", "set", "display.skin", "mono"],
            extra_env={"HERMES_SESSION_PROFILE": "default"},
        )
        assert result == str(root)

    def test_named_session_profile_overrides_sticky_active_profile(
        self, tmp_path, monkeypatch,
    ):
        root = tmp_path / ".hermes"
        (root / "profiles" / "coder").mkdir(parents=True, exist_ok=True)
        (root / "profiles" / "coder" / "config.yaml").write_text("{}\n", encoding="utf-8")
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(root),
            active_profile="someprofile",
            argv=["hermes", "cron", "list"],
            extra_env={"HERMES_SESSION_PROFILE": "coder"},
        )
        assert result == str(root / "profiles" / "coder")

    def test_custom_session_profile_preserves_custom_home(
        self, tmp_path, monkeypatch,
    ):
        custom_home = tmp_path / "custom-hermes-home"
        (custom_home / "profiles" / "someprofile").mkdir(parents=True, exist_ok=True)
        (custom_home / "profiles" / "someprofile" / "config.yaml").write_text("{}\n", encoding="utf-8")
        (custom_home / "active_profile").write_text("someprofile\n", encoding="utf-8")
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(custom_home),
            active_profile="someprofile",
            argv=["hermes", "config", "path"],
            extra_env={"HERMES_SESSION_PROFILE": "custom"},
        )
        assert result == str(custom_home)

    def test_explicit_profile_flag_still_wins_over_session_profile(
        self, tmp_path, monkeypatch,
    ):
        root = tmp_path / ".hermes"
        (root / "profiles" / "target").mkdir(parents=True, exist_ok=True)
        (root / "profiles" / "target" / "config.yaml").write_text("{}\n", encoding="utf-8")
        result = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(root),
            active_profile="someprofile",
            argv=["hermes", "-p", "target", "config", "path"],
            extra_env={"HERMES_SESSION_PROFILE": "default"},
        )
        assert result == str(root / "profiles" / "target")

    def test_routed_subagent_profile_home_wins_over_parent_session_profile(
        self, tmp_path, monkeypatch,
    ):
        """A profile-routed subagent binds target ``HERMES_HOME`` while keeping the
        parent's ``HERMES_SESSION_PROFILE`` for delivery; both directions (default ->
        named and named -> default) must stay on the subagent's bound ``HERMES_HOME``."""
        root = tmp_path / ".hermes"
        coder_dir = root / "profiles" / "coder"
        coder_dir.mkdir(parents=True, exist_ok=True)
        (coder_dir / "config.yaml").write_text("{}\n", encoding="utf-8")

        to_named = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(coder_dir),
            active_profile="someprofile",
            argv=["hermes", "config", "path"],
            extra_env={
                "HERMES_SESSION_PROFILE": "default",
                "HERMES_DELEGATED_CHILD_CONTEXT": str(root),
            },
        )
        assert to_named == str(coder_dir)

        to_default = _run_apply_profile_override(
            tmp_path,
            monkeypatch,
            hermes_home=str(root),
            active_profile="someprofile",
            argv=["hermes", "config", "path"],
            extra_env={
                "HERMES_SESSION_PROFILE": "coder",
                "HERMES_DELEGATED_CHILD_CONTEXT": str(coder_dir),
            },
        )
        assert to_default == str(root)

    def test_bare_cli_subprocess_in_default_session_keeps_default_config_path(self, tmp_path):
        """End-to-end subprocess check: ``python -m hermes_cli.main config path`` inside a
        default-profile session resolves ``~/.hermes/config.yaml``, not ``active_profile``."""
        import subprocess

        root = tmp_path / ".hermes"
        (root / "profiles" / "someprofile").mkdir(parents=True)
        (root / "profiles" / "someprofile" / "config.yaml").write_text("{}\n", encoding="utf-8")
        (root / "active_profile").write_text("someprofile\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
        env.update(
            HOME=str(tmp_path),
            USERPROFILE=str(tmp_path),
            HERMES_HOME=str(root),
            HERMES_SESSION_PROFILE="default",
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        )

        out = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "config", "path"],
            env=env, capture_output=True, text=True, timeout=120, check=True,
        ).stdout

        assert Path(out.strip().splitlines()[-1]).resolve() == (root / "config.yaml").resolve()
