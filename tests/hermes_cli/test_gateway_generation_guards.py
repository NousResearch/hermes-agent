"""Persisted supervisor commands bind to the install root, never a dependency
generation workspace (regression for #131164).

A generation's venv console script runs with PROJECT_ROOT inside
``installs/<key>/environments/<gen>/workspace`` — a GC-able tree whose own
install key has no committed environment, so a definition persisted from
there crash-loops the supervised service with "no dependency environment
is committed". Generation must map back to the owning checkout, a
definition the mapping cannot vouch for must never be written (the shared
writer gate ``gateway_service_owner.refuse_service_write``), and ``pm
repair``'s heal rewrites only generations this checkout owns — reporting
unreadable results as unverified and leaving unloaded launchd jobs
unloaded.
"""
import hermes_cli.gateway as gateway_cli
import hermes_cli.gateway_launchd as gateway_launchd
import pm.cli as pm_cli
from hermes_cli.gateway_launcher_viability import refuse_generation_launcher_write
from pm.environments import owning_install_root, own_install_state_dir


def _workspace_rooted_install(tmp_path, monkeypatch, name="checkout"):
    """A checkout, its path-hashed install state, and the generation workspace under it."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    checkout = tmp_path / name
    (checkout / "pm").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    state = own_install_state_dir(checkout)
    workspace = state / "environments" / ("g" * 32) / "workspace"
    (workspace / "pm").mkdir(parents=True)
    (workspace / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (state / "inputs").mkdir(parents=True)
    (state / "inputs" / ".project-root").write_text(str(checkout), encoding="utf-8")
    return checkout, workspace


def _generation_launcher(workspace):
    return f"{workspace}/.hermes/bin/hermes"


def _poisoned_unit(workspace):
    return f'[Service]\nExecStart="{_generation_launcher(workspace)}" "gateway" "run"\n'


def _poisoned_plist(workspace):
    return (f"<plist><key>ProgramArguments</key><array>"
            f"<string>{_generation_launcher(workspace)}</string>"
            f"</array></plist>\n")


class TestGenerationRootedServiceBinding:
    """The two end-to-end contracts: canonicalize the root, refuse the unsafe write."""

    def test_generation_rooted_invocation_writes_checkout_bound_definitions(
        self, tmp_path, monkeypatch
    ):
        checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        monkeypatch.setattr(gateway_cli, "PROJECT_ROOT", workspace)
        monkeypatch.setattr(gateway_cli, "get_python_path", lambda: "/usr/bin/python3")

        unit = gateway_cli.generate_systemd_unit(system=False)
        exec_lines = [
            line
            for line in unit.splitlines()
            if line.strip().startswith(("ExecStart", "ExecStop"))
        ]
        assert exec_lines, "the unit must carry launch commands"
        assert all(
            str(checkout.resolve()) in line for line in exec_lines
        ), "Exec directives must launch from the owning checkout"
        assert str(workspace) not in unit

        plist = gateway_cli.generate_launchd_plist()
        assert str(workspace) not in plist
        assert str(checkout.resolve()) in plist

    def test_refusal_leaves_an_unsafe_definition_untouched(
        self, tmp_path, monkeypatch, capsys
    ):
        checkout, _workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        monkeypatch.setattr(gateway_cli, "PROJECT_ROOT", _workspace)
        monkeypatch.setattr(gateway_cli, "get_python_path", lambda: "/usr/bin/python3")
        # Synthetic poisoned roots outside the tmp tree: the tmp_path fixture lives under
        # /tmp/pytest-of-, which the pre-existing pytest safety belt refuses before the
        # generation guard can be exercised.
        poisoned_exec = "/srv/hermes-home/installs/aabbcc/environments/" + ("g" * 32) + "/workspace/.hermes/bin/hermes"
        ran = []
        monkeypatch.setattr(gateway_cli, "_run_systemctl", lambda args, **kwargs: ran.append(args))

        unit_path = tmp_path / "hermes-gateway.service"
        unit_path.write_text("old unit\n", encoding="utf-8")
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
        monkeypatch.setattr(
            gateway_cli,
            "generate_systemd_unit",
            lambda system=False, run_as_user=None: f'[Service]\nExecStart="{poisoned_exec}" "gateway" "run"\n',
        )
        monkeypatch.setattr(gateway_cli, "_sync_hermes_home_from_systemd_unit", lambda **_: None)

        assert gateway_cli.refresh_systemd_unit_if_needed(system=False) is False
        assert unit_path.read_text(encoding="utf-8") == "old unit\n"
        assert not any("daemon-reload" in str(args) for args in ran)

        # The same contract on the launchd side; the PATH value carries a generation bin dir
        # that must not alone trip the scan — only the launch command does.
        plist_path = tmp_path / "ai.hermes.gateway.plist"
        plist_path.write_text("<plist>old content</plist>\n", encoding="utf-8")
        monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
        monkeypatch.setattr(gateway_cli, "launchd_plist_is_current", lambda: False)
        monkeypatch.setattr(
            gateway_cli,
            "generate_launchd_plist",
            lambda: (
                "<plist><key>ProgramArguments</key><array>"
                f"<string>{poisoned_exec}</string>"
                "</array>"
                "<key>EnvironmentVariables</key><dict><key>PATH</key><string>"
                "/usr/bin:/srv/hermes-home/installs/aabbcc/environments/" + ("g" * 32) + "/venv/bin"
                "</string></dict></plist>"
            ),
        )

        assert gateway_cli.refresh_launchd_plist_if_needed() is False
        assert plist_path.read_text(encoding="utf-8") == "<plist>old content</plist>\n"

        out = capsys.readouterr().out
        assert "dependency-generation tree" in out
        assert str(checkout / ".hermes" / "bin" / "hermes") in out


class TestGenerationGatePathDistinction:
    """A generation PATH entry is tooling and passes; a generation launcher never does."""

    def test_a_generation_path_alone_never_trips_the_gate(self, tmp_path, monkeypatch):
        checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        stable_launcher = str(checkout / ".hermes" / "bin" / "hermes")
        gen_bin = f"{workspace.parent / 'venv' / 'bin'}"

        plist = (
            "<plist><key>ProgramArguments</key><array>"
            f"<string>{stable_launcher}</string>"
            "</array>"
            "<key>EnvironmentVariables</key><dict><key>PATH</key><string>"
            f"{gen_bin}"
            "</string></dict></plist>"
        )
        assert refuse_generation_launcher_write(plist, "launchd plist") is False

        unit = (f'[Service]\nEnvironment="PATH={gen_bin}"\n'
                f'ExecStart="{stable_launcher}" "gateway" "run"\n')
        assert refuse_generation_launcher_write(unit, "systemd unit") is False

    def test_the_generation_launcher_alone_trips_the_gate(self, tmp_path, monkeypatch):
        _checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        assert refuse_generation_launcher_write(_poisoned_plist(workspace), "launchd plist") is True
        assert refuse_generation_launcher_write(_poisoned_unit(workspace), "systemd unit") is True


class TestOwnershipVouching:
    """Only the path-hashed install state may vouch a generation for its checkout."""

    def test_a_state_dir_off_the_checkout_hash_cannot_vouch(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        monkeypatch.setenv("HERMES_HOME", str(home))
        checkout = tmp_path / "checkout"
        (checkout / "pm").mkdir(parents=True)
        (checkout / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
        # A hand-moved state dir under installs/: the stamp names this checkout, but the
        # dir is not the one the checkout's path hash selects — it must not vouch.
        state = home / "installs" / "handmoved"
        workspace = state / "environments" / ("g" * 32) / "workspace"
        (workspace / "pm").mkdir(parents=True)
        (state / "inputs").mkdir(parents=True)
        (state / "inputs" / ".project-root").write_text(str(checkout), encoding="utf-8")

        assert owning_install_root(workspace) is None


class TestRepairHeal:
    """``pm repair`` rewrites only this checkout's poisoned definitions, honestly reported."""

    def test_heal_rewrites_this_checkouts_poisoned_unit(self, tmp_path, monkeypatch, capsys):
        checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        unit_path = tmp_path / "hermes-gateway.service"
        unit_path.write_text(_poisoned_unit(workspace), encoding="utf-8")
        monkeypatch.setattr(pm_cli, "repo_root", lambda: str(checkout))
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)

        def fake_refresh(system=False):
            unit_path.write_text('[Service]\nExecStart="/usr/bin/hermes" "gateway" "run"\n',
                                 encoding="utf-8")
            return True

        monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed", fake_refresh)

        pm_cli._heal_generation_launcher_service_units()

        out = capsys.readouterr().out
        assert "✓ Rewrote the gateway" in out
        assert "dependency-generation" not in unit_path.read_text(encoding="utf-8")

    def test_a_failed_readback_is_reported_unverified_not_successful(
        self, tmp_path, monkeypatch, capsys
    ):
        checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        unit_path = tmp_path / "hermes-gateway.service"
        unit_path.write_text(_poisoned_unit(workspace), encoding="utf-8")
        monkeypatch.setattr(pm_cli, "repo_root", lambda: str(checkout))
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)

        def failing_refresh(system=False):
            unit_path.unlink()  # the rewrite "succeeded" but the result cannot be read back
            return True

        monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed", failing_refresh)

        pm_cli._heal_generation_launcher_service_units()

        captured = capsys.readouterr()
        assert "✓ Rewrote" not in captured.out
        assert "could not verify" in captured.err

    def test_another_checkouts_generation_is_left_for_that_checkout(
        self, tmp_path, monkeypatch, capsys
    ):
        checkout_a, _ = _workspace_rooted_install(tmp_path, monkeypatch, name="checkout-a")
        _b, workspace_b = _workspace_rooted_install(tmp_path, monkeypatch, name="checkout-b")
        unit_path = tmp_path / "hermes-gateway.service"
        unit_path.write_text(_poisoned_unit(workspace_b), encoding="utf-8")
        monkeypatch.setattr(pm_cli, "repo_root", lambda: str(checkout_a))
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
        rewrites = []
        monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed",
                            lambda system=False: rewrites.append(system) or True)

        pm_cli._heal_generation_launcher_service_units()

        assert unit_path.read_text(encoding="utf-8") == _poisoned_unit(workspace_b)
        assert rewrites == []  # never even attempts the rewrite for a foreign generation
        assert "left for that checkout's" in capsys.readouterr().out

    def test_an_unloaded_launchd_job_is_rewritten_without_being_started(
        self, tmp_path, monkeypatch, capsys
    ):
        checkout, workspace = _workspace_rooted_install(tmp_path, monkeypatch)
        monkeypatch.setattr(pm_cli, "repo_root", lambda: str(checkout))
        missing_unit = tmp_path / "no" / "such.service"
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: missing_unit)

        plist_path = tmp_path / "ai.hermes.gateway.plist"
        plist_path.write_text(_poisoned_plist(workspace), encoding="utf-8")
        monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
        monkeypatch.setattr(gateway_cli, "get_launchd_label", lambda: "ai.hermes.gateway")
        monkeypatch.setattr(gateway_cli, "_locate_launchd_gateway_service",
                            lambda label: (None, None))  # launchd does not hold this job
        reloads = []
        monkeypatch.setattr(gateway_launchd, "refresh_launchd_plist_if_needed",
                            lambda: reloads.append(True))

        def fake_unloaded_refresh():
            plist_path.write_text(
                "<plist><key>ProgramArguments</key><array>"
                "<string>/usr/bin/hermes</string></array></plist>\n", encoding="utf-8")
            return True

        monkeypatch.setattr(gateway_launchd, "refresh_unloaded_launchd_plist",
                            fake_unloaded_refresh)

        pm_cli._heal_generation_launcher_service_units()

        out = capsys.readouterr().out
        assert reloads == [], "an unloaded job must not be bootstrapped back to life"
        assert "✓ Rewrote the gateway launchd service" in out
        assert "dependency-generation" not in plist_path.read_text(encoding="utf-8")
