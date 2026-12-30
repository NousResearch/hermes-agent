"""How the account of an installed system unit is read (``gateway_systemd_unit_text.unit_service_user``):
systemd's line rules, the fail-closed cases, and the keys Hermes itself writes. Also how the values of a
generated unit are quoted, and that every reader of an installed unit gets the same value back."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import pytest

from hermes_cli import gateway as gw
from hermes_cli import gateway_service_owner as gso
from hermes_cli import gateway_service_writes
from hermes_cli import gateway_systemd_unit_text as unit_text

pytestmark = pytest.mark.platforms("linux")  # system units are Linux-only



@pytest.mark.parametrize(("service_lines", "expected"), [
    ("User=nobody\n", (True, "nobody")),
    ("  User = nobody\n", (True, "nobody")),
    ("User\t=nobody\n", (True, "nobody")),
    ("User=other\nUser=nobody\n", (True, "nobody")),
    ("User=nobody\nUser=\n", (True, None)),
    ("# User=nobody\n; User=nobody\n", (True, None)),
    ("Environment=A=1 \\\n  B=2\nUser=nobody\n", (True, "nobody")),
    ("", (True, None)),
    ("user=nobody\n", (False, "nobody")),
    ("User nobody\n", (False, None)),
    ('User="nobody"\n', (False, "nobody")),
    ("User=%i\n", (False, "%i")),
], ids=["canonical", "spaced-key-and-equals", "tab", "last-wins", "empty-resets", "comments", "continuation",
        "absent", "other-case", "no-equals", "quoted", "specifier"])
def test_unit_service_user_reads_the_service_section_as_systemd_does(tmp_path, service_lines, expected):
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Unit]\nUser=unit-section-ignored\n[Service]\n" + service_lines
                    + "[Install]\nUser=install-section-ignored\n", encoding="utf-8")

    assert unit_text.unit_service_user(unit) == expected
    assert unit_text.installed_unit_account(unit) == (expected[1] or "root" if expected[0] else None)
    # every other reader of the installed User= (linger, display, unit home) gets no account when unknown
    assert gw._read_systemd_user_from_unit(unit) == (expected[1] if expected[0] else None)


def test_an_unreadable_unit_has_no_known_account(tmp_path, monkeypatch):
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\nUser=nobody\n", encoding="utf-8")
    real_read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError(13, "denied"))
                        if self == unit else real_read(self, *a, **k))

    assert unit_text.unit_service_user(unit) == (False, None)
    assert unit_text.installed_unit_account(unit) is None


@pytest.mark.parametrize("spelling", ["User=nobody", "  User = nobody"], ids=["canonical", "spaced"])
def test_status_compares_the_installed_unit_for_the_account_its_user_line_names(tmp_path, monkeypatch, spelling):
    """A valid systemd spelling of ``User=`` is that account, not an absent ``User=`` (root)."""
    unit = tmp_path / "parsed.service"
    unit.write_text("[Service]\n" + spelling + "\nExecStart=/usr/bin/true\n", encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda **k: unit)
    monkeypatch.setattr(gw, "_sync_hermes_home_from_systemd_unit", lambda **k: None)
    monkeypatch.setenv("SUDO_USER", "nobody")
    chosen = []
    monkeypatch.setattr(gw, "generate_systemd_unit",
                        lambda system, run_as_user: chosen.append(run_as_user) or unit.read_text())

    assert gw.systemd_unit_is_current(system=True)
    assert chosen == ["nobody"]



@pytest.mark.parametrize(("service_lines", "expected"), [
    ("# a note ending in a backslash \\\nUser=nobody\n", (True, "nobody")),
    ("; a note ending in a backslash \\\nUser=nobody\n", (True, "nobody")),
    ("  # indented note \\\n# second note\nUser=nobody\n", (True, "nobody")),
    ("Environment=A=1 \\\nUser=nobody\n", (False, None)),
    ("Environment=A=1 \\\n# inside the continuation\n  B=2\nUser=nobody\n", (True, "nobody")),
    ("User=nobody \\\n  # inside\nExecStart=/usr/bin/true\n", (False, None)),
    ("User=nobody\nnot an assignment\n", (False, None)),
    ("U ser=nobody\n", (False, "nobody")),
], ids=["hash-comment-backslash", "semicolon-comment-backslash", "comment-runs", "continued-assignment",
        "comment-inside-continuation", "continued-user-value", "line-without-equals", "split-key"])
def test_unit_lines_follow_systemds_comment_and_continuation_order(tmp_path, service_lines, expected):
    """Cross-checked with ``systemd-analyze verify`` (systemd 262) using an invalid name in place of
    nobody: it parsed User= in rows 1, 2, 3 and 5, absorbed it into Environment= in row 4, and read
    the continued value of row 6 as ``nobody  ExecStart=...``."""
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\n" + service_lines + "ExecStart=/usr/bin/true\n", encoding="utf-8")

    readable, user = unit_text.unit_service_user(unit)

    assert readable == expected[0]
    if readable:
        assert user == expected[1]
        assert unit_text.installed_unit_account(unit) == (expected[1] or "root")
    else:
        assert unit_text.installed_unit_account(unit) is None


@pytest.mark.parametrize(("environment_end", "expected"), [
    ("", (True, "nobody")),
    ("\\\\", (True, "nobody")),
    ("\\ ", (True, "nobody")),
    ("\\\t", (True, "nobody")),
    ("\\\\\\", (False, None)),
    ("\\", (False, None)),
], ids=["control", "escaped-backslash", "backslash-space", "backslash-tab", "odd-backslashes", "backslash"])
def test_only_an_odd_final_backslash_continues_and_a_continuation_never_yields_root(tmp_path, environment_end, expected):
    """``systemd-analyze verify`` (systemd 262, an invalid name in place of nobody) parsed the following
    ``User=`` after ``\\\\``, ``\\ `` and ``\\<tab>`` and swallowed it into Environment= after one or three
    backslashes. A swallowed ``User=`` leaves no account read, and a continuation could hide one: unknown."""
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text(f"[Service]\nEnvironment=A=1 {environment_end}\nUser=nobody\nExecStart=/usr/bin/true\n",
                    encoding="utf-8")

    assert unit_text.unit_service_user(unit) == expected
    assert unit_text.installed_unit_account(unit) == (expected[1] if expected[0] else None)


@pytest.mark.parametrize("service_lines", [
    "Environment=A=1 \\\n  B=2\n",
    "Environment=A=1 \\ \n",
    "Environment=A=1 \\\\\n",
], ids=["continued", "backslash-space", "escaped-backslash"])
def test_a_service_section_with_a_backslash_ended_line_and_no_user_is_not_roots(tmp_path, service_lines):
    """No ``User=`` is root only in a cleanly parsed ``[Service]``; one with any line ending in a backslash
    is unknown, so a disagreement with systemd's continuation rules can never select root."""
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Unit]\nDescription=x \\\n  y\n[Service]\n" + service_lines + "ExecStart=/usr/bin/true\n",
                    encoding="utf-8")

    assert unit_text.unit_service_user(unit) == (False, None)
    assert unit_text.installed_unit_account(unit) is None


def test_a_continuation_outside_the_service_section_keeps_the_root_default(tmp_path):
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Unit]\nDescription=x \\\n  y\n[Service]\nExecStart=/usr/bin/true\n", encoding="utf-8")

    assert unit_text.installed_unit_account(unit) == "root"



@pytest.mark.parametrize("text", [
    "[Service]\nExecStart=/usr/bin/true\nEnvironment=A=1 \\",
    "[Service]\nUser=nobody \\\n\nExecStart=/usr/bin/true\n",
    "[Service]\nExecStart=/usr/bin/true\nUser=nobody\\",
], ids=["dangling-continuation", "continued-user-line", "dangling-user-line"])
def test_a_continued_or_dangling_service_line_leaves_the_account_unknown(tmp_path, text):
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text(text, encoding="utf-8")

    assert unit_text.installed_unit_account(unit) is None


@pytest.mark.parametrize(("service_lines", "expected"), [
    ("DynamicUser=yes\n", None),
    ("DynamicUser=true\n", None),
    ("DynamicUser=1\n", None),
    ("DynamicUser=ON\n", None),
    ("DynamicUser=maybe\n", None),
    ("DynamicUser=\n", None),
    ("dynamicuser=no\n", None),
    ("DynamicUser=yes\nUser=nobody\n", None),
    ("DynamicUser=yes\nDynamicUser=no\n", "root"),
    ("DynamicUser=no\n", "root"),
    ("DynamicUser=Off\nUser=nobody\n", "nobody"),
], ids=["yes", "true", "1", "on", "unparseable", "empty", "other-case-key", "yes-with-user", "last-wins-no",
        "no", "off-with-user"])
def test_a_dynamic_user_is_not_a_static_account(tmp_path, service_lines, expected):
    """``DynamicUser=`` other than a clean false: systemd 262's ``systemd-analyze verify`` reports
    ``User: <unit name>`` (or the ``User=`` name) with ``DynamicUser: yes``. That account is allocated at
    start, or a static one of that name is used if it exists then, so neither root nor the named
    account is known to be the one the service runs as: unknown, never regenerated as static."""
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\n" + service_lines + "ExecStart=/usr/bin/true\n", encoding="utf-8")

    assert unit_text.installed_unit_account(unit) == expected
    if expected is None:
        assert unit_text.unit_service_user(unit) == (False, None)


def _generated_root_unit(tmp_path, monkeypatch, extra: str = "") -> Path:
    """A system unit from the current generator, with ``User=``/``Group=`` removed (systemd: root)."""
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: ("svc", "svc", str(tmp_path), 4242))
    monkeypatch.setattr(gw, "_systemd_watchdog_seconds", lambda home, uid: 30)
    text = gw.generate_systemd_unit(system=True, run_as_user="svc")
    text = text.replace("User=svc\nGroup=svc\n", "").replace("[Service]\n", "[Service]\n" + extra)
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text(text, encoding="utf-8")
    return unit


# The last f98b5d00a49-era template (RestartMaxDelaySec=/RestartSteps=, no ExecStop=), without User=/Group=.
_OLD_GENERATED_ROOT_UNIT = """[Unit]
Description=Hermes Agent Gateway - Messaging Platform Integration
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=/opt/venv/bin/python -m hermes_cli.main gateway run --replace
WorkingDirectory=/root/.hermes
Environment="HOME=/root"
Environment="USER=root"
Environment="LOGNAME=root"
Environment="PATH=/usr/bin:/bin"
Environment="VIRTUAL_ENV=/opt/venv"
Environment="HERMES_HOME=/root/.hermes"
Restart=always
RestartSec=60
RestartMaxDelaySec=300
RestartSteps=5
RestartForceExitStatus=75
KillMode=mixed
KillSignal=SIGTERM
ExecReload=/bin/kill -USR1 $MAINPID
TimeoutStopSec=60
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""


def test_units_hermes_generates_without_user_keep_the_root_default(tmp_path, monkeypatch):
    """Upgrades keep working: a current generated unit (watchdog, bundled environment) and an old one
    (RestartMaxDelaySec=/RestartSteps=) carry only keys Hermes writes, so no ``User=`` is still root."""
    assert unit_text.installed_unit_account(_generated_root_unit(tmp_path, monkeypatch)) == "root"
    old = tmp_path / "old.service"
    old.write_text(_OLD_GENERATED_ROOT_UNIT, encoding="utf-8")
    assert unit_text.installed_unit_account(old) == "root"
    assert unit_text.installed_unit_account(_generated_root_unit(tmp_path, monkeypatch, "DynamicUser=no\nPrivateUsers=off\n")) == "root"


@pytest.mark.parametrize("extra", ["PrivateUsers=managed\n", "PrivateUsers=yes\n", "PrivateUsers=self\n",
                                   "PrivateUsers=identity\n", "PrivateUsers=\n", "ProtectSystem=strict\n",
                                   "SupplementaryGroups=wheel\n"],
                         ids=["private-managed", "private-yes", "private-self", "private-identity", "private-empty",
                              "hand-added-protect-system", "hand-added-groups"])
def test_a_unit_without_user_carrying_keys_hermes_does_not_write_is_unknown(tmp_path, monkeypatch, extra):
    """systemd.exec(5): ``PrivateUsers=managed`` maps the unit's uid 0 to an allocated non-root host uid;
    any key Hermes does not generate may change the identity in ways not modelled here: unknown."""
    unit = _generated_root_unit(tmp_path, monkeypatch, extra)

    assert unit_text.unit_service_user(unit) == (False, None)
    assert unit_text.installed_unit_account(unit) is None


def test_a_static_user_is_kept_whatever_else_the_unit_carries(tmp_path):
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\nUser=nobody\nPrivateUsers=managed\nProtectSystem=strict\nExecStart=/usr/bin/true\n",
                    encoding="utf-8")

    assert unit_text.installed_unit_account(unit) == "nobody"


def test_a_default_named_unit_that_is_not_the_selected_one_gets_no_repair_command(tmp_path, monkeypatch, capsys):
    """The exact unit path is checked before either repair form: a ``hermes-gateway.service`` elsewhere
    than the one this process selects would be another unit after ``sudo``, so no command is printed."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom home"))
    monkeypatch.setattr(gw, "_SYSTEM_UNIT_DIR", tmp_path / "selected")
    other = tmp_path / "elsewhere" / "hermes-gateway.service"
    other.parent.mkdir()
    other.write_text('[Service]\nUser="daemon"\n', encoding="utf-8")
    assert gw.get_systemd_unit_path(system=True) != other

    assert gateway_service_writes.refuse_unknown_unit_account(other)

    out = capsys.readouterr().out
    assert "sudo" not in out and "Select this unit's original home" in out


def test_repair_command_selects_the_refused_unit_after_sudo_clears_home(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "custom home"
    monkeypatch.setenv("HERMES_HOME", str(selected))
    monkeypatch.setattr(gw, "_SYSTEM_UNIT_DIR", tmp_path)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text('[Service]\nUser="daemon"\n', encoding="utf-8")
    assert gateway_service_writes.refuse_unknown_unit_account(unit)
    command = shlex.split(capsys.readouterr().out.split("\n  sudo ", 1)[1])

    monkeypatch.delenv("HERMES_HOME")  # default sudo environment, before applying any explicit assignment
    if command[0] == "env":
        key, value = command[1].split("=", 1)
        monkeypatch.setenv(key, value)
        command = command[2:]
    assert command == ["hermes", "gateway", "install", "--system", "--force", "--run-as-user", "daemon"]
    assert gw.get_systemd_unit_path(system=True) == unit


def _nss(monkeypatch, tmp_path, forward_uid: int) -> None:
    """NSS whose reverse lookup of uid 31415 gives ``shared-name``, whose forward lookup gives *forward_uid*."""
    import os
    import pwd

    by_uid, by_name = pwd.getpwuid, pwd.getpwnam

    def entry(name, uid):
        return pwd.struct_passwd((name, "x", uid, os.getgid(), "", str(tmp_path), "/bin/false"))

    monkeypatch.setattr(pwd, "getpwuid", lambda uid: entry("shared-name", uid) if uid == 31415 else by_uid(uid))
    monkeypatch.setattr(pwd, "getpwnam", lambda name: entry(name, forward_uid) if name == "shared-name" else by_name(name))


@pytest.mark.parametrize("forward_uid", [31415, 27182], ids=["consistent", "reverse-name-is-another-uid"])
def test_a_numeric_user_line_stays_that_uid(tmp_path, monkeypatch, forward_uid):
    """systemd runs ``User=31415`` as uid 31415. Its identity, comparison, regeneration and the migration
    guard keep that uid, never the uid of the name NSS gives it."""
    from types import SimpleNamespace as NS

    from hermes_cli import gateway_migrate_guards as guards

    _nss(monkeypatch, tmp_path, forward_uid)
    monkeypatch.setattr(gw, "_systemd_watchdog_seconds", lambda home, uid: 30)
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text(gw.generate_systemd_unit(system=True, run_as_user="31415"), encoding="utf-8")

    assert "User=31415\n" in unit.read_text(encoding="utf-8")
    assert unit_text.resolved_unit_account(unit) == ("31415", 31415)
    assert gw._system_service_identity("31415")[::3] == ("31415", 31415)
    assert guards._system_unit_uid(unit) == 31415
    plan = NS(default=NS(uid=27182, has_system_unit=True))
    assert guards._guard_unix_user(plan, NS(name="secondary", uid=guards._system_unit_uid(unit), has_system_unit=True))
    plan.default.uid = 31415
    assert guards._guard_unix_user(plan, NS(name="secondary", uid=guards._system_unit_uid(unit), has_system_unit=True)) is None
    # Refresh compares it as uid 31415 too: the unit it generated is current and stays byte-identical.
    before = unit.read_bytes()
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gw, "_sync_hermes_home_from_systemd_unit", lambda **k: None)
    monkeypatch.setattr(gso, "unit_belongs_to_caller", lambda *a, **k: True)
    monkeypatch.setattr(gw, "_retire_hermes_replace_dropin", lambda **k: False)
    import pwd
    lookups = []
    by_uid = pwd.getpwuid
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: lookups.append(uid) or by_uid(uid))
    with gso.service_operation():
        assert gw.refresh_systemd_unit_if_needed(system=True) is False
    assert unit.read_bytes() == before
    assert lookups == [31415]  # one lookup feeds the comparison and anything the refresh generates


@pytest.mark.parametrize("mapped", [True, False], ids=["uid-with-entry", "uid-without-entry"])
def test_migration_preflight_reads_a_recorded_numeric_user_as_a_uid(tmp_path, monkeypatch, mapped):
    """The recorded ``User=31415`` exists when uid 31415 has an entry; the digits are never a name."""
    from types import SimpleNamespace as NS

    from hermes_cli import gateway_migrate

    if mapped:
        _nss(monkeypatch, tmp_path, forward_uid=27182)
    monkeypatch.setattr(gw, "_require_root_for_system_service", lambda action: None)
    (tmp_path / "config.yaml").write_text("model: {default: x}\n", encoding="utf-8")
    plan = NS(default_home=tmp_path, default=NS(service=None), standalone_secondaries=[])

    verdict = gateway_migrate._preflight_apply(plan, ("systemd", True), "31415")

    assert verdict == (None if mapped else "default: the recorded service user '31415' does not exist on this host")


def test_the_installed_unit_uid_needs_no_group_entry(tmp_path, monkeypatch):
    """The owner's installed-unit uid (the config-read decision) comes from the passwd entry alone: a
    primary gid with no group entry does not raise."""
    import grp
    import pwd

    by_name, by_gid = pwd.getpwnam, grp.getgrgid
    monkeypatch.setattr(pwd, "getpwnam", lambda n: pwd.struct_passwd(
        (n, "x", 31415, 31415, "", str(tmp_path), "/bin/false")) if n == "grpless-svc" else by_name(n))
    monkeypatch.setattr(grp, "getgrgid", lambda g: (_ for _ in ()).throw(KeyError(g)) if g == 31415 else by_gid(g))
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\nUser=grpless-svc\n", encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)

    assert gso._installed_unit_uid() == 31415


def _service_home_unit(monkeypatch, home: Path, node_dir_names: list[str]) -> str:
    """The system unit for *home*, whose store records (and holds) the named Node directories."""
    import getpass

    store = home / "tools"
    for name in node_dir_names:
        (store / name).mkdir(parents=True, exist_ok=True)
    (store / "facts.json").write_text(json.dumps({"schema": 1, "packages": {"node": {
        "entry": "node", "version": "22.0.0", "env": {"PATH": [f"{{{{store}}}}/{name}" for name in node_dir_names]},
    }}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setattr(gw, "_system_service_identity",
                        lambda run_as_user=None: (getpass.getuser(), "svc", str(home.parent), os.getuid()))
    monkeypatch.setattr(gw, "_systemd_watchdog_seconds", lambda home, uid: 30)
    return gw.generate_systemd_unit(system=True, run_as_user=getpass.getuser())


def test_search_dirs_a_unit_line_cannot_hold_are_left_out(tmp_path, monkeypatch):
    """A search dir that no unit line can hold is left out; every other line and entry stays as it was."""
    home = tmp_path / "svc" / ".hermes"
    ordinary = _service_home_unit(monkeypatch, home, ["node-22"])
    special = _service_home_unit(monkeypatch, home, ['node"\nNice=5\nEnvironment="A=1', "node-22"])

    assert f'Environment="PATH={home}/tools/node-22:' in ordinary
    assert special == ordinary


def test_values_with_special_characters_read_back_unchanged(tmp_path, monkeypatch):
    from gateway.control_socket import _system_unit_runs_home_as
    from hermes_cli.bundle_migration.services import _parse_systemd_hermes_home
    from hermes_cli.gateway_migrate_backends_host import unit_text_environment

    home = tmp_path / 'my 100% "q" b\\ck %h' / ".hermes"
    node_dir = 'node 5%% "x" \\'
    unit = tmp_path / "units" / "hermes-gateway.service"
    unit.parent.mkdir()
    text = _service_home_unit(monkeypatch, home, [node_dir])
    unit.write_text(text, encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gw, "_SYSTEM_UNIT_DIR", unit.parent)

    assert gw._hermes_home_pinned_by_unit(unit) == str(home)
    assert gw._unit_environment_value(unit, "HOME") == str(home.parent)
    assert gw._unit_environment_value(unit, "PATH").startswith(f"{home}/tools/{node_dir}:")
    environment, problem = unit_text_environment(text)
    assert problem is None
    assert environment["HERMES_HOME"] == str(home)
    assert environment["PATH"] == gw._unit_environment_value(unit, "PATH")
    assert _parse_systemd_hermes_home(text) == home
    assert gso.service_definition_homes(text) == [str(home)]
    assert _system_unit_runs_home_as(home, os.getuid())
    assert unit_text.unit_service_user(unit)[0]
    # WorkingDirectory= takes the rest of its line without unquoting: only the percent sign is doubled.
    assert f"WorkingDirectory={str(home).replace('%', '%%')}\n" in text
    assert gw.systemd_unit_is_current(system=True)


@pytest.mark.parametrize("ending", ["\\", "\\\\"], ids=["one", "two"])
def test_a_working_directory_ending_in_a_backslash_ends_its_line(tmp_path, monkeypatch, ending):
    """A backslash at the end of a line continues it, so the next setting would become part of the path."""
    home = tmp_path / "svc" / f"hermes{ending}"
    unit = tmp_path / "units" / "hermes-gateway.service"
    unit.parent.mkdir()
    text = _service_home_unit(monkeypatch, home, ["node-22"])
    unit.write_text(text, encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)

    lines = [line for line, _ in unit_text._unit_lines(text)]
    directory = next(line for line in lines if line.startswith("WorkingDirectory="))
    assert directory == f"WorkingDirectory={home}/"
    assert Path(directory.partition("=")[2]).samefile(home)
    assert lines[lines.index(directory) + 1] == f'Environment="HOME={home.parent}"'
    assert unit_text.unit_service_user(unit)[0]
    assert gw._hermes_home_pinned_by_unit(unit) == str(home)
    assert gw.systemd_unit_is_current(system=True)


def test_a_home_no_unit_line_can_hold_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="line break"):
        _service_home_unit(monkeypatch, tmp_path / "two\nlines" / ".hermes", ["node-22"])


def test_ordinary_values_are_written_as_before():
    """Installed units are compared as text, so an ordinary unit must keep every byte."""
    text = unit_text.render_systemd_unit(unit_text.UnitText(
        "Gateway", unit_text.SystemIdentity("svc", "staff", "/home/svc", 1001), 0, '"/x/hermes" "gateway" "run"',
        "/home/svc/my .hermes", "", "/home/svc/.local/bin:/mnt/c/Program Files/x:/usr/bin", "/home/svc/my .hermes",
        "", 75, 78, '"/x/stop"', '"/x/post"', 90))

    assert text.split("[Service]\n", 1)[1].split("Restart=always", 1)[0] == (
        'Type=simple\nUser=svc\nGroup=staff\nExecStart="/x/hermes" "gateway" "run"\n'
        'WorkingDirectory=/home/svc/my .hermes\n'
        'Environment="HOME=/home/svc"\nEnvironment="USER=svc"\nEnvironment="LOGNAME=svc"\n'
        'Environment="PATH=/home/svc/.local/bin:/mnt/c/Program Files/x:/usr/bin"\n\n'
        'Environment="HERMES_HOME=/home/svc/my .hermes"\nEnvironment="HERMES_SUPERVISED_CHILD=1"\n')
