"""`hermes doctor` names every `hermes` on PATH and warns when the first one is another install."""

from argparse import Namespace

import pytest

from hermes_cli import doctor, doctor_path_installs
from hermes_platform.resolver import LookupContext, locate_all_commands
from pm import environments


def _command(bin_dir, install_dir, version="Hermes Agent v9.9.9 (2026.1.1)", code=0):
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "hermes"
    script.write_text(
        f"#!/bin/sh\necho '{version}'\necho 'Install directory: {install_dir}'\nexit {code}\n", encoding="utf-8"
    )
    script.chmod(0o755)
    return script


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("other_first", [True, False])
def test_first_hermes_on_path_must_be_this_install(tmp_path, monkeypatch, capsys, other_first):
    ours, other = tmp_path / "ours", tmp_path / "old-pip"
    ours.mkdir(), other.mkdir()
    mine = _command(tmp_path / "bin-ours", ours, "Hermes Agent v1.0.0 (2026.11.1)")
    stale = _command(tmp_path / "bin-old", other, "Hermes Agent v0.3.0 (2025.1.1)")
    alias = tmp_path / "bin-alias"
    alias.mkdir()
    (alias / "hermes").symlink_to(mine)  # same target twice is one command
    order = [stale.parent, mine.parent, alias] if other_first else [mine.parent, alias, stale.parent]
    # What startup does to a managed install: its own commands first on PATH, PYTHONPATH on this checkout.
    monkeypatch.setattr(environments, "_inherited_path", ":".join(map(str, order)))
    monkeypatch.setenv("PATH", f"{mine.parent}:{environments.inherited_path()}")
    monkeypatch.setenv("PYTHONPATH", str(ours))
    stale.write_text(f"#!/bin/sh\necho 'Hermes Agent v0.3.0 (2025.1.1)'\necho \"Project: ${{PYTHONPATH:-{other}}}\"\n",
                     encoding="utf-8")
    monkeypatch.setattr(doctor, "PROJECT_ROOT", ours)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", (("Hermes Commands on PATH", doctor_path_installs._check_path_installs),))

    code = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert str(stale) in out and str(mine) in out
    assert ("v0.3.0" in out) is other_first and ("v1.0.0" in out) is not other_first
    assert str(alias / "hermes") not in out
    assert ("runs first on PATH, but is not this install" in out) is other_first
    assert code == int(other_first)


@pytest.mark.platforms("posix")
def test_broken_first_command_is_reported_and_shadowed_copy_is_not_run(tmp_path, monkeypatch, capsys):
    ours, marker = tmp_path / "ours", tmp_path / "planted-ran"
    ours.mkdir()
    broken = _command(tmp_path / "bin-broken", "", "", code=1)
    shared = tmp_path / "shared-bin"  # the shell never runs this one, so neither does doctor
    shared.mkdir()
    (shared / "hermes").write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    (shared / "hermes").chmod(0o755)
    monkeypatch.chdir(broken.parent)
    monkeypatch.setattr(environments, "_inherited_path", None)
    monkeypatch.setenv("PATH", f":{shared}")  # empty entry = cwd: run as an absolute path, never re-looked-up
    monkeypatch.setattr(doctor, "PROJECT_ROOT", ours)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_path_installs._check_path_installs),))

    assert doctor.run_doctor(Namespace(fix=False)) == 1
    out = capsys.readouterr().out
    assert f"{broken}  (--version failed: exit code 1)" in out
    assert f"shadowed): {shared / 'hermes'}" in out and not marker.exists()
    assert locate_all_commands("hermes", LookupContext(path="")) == ()  # disabled lookup finds nothing, not cwd


@pytest.mark.platforms("posix")
def test_first_command_slower_than_desktop_probe_is_flagged_not_failed(tmp_path, monkeypatch, capsys):
    ours = tmp_path / "ours"
    ours.mkdir()
    mine = _command(tmp_path / "bin-ours", ours)
    monkeypatch.setattr(environments, "_inherited_path", str(mine.parent))
    monkeypatch.setattr(doctor, "PROJECT_ROOT", ours)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_path_installs._check_path_installs),))
    monkeypatch.setattr(doctor_path_installs, "_DESKTOP_PROBE_TIMEOUT_S", 0.0)  # every answer is "too slow"

    assert doctor.run_doctor(Namespace(fix=False)) == 0
    assert "slower than Hermes Desktop's 0 s install probe" in capsys.readouterr().out

    # No answer at all: doctor cannot say whose command it is, so it never advises removing "the other install".
    mine.write_text("#!/bin/sh\nexec /bin/sleep 60\n", encoding="utf-8")
    monkeypatch.setattr(doctor_path_installs, "_VERSION_TIMEOUT_S", 0.5)
    assert doctor.run_doctor(Namespace(fix=False)) == 0
    out = capsys.readouterr().out
    assert "no answer to --version" in out and "not this install" not in out
