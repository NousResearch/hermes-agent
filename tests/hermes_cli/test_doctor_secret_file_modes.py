"""``hermes doctor`` reports a .env or auth.json other accounts can open, without failing the run."""

from types import SimpleNamespace

import pytest

from hermes_cli import doctor

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "profiles" / "coder").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_CONTAINER", "HERMES_SKIP_CHMOD", "HERMES_MANAGED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("hermes_constants._detect_container", lambda: False)
    monkeypatch.setattr(doctor, "HERMES_HOME", home)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", tuple(
        row for row in doctor.DOCTOR_CHECKS if row[1].__name__ == "_check_secret_file_modes"))
    return home


def _write(path, mode):
    path.write_text("SOME_API_KEY=tok-TEST\n", encoding="utf-8")
    path.chmod(mode)


def test_doctor_names_each_open_secret_file_and_still_passes(home, capsys):
    opened = [home / ".env", home / "profiles" / "coder" / "auth.json"]
    private = [home / "auth.json", home / "profiles" / "coder" / ".env"]
    _write(opened[0], 0o644)
    _write(opened[1], 0o640)
    for path in private:
        _write(path, 0o600)

    status = doctor.run_doctor(SimpleNamespace(fix=True))

    out = capsys.readouterr().out
    assert [f"chmod 600 {path}" in out for path in opened] == [True, True]
    assert "0644" in out and "0640" in out
    assert not [path for path in private if f"chmod 600 {path}" in out]
    assert "tok-TEST" not in out
    assert status == 0  # an unattended health gate must not start failing over a mode
    assert opened[1].stat().st_mode & 0o777 == 0o640  # reported, never changed


@pytest.mark.parametrize("name, value", [
    ("HERMES_SKIP_CHMOD", "1"), ("HERMES_CONTAINER", "1"), ("HERMES_MANAGED", "nixos")])
def test_doctor_is_silent_where_hermes_does_not_own_the_modes(home, monkeypatch, capsys, name, value):
    monkeypatch.setenv(name, value)
    _write(home / ".env", 0o640)

    assert doctor.run_doctor(SimpleNamespace(fix=False)) == 0

    assert "chmod 600" not in capsys.readouterr().out


def test_doctor_is_silent_in_a_detected_container(home, monkeypatch, capsys):
    """Most runtimes export no HERMES_CONTAINER, and a mounted home may be shared across UIDs on purpose."""
    monkeypatch.setattr("hermes_constants._detect_container", lambda: True)
    _write(home / ".env", 0o640)

    assert doctor.run_doctor(SimpleNamespace(fix=False)) == 0

    assert "chmod 600" not in capsys.readouterr().out


def test_each_profile_home_answers_for_its_own_modes(home, capsys):
    """A NixOS-managed profile keeps its 0640 quietly; the unmanaged root beside it is still reported."""
    managed = home / "profiles" / "coder"
    (managed / ".managed").write_text("nixos\n", encoding="utf-8")
    _write(managed / ".env", 0o640)
    _write(home / ".env", 0o640)

    doctor.run_doctor(SimpleNamespace(fix=False))

    out = capsys.readouterr().out
    assert f"chmod 600 {home / '.env'}" in out
    assert f"chmod 600 {managed / '.env'}" not in out


def test_a_directory_named_like_a_secret_file_gets_no_file_mode_advice(home, capsys):
    (home / ".env").mkdir(mode=0o755)

    doctor.run_doctor(SimpleNamespace(fix=False))

    assert "chmod 600" not in capsys.readouterr().out
