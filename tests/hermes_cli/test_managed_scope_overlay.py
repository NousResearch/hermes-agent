"""apply_managed_overlay() — the shared helper used by every standalone loader."""
import textwrap

import pytest


@pytest.fixture
def managed(tmp_path, monkeypatch):
    md = tmp_path / "managed"
    md.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(md))
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()
    return md


def _write(md, body):
    (md / "config.yaml").write_text(textwrap.dedent(body), encoding="utf-8")
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()


def test_overlay_noop_without_scope(tmp_path, monkeypatch):
    from hermes_cli import managed_scope

    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "nope"))
    managed_scope.invalidate_managed_cache()
    src = {"display": {"skin": "user"}}
    assert managed_scope.apply_managed_overlay(src) == {"display": {"skin": "user"}}


def test_overlay_preserves_user_siblings(managed):
    from hermes_cli import managed_scope

    _write(managed, "display:\n  skin: charizard\n")
    out = managed_scope.apply_managed_overlay(
        {"display": {"skin": "user", "show_reasoning": True}}
    )
    assert out["display"]["skin"] == "charizard"
    assert out["display"]["show_reasoning"] is True




def test_managed_section_matches_the_overlay_section(managed, monkeypatch):
    """The terminal policy reads one managed section without building the whole overlay; it must
    answer what the overlay would, ``${VAR}`` expansion included, and None where the overlay has
    no such section."""
    from hermes_cli import managed_scope

    monkeypatch.setenv("MANAGED_SSH_HOST", "bastion.internal")
    _write(managed, """\
        model: vendor/model-x
        provider: openrouter
        terminal:
          backend: ssh
          ssh_host: ${MANAGED_SSH_HOST}
          docker_env: {A: "1"}
        """)
    overlay = managed_scope.apply_managed_overlay({})
    assert managed_scope.managed_section("terminal") == overlay["terminal"]
    assert managed_scope.managed_section("terminal")["ssh_host"] == "bastion.internal"
    assert managed_scope.managed_section("display") is None
    assert managed_scope.pinned_terminal_backend() == "ssh"


def test_managed_section_is_none_without_a_scope(tmp_path, monkeypatch):
    from hermes_cli import managed_scope

    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "nope"))
    managed_scope.invalidate_managed_cache()
    assert managed_scope.managed_section("terminal") is None
    assert managed_scope.pinned_terminal_backend() is None
