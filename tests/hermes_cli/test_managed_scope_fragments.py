"""Managed config fragments: ``<managed dir>/config.d/*.yaml`` from several administrators compose
in filename order on top of ``config.yaml``, a conflicting key names its winning file, and a broken
fragment never silently drops the policy the others pin."""
import textwrap

import pytest


@pytest.fixture
def scope(tmp_path, monkeypatch):
    from hermes_cli import config as cfg
    from hermes_cli import managed_scope

    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    (managed / "config.d").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))

    def write(rel, text):
        (managed / rel).write_text(textwrap.dedent(text), encoding="utf-8")
        managed_scope.invalidate_managed_cache()

    yield home, managed, write
    cfg._LOAD_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()


def test_two_administrators_compose_and_the_later_fragment_wins(scope):
    from hermes_cli import managed_scope
    from hermes_cli.config import load_config
    from hermes_cli.config_store import managed_key_refusal

    home, managed, write = scope
    (home / "config.yaml").write_text("model:\n  provider: user-choice\n", encoding="utf-8")
    write("config.yaml", "display:\n  skin: base\n")
    write("config.d/10-security.yaml", "security:\n  redact_secrets: true\nmodel:\n  provider: nous\n")
    write("config.d/20-it.yaml", "model:\n  provider: openrouter\n")

    merged = load_config()
    assert merged["model"]["provider"] == "openrouter"
    assert merged["security"]["redact_secrets"] is True
    assert merged["display"]["skin"] == "base"

    security, it = managed / "config.d" / "10-security.yaml", managed / "config.d" / "20-it.yaml"
    report = managed_scope.managed_config_report()
    assert report.origins["model.provider"] == it
    assert report.origins["security.redact_secrets"] == security
    assert report.conflicts == [("model.provider", it, (security,))]
    assert "20-it.yaml" in managed_key_refusal("model.provider")

    # Editing one fragment reaches the merged config without a restart-only cache.
    write("config.d/20-it.yaml", "model:\n  provider: anthropic\n")
    assert load_config()["model"]["provider"] == "anthropic"


def test_malformed_fragment_fails_closed_for_strict_reads_and_keeps_the_others(scope, capsys):
    from hermes_cli import managed_scope
    from hermes_cli.doctor_config import managed_scope_check

    _home, managed, write = scope
    write("config.d/10-security.yaml", "security:\n  redact_secrets: true\n")
    write("config.d/15-broken.yaml", "model: [unclosed\n")
    write("config.d/20-it.yaml", "display:\n  skin: mono\n")

    with pytest.raises(Exception):
        managed_scope.load_managed_config(strict=True)
    relaxed = managed_scope.load_managed_config()
    assert relaxed["security"]["redact_secrets"] is True
    assert relaxed["display"]["skin"] == "mono"
    assert [p for p, _ in managed_scope.managed_config_report().problems] == [managed / "config.d" / "15-broken.yaml"]

    managed_scope_check()
    out = capsys.readouterr().out
    assert "15-broken.yaml" in out and "NOT applied" in out
