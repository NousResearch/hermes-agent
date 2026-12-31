"""Tests for ``hermes migrate xai`` — apply path with ruamel round-trip."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hermes_cli.xai_retirement import (
    RetirementIssue,
    apply_migration,
    find_retired_xai_refs,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def trap_config(tmp_path: Path) -> Path:
    """A config.yaml with retired models AND comments to verify round-trip."""
    p = tmp_path / "config.yaml"
    p.write_text(
        "# Hermes config (sample)\n"
        "model:\n"
        "  provider: xai             # the main model\n"
        "  default: grok-4-1-fast-non-reasoning  # retiring May 15\n"
        "  temperature: 0.5\n"
        "auxiliary:\n"
        "  vision:\n"
        "    provider: xai\n"
        "    model: grok-4-fast-reasoning  # retiring\n"
        "  compression:\n"
        "    provider: openai         # not affected\n"
        "    model: gpt-4o-mini\n"
        "delegation:\n"
        "  model: grok-code-fast-1    # retiring\n"
        "plugins:\n"
        "  image_gen:\n"
        "    xai:\n"
        "      model: grok-imagine-image-pro  # retiring\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def clean_config(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(
        "model:\n"
        "  provider: xai\n"
        "  default: grok-4.3\n",
        encoding="utf-8",
    )
    return p


def _parse(path: Path) -> dict:
    """Load with ruamel for assertion convenience."""
    from ruamel.yaml import YAML
    yaml = YAML(typ="rt")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.load(fh)


# ---------------------------------------------------------------------------
# Dry-run / no-op
# ---------------------------------------------------------------------------

class TestNoOpPaths:
    def test_clean_config_returns_unchanged_result(self, clean_config: Path):
        issues = find_retired_xai_refs(_parse(clean_config))
        assert issues == []
        result = apply_migration(clean_config, issues)
        assert result.config_changed is False
        assert result.backup_path is None
        # File untouched
        assert "grok-4.3" in clean_config.read_text(encoding="utf-8")

    def test_empty_issues_list_is_noop(self, trap_config: Path):
        original = trap_config.read_text(encoding="utf-8")
        result = apply_migration(trap_config, issues=[])
        assert result.config_changed is False
        assert trap_config.read_text(encoding="utf-8") == original

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            apply_migration(tmp_path / "absent.yaml", issues=[
                RetirementIssue(
                    config_path="model.default",
                    current_model="grok-3",
                    replacement="grok-4.3",
                )
            ])


# ---------------------------------------------------------------------------
# Apply: surgical replacement
# ---------------------------------------------------------------------------

class TestApplyReplacement:
    @pytest.mark.parametrize("raw, env, model_after, raw_after, note", [
        # nested default dict: provider and the OpenRouter prefix kept, no reasoning key written
        ("model:\n  provider: openrouter\n  default: x-ai/grok-4-fast-non-reasoning\n", {},
         {"provider": "openrouter", "default": "x-ai/grok-4.3"},
         "model:\n  provider: openrouter\n  default: x-ai/grok-4.3\n", None),
        ("model: xai/grok-3\n", {}, "xai/grok-4.3", "model: xai/grok-4.3\n", None),  # root string
        ("provider: xai\nmodel: grok-3\n", {}, {"default": "grok-4.3", "provider": "xai"},
         "provider: xai\nmodel: grok-4.3\n", None),  # legacy root provider + model
        ("model:\n  provider: xai\n  model: grok-code-fast-1\n", {},  # alias rewritten in place
         {"provider": "xai", "default": "grok-4.3"}, "model:\n  provider: xai\n  model: grok-4.3\n", None),
        ("model:\n  provider: xai\n  default: ${XAI_MAIN}\n", {"XAI_MAIN": "grok-3"},  # env ref kept
         {"provider": "xai", "default": "grok-3"}, "model:\n  provider: xai\n  default: ${XAI_MAIN}\n",
         "model.default reads ${XAI_MAIN} (= grok-3): set XAI_MAIN=grok-4.3"),
        ("model:\n  provider: xai\n  default: grok-3\nagent:\n", {}, {"provider": "xai", "default": "grok-4.3"},
         "model:\n  provider: xai\n  default: grok-4.3\nagent:\n", None),  # empty agent:
        ("model:\n  default:\n    provider: xai\n    model: grok-3\n", {},  # nested default mapping
         {"provider": "xai", "default": "grok-4.3"},
         "model:\n  default:\n    provider: xai\n    model: grok-4.3\n", None),
    ])
    def test_main_model_shapes_migrate_where_they_live(self, monkeypatch, raw, env, model_after, raw_after, note):
        """The main model, read through load_config like doctor/startup/migrate, is rewritten at its
        raw location (never over a ``${VAR}``), and runtime then resolves a non-retired model."""
        from hermes_cli.config import get_hermes_home, load_config
        from hermes_cli.runtime_provider import _get_model_config

        for key, value in env.items():
            monkeypatch.setenv(key, value)
        path = get_hermes_home() / "config.yaml"
        path.write_text(raw, encoding="utf-8")
        issues = find_retired_xai_refs(load_config())
        assert [i.config_path for i in issues] == ["model" if isinstance(model_after, str) else "model.default"]
        result = apply_migration(path, issues, backup=False)
        assert path.read_text(encoding="utf-8") == raw_after
        assert load_config()["model"] == model_after
        assert list(getattr(result, "notes", ())) == ([note] if note else [])
        if not note:
            assert find_retired_xai_refs(load_config()) == []
            assert _get_model_config()["default"].endswith("grok-4.3")

    # Every non-main slot keeps origin/main's scan + write byte-for-byte (A/B-verified against
    # main's module), except a ``${VAR}`` value, which is now reported instead of overwritten.
    @pytest.mark.parametrize("raw, paths, raw_after", [
        ("auxiliary:\n  vision:\n    provider: xai\n    model: grok-4-fast-non-reasoning\n",
         ["auxiliary.vision.model"],
         "auxiliary:\n  vision:\n    provider: xai\n    model: grok-4.3\n    reasoning_effort: none\n"),
        ("auxiliary:\n  vision:\n    provider: openrouter\n    model: x-ai/grok-3\n",
         ["auxiliary.vision.model"], "auxiliary:\n  vision:\n    provider: openrouter\n    model: grok-4.3\n"),
        ("auxiliary:\n  compression:\n    provider: main\n    model: grok-3\n",
         ["auxiliary.compression.model"], "auxiliary:\n  compression:\n    provider: main\n    model: grok-4.3\n"),
        ("providers:\n  xai:\n    base_url: https://relay.example/v1\n"
         "auxiliary:\n  vision:\n    provider: xai\n    model: grok-3\n", ["auxiliary.vision.model"],
         "providers:\n  xai:\n    base_url: https://relay.example/v1\n"
         "auxiliary:\n  vision:\n    provider: xai\n    model: grok-4.3\n"),
        ("delegation:\n  provider: xai\n  model: grok-code-fast-1\n", ["delegation.model"],
         "delegation:\n  provider: xai\n  model: grok-4.3\n"),
        ("tts:\n  xai:\n    model: grok-3\n", ["tts.xai.model"], "tts:\n  xai:\n    model: grok-4.3\n"),
        ("plugins:\n  image_gen:\n    xai:\n      model: grok-imagine-image-pro\n",
         ["plugins.image_gen.xai.model"],
         "plugins:\n  image_gen:\n    xai:\n      model: grok-imagine-image-quality\n"),
        ("auxiliary:\n  vision:\n    model: gpt-4o-mini\n", [], "auxiliary:\n  vision:\n    model: gpt-4o-mini\n"),
        ("auxiliary:\n  vision:\n    model: ${AUX_MODEL}\n", ["auxiliary.vision.model"],
         "auxiliary:\n  vision:\n    model: ${AUX_MODEL}\n"),  # main overwrote the reference
    ])
    def test_non_main_slots_match_main(self, monkeypatch, raw, paths, raw_after):
        from hermes_cli.config import get_hermes_home, load_config

        monkeypatch.setenv("AUX_MODEL", "grok-3")
        path = get_hermes_home() / "config.yaml"
        path.write_text(raw, encoding="utf-8")
        issues = find_retired_xai_refs(load_config())
        assert [i.config_path for i in issues] == paths
        apply_migration(path, issues, backup=False)
        assert path.read_text(encoding="utf-8") == raw_after

    def test_does_not_touch_unrelated_slots(self, trap_config: Path):
        issues = find_retired_xai_refs(_parse(trap_config))
        apply_migration(trap_config, issues)
        cfg = _parse(trap_config)
        # auxiliary.compression was never xAI, must remain untouched
        assert cfg["auxiliary"]["compression"]["model"] == "gpt-4o-mini"
        assert cfg["auxiliary"]["compression"]["provider"] == "openai"
        # model.temperature must survive
        assert cfg["model"]["temperature"] == 0.5


# ---------------------------------------------------------------------------
# Round-trip preservation (the hard part)
# ---------------------------------------------------------------------------

class TestRoundTripPreservation:


    def test_preserves_top_level_key_order(self, trap_config: Path):
        issues = find_retired_xai_refs(_parse(trap_config))
        apply_migration(trap_config, issues)
        text = trap_config.read_text(encoding="utf-8")
        order = [
            text.index("model:"),
            text.index("auxiliary:"),
            text.index("delegation:"),
            text.index("plugins:"),
        ]
        assert order == sorted(order)


# ---------------------------------------------------------------------------
# Backup behaviour
# ---------------------------------------------------------------------------

class TestBackup:
    def test_backup_is_written_by_default(self, trap_config: Path):
        issues = find_retired_xai_refs(_parse(trap_config))
        original = trap_config.read_text(encoding="utf-8")
        result = apply_migration(trap_config, issues)
        assert result.backup_path is not None
        assert result.backup_path.exists()
        assert result.backup_path.read_text(encoding="utf-8") == original


    def test_no_backup_when_disabled(self, trap_config: Path):
        issues = find_retired_xai_refs(_parse(trap_config))
        result = apply_migration(trap_config, issues, backup=False)
        assert result.backup_path is None
        # No bak file in the directory
        assert not list(trap_config.parent.rglob("config.yaml.pre-migrate-xai.*"))



# ---------------------------------------------------------------------------
# Idempotence
# ---------------------------------------------------------------------------

class TestIdempotence:
    def test_apply_twice_is_safe(self, trap_config: Path):
        # First pass: replace
        issues_1 = find_retired_xai_refs(_parse(trap_config))
        apply_migration(trap_config, issues_1)
        # Second pass: nothing to do
        issues_2 = find_retired_xai_refs(_parse(trap_config))
        assert issues_2 == []
        result_2 = apply_migration(trap_config, issues_2)
        assert result_2.config_changed is False


# ---------------------------------------------------------------------------
# Fail-closed on unreadable existing config
# ---------------------------------------------------------------------------

class TestUnreadableExistingConfig:
    def test_apply_refuses_to_overwrite_unreadable_config(self, trap_config: Path):
        """apply_migration must not clobber an existing config.yaml it can't
        read. It reads the file first (which raises on an unreadable file), and
        the require_readable_config_before_write guard before the write is a
        belt-and-suspenders backstop for the read-then-write window. Either way
        the original bytes must survive."""
        import os

        issues = find_retired_xai_refs(_parse(trap_config))
        assert issues  # sanity: trap_config has retired refs
        original = trap_config.read_bytes()

        os.chmod(trap_config, 0o000)
        try:
            with pytest.raises((PermissionError, RuntimeError, OSError)):
                apply_migration(trap_config, issues, backup=False)
        finally:
            os.chmod(trap_config, 0o644)

        assert trap_config.read_bytes() == original


# ---------------------------------------------------------------------------
# Crash durability — the rewrite must be atomic
# ---------------------------------------------------------------------------

class TestCrashDurability:
    """apply_migration() rewrites the whole config.yaml in place.

    A bare ``open(path, "w")`` truncates the file *before* the dump runs, so an
    interruption (crash, SIGINT, ENOSPC) leaves config.yaml empty or
    half-written.  Routing through ``utils.atomic_write_text`` means the target
    is only ever swapped in via an atomic rename after the temp file is fully
    written and fsynced.
    """

    def test_config_survives_an_interrupted_write(self, trap_config: Path):
        """A failure mid-write must leave the original config.yaml untouched.

        ``--no-backup`` is a documented flag, so on that path the file being
        rewritten is the only copy in existence.
        """
        import os

        issues = find_retired_xai_refs(_parse(trap_config))
        assert issues  # sanity: trap_config has retired refs
        original = trap_config.read_bytes()

        def boom(fd):
            raise OSError("simulated crash mid-write")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "fsync", boom)
            with pytest.raises(OSError):
                apply_migration(trap_config, issues, backup=False)

        # The original bytes must survive verbatim...
        assert trap_config.read_bytes() == original
        # ...and the aborted write must not leave a temp file behind.
        assert list(trap_config.parent.glob("*.tmp")) == []

    @pytest.mark.require_symlinks
    def test_symlinked_config_is_replaced_in_place(self, tmp_path: Path):
        """A config.yaml symlinked into a dotfiles repo must stay a symlink."""
        real_dir = tmp_path / "dotfiles"
        real_dir.mkdir()
        real = real_dir / "hermes-config.yaml"
        real.write_text(
            "model:\n"
            "  provider: xai\n"
            "  default: grok-3\n",
            encoding="utf-8",
        )
        link = tmp_path / "config.yaml"
        link.symlink_to(real)

        issues = find_retired_xai_refs(_parse(link))
        assert issues
        apply_migration(link, issues, backup=False)

        assert link.is_symlink(), "atomic replace detached the symlink"
        assert real.read_text(encoding="utf-8") == link.read_text(encoding="utf-8")
        assert "grok-4.3" in real.read_text(encoding="utf-8")

    @pytest.mark.platforms("posix")  # POSIX permission bits
    def test_existing_file_mode_is_preserved(self, trap_config: Path):
        """Managed (NixOS 0640) and container installs widen config.yaml
        deliberately; the migration must not silently tighten it to 0600."""
        import os
        import stat

        os.chmod(trap_config, 0o640)
        issues = find_retired_xai_refs(_parse(trap_config))
        apply_migration(trap_config, issues, backup=False)

        mode = stat.S_IMODE(trap_config.stat().st_mode)
        assert mode == 0o640, f"mode changed to {oct(mode)}"

    def test_comments_survive_the_atomic_write(self, trap_config: Path):
        """The ruamel round-trip must still run — serializing via a string
        buffer instead of the file handle must not drop comments."""
        issues = find_retired_xai_refs(_parse(trap_config))
        apply_migration(trap_config, issues, backup=False)

        text = trap_config.read_text(encoding="utf-8")
        assert "# Hermes config (sample)" in text
        assert "# the main model" in text
        assert "# not affected" in text


def test_dry_run_lists_one_guide_per_retirement(capsys, monkeypatch):
    from hermes_cli.migrate import cmd_migrate_xai

    monkeypatch.setattr("hermes_cli.migrate.load_config", lambda: {
        "model": {"provider": "xai", "default": "grok-3"},
        "image_gen": {"provider": "xai", "model": "grok-imagine-image-quality"},
    })
    assert cmd_migrate_xai(type("Args", (), {"apply": False, "no_backup": False})()) == 0
    guides = [line for line in capsys.readouterr().out.splitlines() if "Migration guide:" in line]
    assert len(set(guides)) == len(guides) == 2


def test_a_model_the_file_does_not_hold_is_left_alone(tmp_path):
    """The scan reads the merged config: a retired pick from a managed layer must not overwrite the user's own."""
    path = tmp_path / "config.yaml"
    path.write_text("image_gen:\n  provider: fal\n  model: fal-ai/x\n", encoding="utf-8")
    issues = find_retired_xai_refs({"image_gen": {"provider": "xai", "model": "grok-imagine-image-quality"}})
    assert issues and apply_migration(path, issues).config_changed is False
    assert "fal-ai/x" in path.read_text(encoding="utf-8")
