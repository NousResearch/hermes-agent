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


def yaml_dump(data: dict) -> str:
    import hermes_yaml
    return hermes_yaml.safe_dump(data)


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
    # (config.yaml as written, env, main model + provider the runtime resolves after --apply,
    #  fallback chain models, main-model reasoning, other raw slots after --apply). Each row is a
    #  real shape load_config accepts.
    _P1 = ("model:\n  provider: xai\n  default: {main}\nagent:\n  reasoning_effort: high\n"
           "fallback_providers:\n  - provider: xai\n    model: grok-4-1-fast-non-reasoning\n")
    @pytest.mark.parametrize("raw, env, main, provider, fallbacks, effort, slots", [
        ("model:\n  default:\n    provider: xai\n    model: grok-3\n", {}, "grok-4.3", "xai", [], None, {}),
        ("provider: xai\nmodel: grok-4-fast-non-reasoning\n", {}, "grok-4.3", "xai", [], {"enabled": False}, {}),
        ("model:\n  provider: xai\n  model: grok-3\n", {}, "grok-4.3", "xai", [], None, {}),
        ("model:\n  provider: xai\n  name: grok-3\n", {}, "grok-4.3", "xai", [], None, {}),
        ("agent:\nmodel:\n  provider: xai\n  default: grok-4-fast-non-reasoning\n", {},
         "grok-4.3", "xai", [], {"enabled": False}, {}),
        ("agent:\n  reasoning_overrides:\nmodel:\n  provider: xai\n  default: grok-4-1-fast-non-reasoning\n", {},
         "grok-4.3", "xai", [], {"enabled": False}, {}),
        ("agent:\n  reasoning_overrides:\n    grok-4.3: high\n"
         "model:\n  provider: openrouter\n  default: x-ai/grok-4-fast-non-reasoning\n", {},
         "x-ai/grok-4.3", "openrouter", [], {"enabled": True, "effort": "high"}, {}),
        ("model:\n  provider: openai\n  default: gpt-5\nfallback_providers:\n  - provider: xai\n    model: grok-3\n"
         "fallback_model:\n  provider: xai\n  model: grok-4-fast-non-reasoning\n", {},
         "gpt-5", "openai", ["grok-4.3"], None, {}),
        # Another provider's or endpoint's own model names are not xAI's to retire; an ``auto``
        # aux/delegation slot inherits the main route.
        ("model:\n  provider: copilot\n  default: grok-code-fast-1\nauxiliary:\n  vision: {provider: auto, model: grok-3}\n"
         "delegation:\n  model: grok-code-fast-1\n", {}, "grok-code-fast-1", "copilot", [], None,
         {"auxiliary.vision.model": "grok-3", "delegation.model": "grok-code-fast-1"}),
        ("model:\n  provider: custom\n  base_url: http://127.0.0.1:8000/v1\n  default: grok-3\n", {},
         "grok-3", "custom", [], None, {}),
        # An explicit xAI provider on a relay URL, and custom/named endpoints on api.x.ai, are xAI.
        ("model:\n  provider: xai\n  base_url: http://127.0.0.1:8765/v1\n  default: grok-3\n", {},
         "grok-4.3", "xai", [], None, {}),
        ("model:\n  provider: custom\n  base_url: https://api.x.ai/v1\n  default: grok-3\n"
         "providers:\n  lab: {base_url: 'https://api.x.ai/v1', api_key: k}\n"
         "auxiliary:\n  vision: {provider: lab, model: grok-3}\n", {},
         "grok-4.3", "custom", [], None, {"auxiliary.vision.model": "grok-4.3"}),
        # ${VAR} values are judged as the runtime expands them.
        ("model: {provider: '${LLM_PROVIDER}', default: '${CHAT_MODEL}'}\n"
         "delegation: {provider: xai, model: '${CHAT_MODEL}'}\n", {"LLM_PROVIDER": "xai", "CHAT_MODEL": "grok-3"},
         "grok-4.3", "xai", [], None, {"delegation.model": "grok-4.3"}),
        # A non-reasoning fallback sharing grok-4.3 with a reasoning main never turns main's reasoning off.
        (_P1.format(main="grok-4-1-fast-reasoning"), {}, "grok-4.3", "xai", ["grok-4.3"],
         {"enabled": True, "effort": "high"}, {}),
        (_P1.format(main="grok-4.3"), {}, "grok-4.3", "xai", ["grok-4.3"], {"enabled": True, "effort": "high"}, {}),
    ])
    def test_migrate_apply_leaves_runtime_on_supported_model(
            self, tmp_path: Path, monkeypatch, capsys, raw, env, main, provider, fallbacks, effort, slots):
        """``hermes migrate xai --apply`` rewrites the slot the runtime reads, in its raw shape, and
        nothing it should not: afterwards neither migrate nor doctor finds a retired ref."""
        from types import SimpleNamespace

        from hermes_cli.config import load_config, read_raw_config
        from hermes_cli.doctor_config import _check_xai_retirement
        from hermes_cli.fallback_config import get_fallback_chain
        from hermes_cli.migrate import cmd_migrate_xai
        from hermes_cli.runtime_provider import _get_model_config
        from hermes_cli.xai_retirement import _walk_to_parent, scan_retired_xai_refs
        from hermes_constants import resolve_reasoning_config

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        (tmp_path / "config.yaml").write_text(raw, encoding="utf-8")
        assert cmd_migrate_xai(SimpleNamespace(apply=True, no_backup=True)) == 0, capsys.readouterr()
        resolved = _get_model_config()
        assert (resolved.get("default"), resolved.get("provider")) == (main, provider)
        assert [fb["model"] for fb in get_fallback_chain(load_config())] == fallbacks
        assert scan_retired_xai_refs() == [] and _check_xai_retirement(False).manual_issues == []
        if effort is not None:
            assert resolve_reasoning_config(load_config(), main) == effort
        for path, value in slots.items():
            parent, leaf = _walk_to_parent(read_raw_config(), path)
            assert parent[leaf] == value, path
        if main.endswith("grok-4.3"):  # migrated: no stale retired alias line left beside it
            assert not any(old in (tmp_path / "config.yaml").read_text() for old in ("grok-3", "fast-"))

    def test_only_retired_xai_slots_change_and_every_one_is_reported(self, tmp_path: Path, monkeypatch, capsys):
        """Property over generated main/fallback/aux slots x model kind x route: doctor and migrate
        report every retired id routed to xAI, and --apply changes no slot's resolved reasoning
        except a retired non-reasoning slot's own."""
        import itertools
        from types import SimpleNamespace

        from hermes_cli.config import load_config, read_raw_config
        from hermes_cli.doctor_config import _check_xai_retirement
        from hermes_cli.migrate import cmd_migrate_xai
        from hermes_cli.xai_retirement import _walk_to_parent
        from hermes_constants import resolve_reasoning_config

        routes = {  # name -> (slot fields, routed to xAI, id prefix)
            "xai": ({"provider": "xai"}, True, ""), "openrouter": ({"provider": "openrouter"}, True, "x-ai/"),
            "copilot": ({"provider": "copilot"}, False, ""),
            "custom-x.ai": ({"provider": "custom", "base_url": "https://api.x.ai/v1"}, True, ""),
            "relay": ({"provider": "xai", "base_url": "http://127.0.0.1:8765/v1"}, True, "")}
        kinds = {"reasoning": "grok-4-1-fast-reasoning", "non-reasoning": "grok-4-1-fast-non-reasoning", "current": "grok-4.3"}
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        combos = list(itertools.product(routes, kinds, routes, kinds))
        for n, (main_route, main_kind, fb_route, fb_kind) in enumerate(combos):
            aux_route, aux_kind = [*routes, "auto"][n % 6], list(kinds)[n % 3]
            spec = {"model": (main_route, main_kind, "default"), "fallback_providers[0]": (fb_route, fb_kind, "model"),
                    "auxiliary.vision": (aux_route, aux_kind, "model")}
            def slot(route, kind, key):
                fields, _, prefix = routes.get(route, ({"provider": "auto"}, routes[main_route][1], routes[main_route][2]))
                return {**fields, key: prefix + kinds[kind]}
            cfg = {"agent": {"reasoning_effort": "high"}, "model": slot(*spec["model"]),
                   "fallback_providers": [slot(*spec["fallback_providers[0]"])],
                   "auxiliary": {"vision": slot(*spec["auxiliary.vision"])}}
            (tmp_path / "config.yaml").write_text(yaml_dump(cfg), encoding="utf-8")
            routed = {f"{base}.{key}" for base, (route, kind, key) in spec.items()
                      if kind != "current" and (routes.get(route) or routes[main_route])[1]}
            def value(raw, path):
                parent, leaf = _walk_to_parent(raw, path)
                return parent[leaf]
            per_model = ("model.default", "fallback_providers[0].model")
            before = {p: resolve_reasoning_config(load_config(), value(read_raw_config(), p)) for p in per_model}
            capsys.readouterr()
            _check_xai_retirement(False)
            doctor = capsys.readouterr().out
            assert cmd_migrate_xai(SimpleNamespace(apply=True, no_backup=True)) == 0
            migrate = capsys.readouterr().out
            label = (main_route, main_kind, fb_route, fb_kind, aux_route, aux_kind)
            for path in routed:
                assert path in doctor and path in migrate, (label, path)
            raw = read_raw_config()
            for p in per_model:
                after = resolve_reasoning_config(load_config(), value(raw, p))
                own_off = p in routed and spec[p.rsplit(".", 1)[0]][1] == "non-reasoning"
                assert after == before[p] or own_off, (label, p, before[p], after)
            for base, (route, kind, key) in spec.items():
                path = f"{base}.{key}"
                assert value(raw, path).endswith("grok-4.3") == (path in routed or kind == "current"), (label, path)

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
