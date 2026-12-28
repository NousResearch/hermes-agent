"""profiles.configure ``enabled_toolsets`` must pin the key the runtime reads.

Invariant: whatever ``_save_toolset_pin`` writes, ``_load_enabled_toolsets`` (via ``_get_platform_tools(cfg, "cli")``)
reads back as the enabled set, and ``_describe_toolsets`` reports the same pin. Before the fix the writer used a
``tools.enabled_toolsets`` key that nothing reads, so a pin of ``[web]`` still produced the full default set.
"""

import pytest

from tui_gateway.methods_profiles import _describe_toolsets, _save_toolset_pin


def _pin_and_resolve(cfg: dict, names: list[str]) -> tuple[set[str], set[str] | None]:
    from tools.toolsets import _get_platform_tools

    _save_toolset_pin(cfg, names, save_config=lambda _c: None)
    resolved = set(_get_platform_tools(cfg, "cli", include_default_mcp_servers=False))
    _toolsets, pinned = _describe_toolsets(cfg)
    return resolved, pinned


def test_toolset_pin_is_what_the_runtime_reads():
    cfg: dict = {}
    resolved, pinned = _pin_and_resolve(cfg, ["web"])
    assert resolved == {"web"}, f"runtime resolved {sorted(resolved)} for a [web] pin"
    assert pinned == {"web"}
    assert "enabled_toolsets" not in (cfg.get("tools") or {}), "writer must not leave the phantom key behind"


@pytest.mark.parametrize("second", [["file", "terminal"], []])
def test_toolset_pin_round_trips_a_then_b_then_a(second):
    cfg: dict = {}
    first, _ = _pin_and_resolve(cfg, ["web"])
    _pin_and_resolve(cfg, second)
    again, pinned = _pin_and_resolve(cfg, ["web"])
    assert first == again == {"web"}
    assert pinned == {"web"}


def test_empty_pin_clears_the_pin_and_falls_back_to_the_platform_default():
    from tools.toolsets import _get_platform_tools

    cfg: dict = {}
    _pin_and_resolve(cfg, ["web"])
    _save_toolset_pin(cfg, [], save_config=lambda _c: None)
    _toolsets, pinned = _describe_toolsets(cfg)
    assert pinned is None
    assert set(_get_platform_tools(cfg, "cli", include_default_mcp_servers=False)) != {"web"}



@pytest.mark.parametrize("displayed_plugin", [False, True])
def test_configure_judges_plugin_rows_by_what_the_editor_displayed(tmp_path, monkeypatch, displayed_plugin):
    """A plugin that appeared after the editor opened was never offered, so it stays default-on; a
    plugin row the editor showed and the user left unchecked is a real opt-out (#166324 review)."""
    import tools.toolsets as _ts
    import hermes_yaml as yaml
    from tui_gateway import server

    profile = tmp_path / "profiles" / "bot"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugins: set[str] = {"homeassistant"} if displayed_plugin else set()
    # The gateway-projected plugin source every reader (rows, saver, resolver) consults first.
    monkeypatch.setattr(_ts, "_gateway_plugin_toolsets", lambda: ([(k, k, "") for k in sorted(plugins)], {}))

    described = server._methods["profiles.describe"](1, {"name": "bot"})["result"]
    rows = described["toolsets"]
    assert described["takes_offered_toolsets"] is True  # the Desktop editor sends its snapshot on this
    plugins.add("homeassistant")  # discovered while the editor is open (no-op when it was displayed)
    result = server._methods["profiles.configure"](1, {
        "name": "bot", "enabled_toolsets": ["web"], "offered_toolsets": [r["name"] for r in rows]})["result"]
    saved = yaml.safe_load((profile / "config.yaml").read_text(encoding="utf-8"))
    resolved = _ts._get_platform_tools(saved, "cli", include_default_mcp_servers=False)
    assert result["applied"]["toolsets"] is True
    assert ("homeassistant" in resolved) is (not displayed_plugin)

    if not displayed_plugin:
        # Reopened, the row reads as on, so the next unrelated edit does not record an opt-out.
        rows = server._methods["profiles.describe"](1, {"name": "bot"})["result"]["toolsets"]
        assert {r["name"]: r["enabled"] for r in rows}["homeassistant"] is True
        server._methods["profiles.configure"](1, {
            "name": "bot", "enabled_toolsets": [r["name"] for r in rows if r["enabled"]] + ["file"],
            "offered_toolsets": [r["name"] for r in rows]})
        saved = yaml.safe_load((profile / "config.yaml").read_text(encoding="utf-8"))
        assert "homeassistant" in _ts._get_platform_tools(saved, "cli", include_default_mcp_servers=False)
