"""The SDK admission gate sees companion packages and registrations outside the module's top level."""

import pytest

from hermes_cli.plugin_sdk.admission import declares_sdk, sdk_issues
from scripts.ci import catalog_validate_pinned_entries as gate

_REPO = "https://github.com/example/tools"
_SDK = "from hermes_sdk import Plugin\nplugin = Plugin()\n"
_LEGACY = "def register(ctx): pass\n"


def _package(folder, source, manifest="name: demo\n"):
    folder.mkdir()
    (folder / "plugin.yaml").write_text(manifest, encoding="utf-8")
    if source is not None:
        (folder / "__init__.py").write_text(source, encoding="utf-8")
    return folder


@pytest.mark.parametrize("parent", [None, _SDK], ids=["desktop-only", "sdk-parent"])
def test_companion_model_providers_are_gated_with_their_plugin(tmp_path, capsys, parent):
    plugin = _package(tmp_path / "demo", parent, "name: demo\nprovides_model_providers: [acme]\n")
    companion = _package(plugin / "acme", _LEGACY, "name: acme\nkind: model-provider\n")

    with pytest.raises(gate.EntryRejected, match="public hermes_sdk API"):
        gate._requires_sdk(plugin, _REPO, "demo", frozenset)
    assert "acme: __init__.py:1" in capsys.readouterr().out

    known = frozenset({gate._package(_REPO, "demo")})
    assert not gate._requires_sdk(plugin, _REPO, "demo", lambda: known)
    out = capsys.readouterr().out
    assert "::warning::" in out and "acme: __init__.py:1" in out

    (companion / "__init__.py").write_text(_SDK, encoding="utf-8")
    assert gate._requires_sdk(plugin, _REPO, "demo", frozenset)


def test_plugin_without_python_needs_no_sdk_and_a_bad_companion_cannot_forge_log_lines(tmp_path, capsys):
    plugin = _package(tmp_path / "demo", None)
    assert not gate._requires_sdk(plugin, _REPO, "demo", frozenset)
    (plugin / "plugin.yaml").write_text('provides_model_providers: ["x\\n::error::forged"]\n', encoding="utf-8")
    for warn_only in (False, True):
        with pytest.raises(gate.EntryRejected) as rejected:
            gate._requires_sdk(plugin, _REPO, "demo", frozenset, warn_only_for_added=warn_only)
        assert "::" not in str(rejected.value) + capsys.readouterr().out


def test_grace_period_warns_about_a_desktop_plugin_with_a_legacy_companion(tmp_path, capsys, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    plugin = _package(tmp_path / "demo", None, "name: demo\nprovides_model_providers: [acme]\n")
    _package(plugin / "acme", _LEGACY, "name: acme\nkind: model-provider\n")
    assert not gate._requires_sdk(plugin, _REPO, "demo", frozenset, warn_only_for_added=True)
    out = capsys.readouterr().out
    assert out.startswith("::warning title=Python SDK required soon::New Python plugin demo ")
    assert "acme: __init__.py:1" in out and "acme: __init__.py:1" in summary.read_text(encoding="utf-8")


def test_grace_period_warning_cannot_forge_commands_or_summary_markdown(tmp_path, capsys, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    gate._warn_sdk_required_soon("50%\n::error::a`b.yaml", ["x`\r\n::error::forged\n# Heading"])
    out, page = capsys.readouterr().out, summary.read_text(encoding="utf-8")
    assert "::error" not in out + page and "50%25" in out
    assert len(out.splitlines()) == 2
    assert all(line.startswith(">") and line.count("`") in {0, 2} for line in page.splitlines() if line)


@pytest.mark.parametrize("source", [
    "if True:\n    def register(ctx): pass\n",
    "try:\n    import fast\nexcept ImportError:\n    async def register(ctx): pass\n",
    "try:\n    pass\nfinally:\n    from .legacy import setup as register\n",
    "with open(__file__):\n    from .legacy import register\n",
    "if False:\n    pass\nelse:\n    register = print\n",
    "register: object = print\n",
    "register, other = print, print\n",
])
def test_legacy_register_is_found_wherever_the_module_binds_it(tmp_path, source):
    plugin = _package(tmp_path / "demo", _SDK + source)
    assert any("legacy register(ctx)" in issue for issue in sdk_issues(plugin))
    assert not declares_sdk(plugin)


@pytest.mark.parametrize("source", [
    "@plugin.tool\ndef register(): return 'ok'\n",
    "if True:\n    @plugin.tool\n    def register(): return 'ok'\n",
    "if True:\n    def register(): return 'ok'\n    plugin.tool(register)\n",
    "def outer():\n    if True:\n        def register(): pass\n",
    "class Desk:\n    def register(self): pass\n",
    "register: object\n",
])
def test_sdk_callbacks_and_nested_scopes_may_use_the_name_register(tmp_path, source):
    plugin = _package(tmp_path / "demo", _SDK + source)
    assert sdk_issues(plugin) == []
    assert declares_sdk(plugin)
