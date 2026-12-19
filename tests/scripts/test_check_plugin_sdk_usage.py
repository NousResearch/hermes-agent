"""SDK admission gate, bypass resistance, ratchet rules, and diff guard checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.plugin_sdk import admission
from scripts import check_plugin_sdk_usage as guard

_SDK = "from hermes_sdk import Plugin\nplugin = Plugin()\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_plugin(root: Path, init: str = _SDK, manifest: str = "name: demo\n", extra: dict[str, str] | None = None) -> Path:
    _write(root / "plugin.yaml", manifest)
    _write(root / "__init__.py", init)
    for rel, body in (extra or {}).items():
        _write(root / rel, body)
    return root


def _init_git(tmp_path: Path):
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.email=test@example.invalid", "-c", "user.name=Test", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    return git


def test_windows_sdk_sources_and_build_requirements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.ci import check_plugin_sdk_package as packaging

    package = tmp_path / "hermes_sdk"
    package.mkdir()
    (package / "__init__.py").write_bytes(b'\xef\xbb\xbf__all__ = ["Plugin"]\n')
    (tmp_path / "pyproject.toml").write_bytes(b'\xef\xbb\xbf[build-system]\nrequires = ["setuptools"]\n')
    monkeypatch.setattr(packaging, "find_spec", lambda name: None)
    assert "setuptools" in packaging.build_python(tmp_path)
    monkeypatch.setattr(admission, "project_root_str", lambda: str(tmp_path))
    monkeypatch.setattr(admission, "_public_api", lambda: {"hermes_sdk"})
    plugin = _make_plugin(tmp_path / "package", init=_SDK, manifest="name: package\n")
    entry = plugin / "__init__.py"
    admission._sdk_surface.cache_clear()
    try:
        assert admission.sdk_issues(plugin) == []
        entry.write_text(_SDK + "from hermes_sdk import Internal\n", encoding="utf-8")
        assert any("Internal" in issue for issue in admission.sdk_issues(plugin))
    finally:
        admission._sdk_surface.cache_clear()


def test_sdk_contract_and_new_packages_are_checked_against_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    git = _init_git(tmp_path)
    api = tmp_path / "hermes_cli/data/plugin_api.json"
    _write(api, json.dumps({"groups": [{"entries": ["hermes_sdk", "hermes_sdk.platform", "hermes_sdk.hooks"]}]}))
    _write(tmp_path / "hermes_sdk/__init__.py", "__all__ = ['Plugin', 'ToolCall', 'kanban']")
    _write(tmp_path / "hermes_sdk/plugin.py", "class Plugin:\n    def tool(self): pass")
    _write(
        tmp_path / "hermes_sdk/platform.py",
        "_EXPERIMENTAL_EXPORTS = frozenset({'DirectMessage', 'GraphNotification'})\n"
        "__all__ = ['Platform', 'DirectMessage', 'GraphNotification']\n",
    )
    _write(
        tmp_path / "hermes_sdk/hooks.py",
        "__all__ = ['turn', 'kanban', 'kanban_task_claimed', 'on_stream_delta']\n",
    )
    _make_plugin(tmp_path / "plugins/old", init="def register(ctx): pass\n", manifest="name: old\n")
    _make_plugin(tmp_path / "plugins/migrated", init=_SDK, manifest="name: migrated\n")
    _make_plugin(tmp_path / "plugins/regressed_legacy", init=_SDK, manifest="name: regressed_legacy\n")
    _make_plugin(tmp_path / "plugins/regressed_none", init=_SDK, manifest="name: regressed_none\n")
    _make_plugin(
        tmp_path / "plugins/migrated_bridge",
        init=_SDK + "from agent.secret_scope import get_secret\n",
        manifest="name: migrated_bridge\n",
    )
    git("add", ".")
    git("commit", "-qm", "base")
    assert not guard.check("HEAD")

    # Dropping stable names fails; dropping _EXPERIMENTAL_EXPORTS, 'kanban', and DEPRECATED_HOOKS is allowed.
    _write(tmp_path / "hermes_sdk/__init__.py", "__all__ = ['Plugin']")
    _write(tmp_path / "hermes_sdk/plugin.py", "class Plugin: pass")
    _write(tmp_path / "hermes_sdk/platform.py", "__all__ = ['Platform']\n")
    _write(tmp_path / "hermes_sdk/hooks.py", "__all__ = ['turn']\n")

    # Migrated plugin adding undocumented core import fails.
    _write(tmp_path / "plugins/migrated/jobs.py", "from hermes_cli.plugins_loader import _plugin_home_scope\n")
    # Already-migrated bundled plugins regressing to legacy or adding `register = None` are caught!
    _write(tmp_path / "plugins/regressed_legacy/__init__.py", "def register(ctx): pass\n")
    _write(tmp_path / "plugins/regressed_none/__init__.py", _SDK + "register = None\n")
    # New native plugin, manifest-less category plugin, and standalone HOOK.yaml bundle are all caught!
    _make_plugin(
        tmp_path / "plugins/new",
        init="def register(ctx): pass\n",
        manifest="name: new\n",
        extra={"helper.py": "import tools.tirith_security\n"},
    )
    _write(tmp_path / "plugins/memory/evil/__init__.py", "import run_agent\n")
    _write(tmp_path / "plugins/legacy_hook/HOOK.yaml", "name: legacy_hook\n")
    git("add", ".")

    failures = guard.check("HEAD")
    joined = "\n".join(failures)
    assert any("hermes_sdk.ToolCall" in m for m in failures), joined
    assert any("Plugin.tool" in m for m in failures), joined
    assert "DirectMessage" not in joined and "GraphNotification" not in joined, joined
    assert "Removed public SDK name: hermes_sdk.kanban" not in joined, joined
    assert "Removed public SDK name: hermes_sdk.hooks.kanban" not in joined, joined
    assert "Removed public SDK name: hermes_sdk.hooks.kanban_task_claimed" not in joined, joined
    assert "Removed public SDK name: hermes_sdk.hooks.on_stream_delta" not in joined, joined
    assert any("plugins/new" in m and "register(ctx)" in m for m in failures), joined
    assert any("helper.py:1 tools.tirith_security" in m for m in failures), joined
    assert any("plugins/migrated: jobs.py:1 hermes_cli.plugins_loader" in m for m in failures), joined
    assert any("plugins/regressed_legacy" in m for m in failures), joined
    assert any("plugins/regressed_none" in m and "register" in m for m in failures), joined
    assert any("plugins/memory/evil" in m and "run_agent" in m for m in failures), joined
    assert any("plugins/legacy_hook" in m and "HOOK.yaml" in m for m in failures), joined
    assert all("plugins/old" not in m for m in failures), joined
    assert all("plugins/migrated_bridge" not in m for m in failures), joined


def test_external_plugin_inspection_needs_neither_git_nor_an_import(tmp_path: Path) -> None:
    command = [sys.executable, "-IB", guard.__file__, "--plugin-dir", str(tmp_path)]

    def inspect_plugin():
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False, timeout=60)

    assert inspect_plugin().returncode == 2
    _write(tmp_path / "plugin.yaml", "name: example\n")
    _write(tmp_path / "dashboard/plugin_api.py", "from hermes_cli.plugins_loader import _plugin_home_scope\n")
    _write(
        tmp_path / "__init__.py",
        _SDK
        + "from hermes_sdk.hooks import Notice\nfrom . import helper\n"
        + "raise RuntimeError('do not import')\n",
    )
    helper = tmp_path / "helper.py"
    helper.write_text(
        "import httpx\n"
        "from hermes_sdk import middleware\n"
        "from agent.secret_scope import get_secret\n"
        "from hermes_cli.plugin_provider_requests import credentialed_provider_request\n"
        "from tools.url_safety import is_safe_url\n",
        encoding="utf-8",
    )
    clean = inspect_plugin()
    assert clean.returncode == 0 and not clean.stdout and not clean.stderr, (clean.stdout, clean.stderr)

    helper.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import hermes_cli.plugins_loader\n"
        "from .dashboard import plugin_api\n"
        "import hermes_sdk.plugin\n"
        "from hermes_sdk import services\n"
        "from hermes_sdk.providers import Provider, BrowserPageBackend\n"
        "from hermes_sdk.hooks import E, R, descriptor, lower\n"
        "from hermes_sdk import *\n"
        "from hermes_sdk.hooks import *\n"
        "import hermes_sdk.providers as prov\n"
        "prov.importlib\n"
        "import hermes_sdk.hooks as hmod\n"
        "hmod.lower\n"
        "import importlib as libs\n"
        "libs.import_module('tools.tirith_security')\n"
        "TARGET = 'run_agent'\n"
        "libs.import_module(name=TARGET)\n"
        "libs.import_module('.internal_mod', package='agent')\n"
        "__import__('gateway.hooks')\n"
        "import builtins as b\n"
        "b.__import__('hermes_cli.plugin_sdk')\n"
        "getattr(b, '__import__')('hermes_cli.plugins_context')\n"
        "__import__('hermes_sdk', fromlist=['plugin'])\n"
        "try:\n"
        "    from hermes_cli.plugins import get_plugin_manager\n"
        "except ImportError:\n"
        "    pass\n",
        encoding="utf-8",
    )
    failure = inspect_plugin()
    assert failure.returncode == 1
    for target in (
        "hermes_cli.plugins_loader",
        "dashboard/plugin_api.py:1 hermes_cli.plugins_loader._plugin_home_scope",
        "hermes_sdk.plugin",
        "hermes_sdk.services",
        "hermes_sdk.providers.Provider",
        "hermes_sdk.providers.BrowserPageBackend",
        "hermes_sdk.hooks.E",
        "hermes_sdk.hooks.R",
        "hermes_sdk.hooks.descriptor",
        "hermes_sdk.hooks.lower",
        "hermes_sdk.*",
        "hermes_sdk.hooks.*",
        "hermes_sdk.providers.importlib",
        "tools.tirith_security",
        "run_agent",
        "agent.internal_mod",
        "gateway.hooks",
        "hermes_cli.plugin_sdk",
        "hermes_cli.plugins_context",
        "hermes_cli.plugins.get_plugin_manager",
    ):
        assert target in failure.stdout, f"missing {target!r} in:\n{failure.stdout}"


def test_plugin_api_bridge_requires_plugin_declaration_and_bans_gateway_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Allowed alongside Plugin()
    ok = _make_plugin(
        tmp_path / "ok",
        init=_SDK
        + "from agent.secret_scope import get_secret\n"
        + "from hermes_cli.plugin_provider_requests import credentialed_provider_request\n"
        + "from tools.url_safety import is_safe_url\n"
        + "from hermes_cli.config import load_config_readonly\n"
        + "from agent.browser_page_backend import BrowserPageBackend\n",
    )
    assert admission.sdk_issues(ok) == []

    # Legacy register(ctx) still fails even when using only plugin_api.json imports
    legacy = _make_plugin(
        tmp_path / "legacy",
        init="from agent.secret_scope import get_secret\ndef register(ctx): pass\n",
    )
    issues = admission.sdk_issues(legacy)
    assert any("hermes_sdk.Plugin()" in i for i in issues), issues

    # gateway.hooks and hermes_cli.plugin_sdk are ALWAYS banned even if is_public_import returns True
    monkeypatch.setattr(admission, "is_public_import", lambda *args, **kwargs: True)
    banned = _make_plugin(
        tmp_path / "banned",
        init=_SDK
        + "from gateway import hooks\n"
        + "from gateway.hooks import Handler\n"
        + "from hermes_cli import plugin_sdk\n"
        + "from hermes_cli.plugin_sdk.admission import sdk_issues\n",
    )
    banned_out = "\n".join(admission.sdk_issues(banned))
    assert "gateway.hooks" in banned_out
    assert "hermes_cli.plugin_sdk" in banned_out


@pytest.mark.parametrize(
    "snippet",
    [
        "def register(ctx): pass\n_ = register\n",
        "def register(ctx): pass\nif False:\n    register\n",
        "def dec(f): return f\n@dec\ndef register(ctx): pass\n",
        "from typing import Any\nregister: Any = lambda ctx: None\n",
        "register = None\n",
        "if True:\n    def register(ctx): pass\n",
        "from .other import register\n",
        "register, other = (lambda ctx: None), 1\n",
    ],
)
def test_legacy_register_bypasses_and_register_none_are_caught(tmp_path: Path, snippet: str) -> None:
    plugin = _make_plugin(tmp_path / "reg", init=_SDK + snippet, extra={"other.py": "def helper(): pass\n"})
    assert not admission.declares_sdk(plugin)
    issues = admission.sdk_issues(plugin)
    assert any("legacy register" in i for i in issues), issues


def test_hook_yaml_and_all_11_deprecated_hooks_banned_in_strict_mode(tmp_path: Path) -> None:
    assert len(admission.DEPRECATED_HOOKS) == 11
    assert admission.DEPRECATED_HOOKS == guard.DEPRECATED_HOOKS

    # HOOK.yaml / HOOK.yml outside hidden/test dirs are rejected
    hook_pkg = _make_plugin(
        tmp_path / "hooks_pkg",
        manifest="name: demo\nprovides_hooks:\n" + "".join(f"  - {h}\n" for h in sorted(admission.DEPRECATED_HOOKS)),
        extra={
            "HOOK.yaml": "name: legacy\n",
            "sub/HOOK.yml": "name: legacy2\n",
            "tests/HOOK.yaml": "name: fixture\n",
            "test/HOOK.yml": "name: fixture2\n",
            ".hidden/HOOK.yaml": "name: fixture3\n",
        },
    )
    issues = admission.sdk_issues(hook_pkg)
    text = "\n".join(issues)
    assert "HOOK.yaml:1 legacy HOOK.yaml" in text
    assert "sub/HOOK.yml:1 legacy HOOK.yaml" in text
    assert "tests/HOOK.yaml" not in text
    assert "test/HOOK.yml" not in text
    assert ".hidden/HOOK.yaml" not in text
    for hook in admission.DEPRECATED_HOOKS:
        assert f"deprecated hook '{hook}'" in text, hook

    # AST references to kanban.*, stream.start/started/delta/end/ended, and plugin.on/ctx.register_hook literals
    ast_pkg = _make_plugin(
        tmp_path / "ast_hooks",
        init=_SDK
        + "from hermes_sdk import hooks, kanban, stream\n"
        + "kanban.task.claimed\n"
        + "hooks.kanban.dispatch.tick\n"
        + "stream.start\n"
        + "stream.started\n"
        + "stream.delta\n"
        + "stream.end\n"
        + "stream.ended\n"
        + "hooks.stream.delta\n"
        + "plugin.on('on_stream_start')\n"
        + "plugin.on(event='kanban_task_blocked')\n"
        + "def wire(ctx):\n"
        + "    ctx.register_hook('on_stream_end', print)\n"
        + "    ctx.register_hook(hook_name='on_kanban_worker_exited', cb=print)\n",
    )
    ast_text = "\n".join(admission.sdk_issues(ast_pkg))
    for expected in (
        "deprecated hook 'kanban",
        "deprecated hook 'stream.start'",
        "deprecated hook 'stream.started'",
        "deprecated hook 'stream.delta'",
        "deprecated hook 'stream.end'",
        "deprecated hook 'stream.ended'",
        "deprecated hook 'on_stream_start'",
        "deprecated hook 'kanban_task_blocked'",
        "deprecated hook 'on_stream_end'",
        "deprecated hook 'on_kanban_worker_exited'",
    ):
        assert expected in ast_text, f"missing {expected!r} in:\n{ast_text}"

    # Unrelated receivers and non-SDK stream/kanban names are NOT flagged
    clean_pkg = _make_plugin(
        tmp_path / "clean_hooks",
        init=_SDK
        + "class Emitter:\n"
        + "    def on(self, name): return name\n"
        + "    def register_hook(self, name, fn): return name\n"
        + "class MyStream:\n"
        + "    def start(self): pass\n"
        + "Emitter().on('on_stream_start')\n"
        + "em = Emitter()\n"
        + "em.on('kanban_task_claimed')\n"
        + "em.register_hook('on_stream_end', print)\n"
        + "MyStream().start()\n"
        + "def unrelated(stream: MyStream):\n"
        + "    stream.start()\n"
        + "def ok_label(ev):\n"
        + "    plugin.on(ev, label='on_stream_delta')\n"
        + "local_stream = MyStream()\n"
        + "alias_local = local_stream\n"
        + "alias_local.start()\n"
        + "from hermes_sdk import stream as sdk_stream\n"
        + "def shadowed(sdk_stream: MyStream):\n"
        + "    s = sdk_stream\n"
        + "    s.start()\n",
    )
    assert admission.sdk_issues(clean_pkg) == []

    # Direct local aliases of imported kanban / stream (and sdk.stream) are caught
    alias_pkg = _make_plugin(
        tmp_path / "alias_hooks",
        init=_SDK
        + "from hermes_sdk import hooks, kanban, stream\n"
        + "s = stream\n"
        + "plugin.on(s.delta)\n"
        + "k = kanban\n"
        + "plugin.on(k.task.claimed)\n"
        + "hs = hooks.stream\n"
        + "plugin.on(hs.start)\n"
        + "def inside():\n"
        + "    s2 = s\n"
        + "    return s2.end\n",
    )
    alias_text = "\n".join(admission.sdk_issues(alias_pkg))
    for expected in (
        "deprecated hook 'stream.delta'",
        "deprecated hook 'kanban.task.claimed'",
        "deprecated hook 'stream.start'",
        "deprecated hook 'stream.end'",
    ):
        assert expected in alias_text, f"missing {expected!r} in:\n{alias_text}"


def test_private_attribute_scoping_blocks_escapes_and_avoids_false_positives(tmp_path: Path) -> None:
    clean = _make_plugin(
        tmp_path / "fp_free",
        init=_SDK
        + "from collections import namedtuple\n"
        + "Row = namedtuple('Row', 'title')\n"
        + "class Item:\n    _size = 1\n"
        + "class ItemServices:\n    _cache = {}\n"
        + "class Box:\n    def register(self, v): self._items.append(v)\n"
        + "def display(state): return state._asdict()\n"
        + "def plain_helpers(services, secrets, oauth, settings, policy, session, llm, redaction, state):\n"
        + "    return (services._a, secrets._a, oauth._a, settings._a, policy._a, session._a, llm._a, redaction._a, state._asdict())\n"
        + "def dunder_ok(ctx): return (ctx.__class__.__name__, ctx.__doc__, plugin.__class__.__name__)\n"
        + "row_fn = lambda state: state._asdict()\n"
        + "@plugin.tool\n"
        + "def tool_user_arg(state: str): return state._x\n"
        + "@plugin.tool\n"
        + "def tool_item_arg(item): return item._x\n"
        + "def third_party(foo, creds, db):\n"
        + "    foo._run(); creds._refresh(); db._read_all(); db._read_one(); db._read_rows()\n"
        + "def read(ctx: Item): return ctx._size\n"
        + "def lookup(ctx: ItemServices): return ctx._cache\n"
        + "def local_ctx():\n    ctx = Item()\n    return ctx._size\n"
        + "def nested():\n    def register(box): return box._items\n",
    )
    assert admission.sdk_issues(clean) == []

    bad = _make_plugin(
        tmp_path / "escapes",
        init=_SDK
        + "from hermes_sdk import (\n"
        + "    CliContext, HookContext, LlmService, ModelServices, OAuthService,\n"
        + "    PolicyService, RedactionService, SecretsService, Services,\n"
        + "    SessionService, SettingsService, SetupContext, StateService,\n"
        + "    ToolCall, middleware, tool,\n"
        + ")\n"
        + "from hermes_sdk.middleware import MiddlewareContext\n"
        + "def f1(ctx): return ctx.services.secrets._ctx._manager\n"
        + "def f2(ctx): ctx._staged = []\n"
        + "def f_dunder_then_priv(ctx): return ctx.__class__._secret\n"
        + "def f3(s: Services): return s.policy._home\n"
        + "def f4(sec: SecretsService): return sec._ctx\n"
        + "def f5(\n"
        + "    oa: OAuthService, cfg: SettingsService, pol: PolicyService, sess: SessionService,\n"
        + "    model: LlmService, red: RedactionService, st: StateService, ms: ModelServices,\n"
        + "):\n"
        + "    return (oa._c, cfg._c, pol._c, sess._c, model._c, red._c, st._c, ms._c)\n"
        + "def f6(c: 'PluginContext'): return c._abandon_load()\n"
        + "def f7(call: ToolCall): return call._services\n"
        + "def f8(hc: HookContext, mc: MiddlewareContext, cc: CliContext, sc: SetupContext):\n"
        + "    return (hc._x, mc._x, cc._x, sc._x)\n"
        + "def f9(ctx):\n"
        + "    sec = ctx.services.secrets\n"
        + "    st = ctx.services.state\n"
        + "    services = ctx.services\n"
        + "    return (sec._ctx, st._path, services._ctx)\n"
        + "@plugin.on(tool.before_call)\n"
        + "def on_h(call, ev): return call._services\n"
        + "@plugin.middleware(middleware.llm_request)\n"
        + "def mw_h(call, ev): return call._session\n"
        + "@plugin.setup\n"
        + "def setup_h(call): return call._services\n"
        + "@plugin.cli_command('run')\n"
        + "def cli_h(call, args): return call._echo\n"
        + "@plugin.tool\n"
        + "def tool_typed(call: ToolCall): return call._services\n"
        + "@plugin.tool\n"
        + "def tool_ctx(ctx): return ctx._services\n"
        + "fn = lambda ctx: ctx._manager\n",
    )
    out = "\n".join(admission.sdk_issues(bad))
    for expected in (
        "ctx.services.secrets._ctx._manager",
        "ctx._staged",
        "ctx.__class__._secret",
        "s.policy._home",
        "sec._ctx",
        "oa._c",
        "cfg._c",
        "pol._c",
        "sess._c",
        "model._c",
        "red._c",
        "st._c",
        "ms._c",
        "c._abandon_load",
        "call._services",
        "hc._x",
        "mc._x",
        "cc._x",
        "sc._x",
        "st._path",
        "services._ctx",
        "call._session",
        "call._echo",
        "ctx._services",
        "ctx._manager",
    ):
        assert expected in out, f"missing {expected!r} in:\n{out}"

    # Renamed module-level register(c) still catches private access on c (in a helper module too)
    reg_mod = _make_plugin(
        tmp_path / "reg_param",
        init=_SDK + "from . import sub\n",
        extra={"sub.py": "def register(c): return c._manager\n"},
    )
    assert any("c._manager" in i for i in admission.sdk_issues(reg_mod))


def test_local_modules_import_closure_and_relative_escape(tmp_path: Path) -> None:
    # Sibling modules named like core packages are not flagged
    siblings = _make_plugin(
        tmp_path / "siblings",
        init=_SDK + "import utils\nfrom tools import helper\nimport agent\nimport browser\n",
        extra={
            "utils.py": "X = 1\n",
            "tools.py": "def helper(): pass\n",
            "agent.py": "Y = 2\n",
            "browser.py": "Z = 3\n",
            # Unimported skipped dirs are ignored
            "tests/test_ok.py": "import run_agent\n",
            "vendor/unused.py": "import run_agent\n",
        },
    )
    assert admission.sdk_issues(siblings) == []

    # Importing a submodule of a core package that does NOT exist locally IS flagged
    sub_core = _make_plugin(
        tmp_path / "sub_core",
        init=_SDK + "from utils.files import atomic_write_bytes\n",
        extra={"utils.py": "X = 1\n"},
    )
    assert any("utils.files.atomic_write_bytes" in i for i in admission.sdk_issues(sub_core))

    # Relative-import closure follows into tests/, test/, test_*.py, vendor/, _vendor/
    for target_file, imp in (
        ("tests/helper.py", "from .tests import helper\n"),
        ("test/helper.py", "from .test.helper import x\n"),
        ("test_impl.py", "from .test_impl import x\n"),
        ("vendor/shim.py", "from .vendor import shim\n"),
        ("_vendor/shim.py", "from ._vendor import shim\n"),
    ):
        smuggle = _make_plugin(
            tmp_path / f"smuggle_{target_file.replace('/', '_')}",
            init=_SDK + imp,
            extra={target_file: "import run_agent\nx = 1\n"},
        )
        assert any("run_agent" in i for i in admission.sdk_issues(smuggle)), target_file

    # Relative import escaping above plugin root is rejected
    escape = _make_plugin(
        tmp_path / "escape",
        init=_SDK + "from .. import something\n",
        extra={"sub/mod.py": "from ...agent import secret_scope\n"},
    )
    esc_text = "\n".join(admission.sdk_issues(escape))
    assert "escapes plugin root" in esc_text
    assert "sub/mod.py:1" in esc_text

    # Wildcard import from .dashboard pulls dashboard/plugin_api.py into scope
    dash_star = _make_plugin(
        tmp_path / "dash_star",
        init=_SDK + "from .dashboard import *\n",
        extra={"dashboard/plugin_api.py": "import run_agent\n"},
    )
    assert any("dashboard/plugin_api.py:1 run_agent" in i for i in admission.sdk_issues(dash_star))


def test_forbidden_sdk_package_dependency_and_malformed_files(tmp_path: Path) -> None:
    # python_dependencies & pyproject.toml cannot depend on nous-hermes-plugin-sdk
    dep_yaml = _make_plugin(
        tmp_path / "dep_yaml",
        manifest="name: demo\npython_dependencies:\n  - httpx>=0.27\n  - nous_hermes_plugin_sdk>=0.1\n",
    )
    assert any("nous_hermes_plugin_sdk" in i for i in admission.sdk_issues(dep_yaml))

    dep_toml = _make_plugin(
        tmp_path / "dep_toml",
        extra={"pyproject.toml": '[project]\nname = "demo"\ndependencies = ["nous-hermes-plugin-sdk==1.0.0"]\n'},
    )
    assert any("nous-hermes-plugin-sdk" in i for i in admission.sdk_issues(dep_toml))

    # declares_sdk handles non-UTF-8 and SyntaxError gracefully without crashing
    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "plugin.yaml").write_bytes(b"name: caf\xe9\n")
    (bad_utf8 / "__init__.py").write_bytes(b"\xff\xfe\x00")
    assert admission.declares_sdk(bad_utf8) is False
    issues = admission.sdk_issues(bad_utf8)
    assert any("plugin.yaml:1" in i for i in issues)
    assert any("cannot inspect" in i for i in issues)

    bad_syntax = _make_plugin(tmp_path / "bad_syntax", init="def broken(:\n")
    assert admission.declares_sdk(bad_syntax) is False
    assert admission.sdk_issues(bad_syntax)

    # Stdlib YAML fallback parses block lists, zero-indent block lists, flow lists, multiline flow lists, JSON, and flow mappings
    assert admission._parse_yaml_lists_stdlib("provides_hooks:\n  - kanban_task_claimed  # c\n")["provides_hooks"] == ["kanban_task_claimed"]
    zero_indent = (
        "name: demo\n"
        "other:\n"
        "- ignored\n"
        "provides_hooks:\n"
        "-\n"
        "- on_stream_delta  # inline comment\n"
        "- 'kanban_task_claimed'\n"
        "python_dependencies:\n"
        "- nous-hermes-plugin-sdk\n"
        "---\n"
        "- after_doc_sep\n"
    )
    parsed_zero = admission._parse_yaml_lists_stdlib(zero_indent)
    assert parsed_zero["provides_hooks"] == ["on_stream_delta", "kanban_task_claimed"]
    assert parsed_zero["python_dependencies"] == ["nous-hermes-plugin-sdk"]
    assert admission._parse_yaml_lists_stdlib("provides_hooks: [on_stream_start, 'on_stream_end']\n")["provides_hooks"] == ["on_stream_start", "on_stream_end"]
    assert admission._parse_yaml_lists_stdlib("provides_hooks: [\n  on_stream_delta,\n]\n")["provides_hooks"] == ["on_stream_delta"]
    assert admission._parse_yaml_lists_stdlib('{"python_dependencies": ["nous-hermes-plugin-sdk"]}')["python_dependencies"] == ["nous-hermes-plugin-sdk"]
    assert admission._parse_yaml_lists_stdlib("{kind: platform, provides_hooks: [kanban_task_blocked]}")["provides_hooks"] == ["kanban_task_blocked"]


def test_stdlib_fallback_rejects_zero_indent_manifest_without_hermes_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = _make_plugin(
        tmp_path / "zero_indent",
        manifest=(
            "name: demo\n"
            "provides_hooks:\n"
            "- on_stream_delta\n"
            "python_dependencies:\n"
            "- nous-hermes-plugin-sdk\n"
        ),
    )
    monkeypatch.setitem(sys.modules, "hermes_yaml", None)
    issues = admission.sdk_issues(plugin)
    text = "\n".join(issues)
    assert "deprecated hook 'on_stream_delta'" in text, text
    assert "forbidden dependency 'nous-hermes-plugin-sdk'" in text, text
