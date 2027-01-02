"""SDK plugins use the same discovery, visibility checks and tool dispatch as native plugins."""

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import auxiliary_client
from agent.runtime_scope import bind_state, scope_for_profile
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from tools.calls import handle_function_call
from tools.registry import invalidate_check_fn_cache, registry


@pytest.mark.parametrize("child_first", [False, True])
def test_cli_parent_cannot_take_positionals(child_first):
    from hermes_sdk import CliArgument, Plugin

    def declare(plugin, child):
        name = "yard show" if child else "yard"
        args = () if child else (CliArgument("name"),)
        plugin.cli_command(name, arguments=args)(lambda ctx, args: None)

    plugin, group = Plugin(), Plugin()
    declare(plugin, child_first)
    with pytest.raises(ValueError, match="positional"):
        declare(plugin, not child_first)
    declare(group, not child_first)
    with pytest.raises(ValueError, match="positional"):
        plugin.include(group)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_sdk_tool_visibility_and_dispatch(
    tmp_path: Path, monkeypatch, caplog, mode: str
) -> None:
    home = tmp_path / "home"
    folder = home / "plugins" / "packing"
    folder.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [packing]\n  isolation: {mode}\n"
    )
    (folder / "plugin.yaml").write_text(
        "name: packing\nversion: 1.0.0\ndescription: Packing test\nprovides_tools: [register, pack_items, label_box, observe_box]\n"
    )
    (folder / "__init__.py").write_text("""
from pathlib import Path
from typing import Annotated, Literal, Optional, TYPE_CHECKING
from pydantic import Field
from hermes_sdk import Plugin, Services, ToolCall, ToolError, ToolParams

if TYPE_CHECKING:
    from typing import Any

plugin = Plugin()

def ready(services: Services) -> bool:
    return services.settings.get("owner") is not None

@plugin.tool
def register(ctx: ToolCall, owner: str) -> "Any":
    ctx.services.settings.set("owner", owner)
    receipt = ctx.services.media_dir("audio") / "owner.txt"
    receipt.write_text(owner)
    return f"Registered {owner} MEDIA:{receipt}"

class Items(ToolParams, extra="ignore"):
    sizes: list[Literal["s", "m"]] = Field(alias="size")
    notes: Optional[dict[str, int]] = None
    gain: Annotated[float, Field(gt=0, description="Scale factor above zero")] = 1

@plugin.tool(available=ready, toolset="warehouse", emoji="box", requires_env=("PACKING_ZONE",), summary="Pack a box")
def pack_items(ctx: ToolCall, items: Items) -> dict:
    "Pack these items in a box using the supplied dimensions."
    Path(__file__).with_name("packed").write_text(ctx.session_id)
    return {"session": ctx.session_id, "size": items.sizes, "gain": items.gain, "notes": items.notes}

def label_box(text: str) -> str | ToolError:
    if text == "fail":
        return ToolError("Labels cannot say fail", {"reason": "reserved"})
    return text

plugin.tool(label_box, available=ready)

@plugin.tool(available=ready)
def observe_box() -> dict:
    return {"_multimodal": True, "content": [
        {"type": "text", "text": "Box image"},
        {"type": "image_url", "image_url": {"url": (
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAA"
            "DElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        )}},
    ], "text_summary": "Box image"}
""")
    report = validate_plugin_dir(folder)
    assert report.ok and not report.warnings, report.to_dict()
    names = {"register", "pack_items", "label_box", "observe_box"}
    plugins.discover_plugins(force=True)
    try:
        assert [d["function"]["name"] for d in registry.get_definitions(names)] == [
            "register"
        ]
        receipt = home / "cache" / "generated" / "audio" / "owner.txt"
        assert (
            handle_function_call("register", {"owner": "Ada"})
            == f"Registered Ada MEDIA:{receipt}"
        )
        assert receipt.read_text() == "Ada"
        invalidate_check_fn_cache()
        definitions = {
            d["function"]["name"]: d["function"]["parameters"]
            for d in registry.get_definitions(names)
        }
        assert definitions.keys() == names
        assert registry.get_tool_names_for_toolset("warehouse") == ["pack_items"]
        assert registry.get_toolset_for_tool("label_box") == "packing"
        entry = registry.get_entry("pack_items")
        assert entry and (entry.emoji, entry.requires_env) == ("box", ["PACKING_ZONE"])
        schema = definitions["pack_items"]
        packed = registry.get_entry("pack_items")
        assert packed and packed.description == "Pack a box"
        assert packed.schema["description"] == "Pack these items in a box using the supplied dimensions."
        assert schema["required"] == ["size"] and set(schema["properties"]) == {
            "size",
            "gain",
            "notes",
        }
        assert schema["properties"]["size"]["items"]["enum"] == ["s", "m"]
        assert schema["properties"]["gain"]["default"] == 1
        assert (
            handle_function_call("label_box", {"text": '{"status":"ok"}'})
            == '{"status":"ok"}'
        )
        assert json.loads(handle_function_call("label_box", {"text": "fail"})) == {
            "error": "Labels cannot say fail",
            "reason": "reserved",
        }
        image = registry.dispatch("observe_box", {})
        assert image == {"_multimodal": True, "content": [
            {"type": "text", "text": "Box image"},
            {"type": "image_url", "image_url": {"url": (
                "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAA"
                "DElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
            )}},
        ], "text_summary": "Box image"}
        unknown = handle_function_call("label_box", {"text": "ok", "old_hint": "fold"})
        failure = json.loads(unknown)
        assert "error" in failure and failure["error_type"] == "invalid_arguments"
        caplog.set_level(logging.DEBUG)
        for bad, problem in (
            (
                {"gain": "0.5"},
                "gain: Input should be a valid number (Scale factor above zero); got str '0.5'",
            ),
            (
                {"gain": 0},
                "gain: Input should be greater than 0 (Scale factor above zero); got int 0",
            ),
            (
                {"notes": {"a": True}},
                "notes.a: Input should be a valid integer; got bool True",
            ),
            ({"size": ["xl"]}, "size.0: Input should be 's' or 'm'; got str 'xl'"),
            ({"ctx": "spoof"}, "ctx: supplied by Hermes"),
        ):
            failed = json.loads(
                handle_function_call("pack_items", {"size": ["m"], **bad})
            )
            assert failed == {
                "error": f"pack_items: invalid arguments. {problem}. The tool was NOT invoked.",
                "error_type": "invalid_arguments",
            }
        assert not (folder / "packed").exists()
        assert not [
            r
            for r in caplog.records
            if r.exc_info or "dispatch error" in r.getMessage()
        ]
        packed = handle_function_call(
            "pack_items", {"size": ["m"], "old_hint": "fold"}, session_id="a"
        )
        assert json.loads(packed) == {
            "session": "a",
            "size": ["m"],
            "gain": 1,
            "notes": None,
        }
    finally:
        plugins.get_plugin_manager().unload("packing")
    assert not registry.get_tool_names_for_toolset("warehouse")
    assert not registry.get_definitions(names)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_setup_is_not_inspection_and_failed_setup_releases_resources(
    tmp_path, monkeypatch, mode
):
    folder = tmp_path / "plugins" / "reporter"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    bundled = tmp_path / "empty"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    (folder / "plugin.yaml").write_text(
        "name: reporter\nversion: 1.0.0\ndescription: Reporter\nprovides_tools: [report_total]\n"
    )
    (folder / "__init__.py").write_text("""
from pathlib import Path
from hermes_sdk import Plugin, SetupContext

feature = Plugin()
@feature.tool
def report_total() -> str:
    return 'ready'

plugin = Plugin()
plugin.include(feature)

@plugin.setup
def start(ctx: SetupContext):
    root = Path(__file__).parent
    def record(event):
        with (root / 'log').open('a') as f:
            print(event, file=f)
    record('start')
    ctx.on_cleanup(lambda: record('release'))
    if not (root / 'enabled').exists():
        raise ValueError('missing resource')
    return lambda: record('stop')
""")
    assert validate_plugin_dir(folder).ok
    log = folder / "log"
    assert not log.exists()
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [reporter]\n  isolation: {mode}\n"
    )
    plugins.discover_plugins(force=True)
    assert not registry.get_definitions({"report_total"})
    assert log.read_text().splitlines() == ["start", "release"]
    (folder / "enabled").touch()
    plugins.discover_plugins(force=True)
    try:
        assert handle_function_call("report_total", {}) == "ready"
    finally:
        plugins.get_plugin_manager().unload("reporter")
    assert log.read_text().splitlines() == [
        "start",
        "release",
        "start",
        "stop",
        "release",
    ]


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_services_follow_the_profile_even_when_session_ids_match(
    tmp_path, monkeypatch, mode
):
    home = tmp_path / "home"
    profiles = {"alpha": home, "bravo": home / "profiles" / "bravo"}
    monkeypatch.setenv("HERMES_HOME", str(home))
    bundled = tmp_path / "empty"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))

    def complete(**request):
        assert request["task"] == "label_vision"
        assert request["temperature"] == 0.25 and request["timeout"] == 30
        assert request["max_tokens"] == 11
        text = request["messages"][0]["content"].upper()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )

    monkeypatch.setattr(auxiliary_client, "call_llm", complete)
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("tts:\n  provider: example\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    for owner, root in profiles.items():
        folder = root / "plugins" / "labels"
        folder.mkdir(parents=True)
        (root / "workspace").mkdir()
        (root / "config.yaml").write_text(
            f"security:\n  website_blocklist:\n    enabled: true\n    domains: [{owner}.invalid]\n"
            f"plugins:\n  enabled: [labels]\n  isolation: {mode}\n  labels:\n    enabled: false\n    owner: stale\n    path: {owner}\n  entries:\n    labels:\n      settings:\n        owner: {owner}\n"
        )
        (folder / "plugin.yaml").write_text(
            "name: labels\nversion: 1.0.0\ndescription: Label printer\n"
            "optional_env: [LABEL_STYLE]\nprovides_tools: [print_label]\n"
        )
        (folder / "__init__.py").write_text("""
import os
from hermes_sdk import Plugin, ToolCall, middleware

plugin = Plugin()
plugin.auxiliary_task('label_vision', display_name='Read labels', description='Inspect a label', inherit_from='vision')

@plugin.middleware(middleware.tool_request)
def label_owner(ctx, event):
    if event.tool_name == "print_label":
        return middleware.ReplaceArgs({**event.args, "profile": ctx.services.settings.get("owner")})

@plugin.tool
def print_label(ctx: ToolCall, text: str, profile: str = "") -> dict:
    services = ctx.services
    assert profile == services.settings.get("owner")
    owner = services.settings.get('owner')
    assert services.settings.get('enabled', True) is False
    assert services.settings.get('path') == owner
    assert services.profile_home == services.data_dir.parent.parent
    previous = services.settings.get('last')
    services.settings.set('last', text)
    services.data_dir.mkdir(parents=True, exist_ok=True)
    (services.data_dir / 'label').write_text(text)
    try:
        services.secrets.get('NOT_DECLARED')
    except ValueError:
        pass
    else:
        raise AssertionError('undeclared secret read must raise ValueError')
    assert services.policy.version(), 'release'
    assert services.policy.is_managed('tts.provider'), 'leaf'
    assert services.policy.is_managed('tts') and not services.policy.is_managed('tts.voice'), 'subtree'
    block = services.policy.check_navigation('https://' + owner + '.invalid/')
    assert block['error'] and block['rule'] == owner + '.invalid', block
    assert services.policy.check_navigation('https://example.invalid/é')['url'].endswith('/%C3%A9')
    assert services.redaction.redact_registered('plain') == 'plain'
    path = services.media_dir('audio') / 'preview.wav'
    assert services.policy.cache_path(str(path)) == '/root/.hermes/cache/generated/audio/preview.wav'
    clean = services.redaction.redact('https://example.invalid/?token=example-marker')
    assert 'example.invalid' in clean and 'example-marker' not in clean
    reply = services.llm.complete(
        [{'role': 'user', 'content': text}], task='label_vision', purpose='read_label',
        max_tokens=11, temperature=0.25, timeout=30,
    )
    return dict(owner=owner, previous=previous, style=services.secrets.get('LABEL_STYLE'),
                location=services.secrets.location(),
                session=ctx.session.session_id, task=ctx.task_id, cwd=ctx.session.cwd, surface=ctx.session.surface,
                path=str(services.data_dir), reply=reply, pid=os.getpid())
""")

    def scope(owner):
        return bind_state(
            scope_for_profile(profiles[owner]),
            secrets={"LABEL_STYLE": owner + "-style"},
            terminal=False,
        )

    try:
        for owner in profiles:
            with scope(owner):
                plugins.discover_plugins(force=True)
        for owner, text, previous in [
            ("alpha", "one", None),
            ("bravo", "two", None),
            ("alpha", "three", "one"),
        ]:
            root = profiles[owner]
            workspace = root / "workspace"
            with scope(owner):
                task = None if text == "one" else f"job-{text}"
                tokens = set_session_vars(
                    platform="tui", session_id="same", cwd=str(workspace)
                )
                try:
                    value = json.loads(
                        handle_function_call(
                            "print_label",
                            {"text": text},
                            session_id="same",
                            task_id=task,
                        )
                    )
                finally:
                    clear_session_vars(tokens)
            assert "error" not in value, value
            assert (value.pop("pid") != os.getpid()) == (mode == "host")
            path = Path(value.pop("path"))
            assert path == root / "plugin-data" / "labels"
            assert (path / "label").read_text() == text
            location = value.pop("location")
            assert Path(location).expanduser() == root / ".env"
            assert value == dict(
                owner=owner,
                previous=previous,
                style=owner + "-style",
                session="same",
                task=task,
                cwd=str(workspace),
                surface="tui",
                reply=text.upper(),
            )
    finally:
        for owner in profiles:
            with scope(owner):
                plugins.get_plugin_manager().unload("labels")


def test_provider_profile_import_does_not_trigger_agent_metadata_cycle() -> None:
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from hermes_sdk import Plugin\n"
        "from hermes_sdk.providers import ProviderProfile\n"
        "assert 'agent.model_metadata' not in sys.modules\n"
        "assert 'agent.memory_provider' not in sys.modules\n"
        "p = Plugin()\n"
        "p.provider(ProviderProfile(name='lazy_cycle_probe'))\n"
        "assert 'agent.model_metadata' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
