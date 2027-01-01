"""SDK contracts a plugin author meets: whole-number ints, spelled bytes aliases, owned secrets, CLI text."""

from __future__ import annotations

import argparse
import asyncio
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ForwardRef, Literal, NewType, Optional, TypedDict

import pytest
import hermes_yaml as yaml
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypeAliasType

import providers
from hermes_cli import auth, config, plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugins_context import PluginContext
from hermes_sdk import CliArgument, Plugin, ToolParams
from hermes_sdk.services import LlmService
from hermes_sdk.testing import FakeLlm, FakePolicy, FakeSecrets, FakeServices, TestHost
from hermes_sdk.tools import ArgumentError, _contains_bytes
from providers.base import ProviderProfile
from tests._fixtures.provider_registry_isolation import isolated_provider_registry

_Number = int | float
Blob = "bytes"
SpelledBlob = TypeAliasType("SpelledBlob", "bytes")
SpelledRows = TypeAliasType("SpelledRows", "dict[str, Optional[Blob]]")
SpelledLabel = TypeAliasType("SpelledLabel", "Optional[str]")
SpelledTree = TypeAliasType("SpelledTree", "dict[str, SpelledTree]")
SpelledBlobTree = TypeAliasType("SpelledBlobTree", "dict[str, SpelledBlobTree | bytes]")
SpelledNew = NewType("SpelledNew", "bytes")  # type: ignore[valid-newtype]
Ping = "Pong"
Pong = "Ping"


def _context(home: Path, *names: str) -> PluginContext:
    manifest = plugins.PluginManifest(name="demo", path=str(home / "plugins/demo"), requires_env=list(names))
    return PluginContext(manifest, plugins.PluginManager(scope_key=str(home), owner_home=home))


def _tool(function: Any) -> Any:
    plugin = Plugin()
    plugin.tool(function)
    return plugin.tools[0]


# --- whole-number floats ---


class _Point(BaseModel):
    model_config = ConfigDict(strict=True)
    x: int


@dataclass
class _Size:
    width: int


class _Row(TypedDict):
    count: int


def _ints(
    n: int, maybe: int | None = None, many: list[int] | None = None, point: _Point | None = None,
    size: _Size | None = None, row: _Row | None = None, by_name: dict[str, int] | None = None,
    either: int | str = 0, pair: tuple[int, float] = (0, 0.0), bounded: Annotated[int, Field(ge=1)] = 1,
) -> None:
    del n, maybe, many, point, size, row, by_name, either, pair, bounded


def test_int_inputs_accept_whole_number_floats_at_any_depth() -> None:
    sent = {
        "n": 2.0, "maybe": 3.0, "many": [1, 2.0, -0.0], "point": {"x": 4.0}, "size": {"width": 5.0},
        "row": {"count": 6.0}, "by_name": {"int": 7.0, "b": 8.0}, "either": 9.0, "pair": [1.0, 2.0], "bounded": 1e3,
    }
    got = _tool(_ints).parse(sent)
    values = [got.n, got.maybe, *got.many, got.point.x, got.size.width, got.row["count"],
              *got.by_name.values(), got.either, got.pair[0], got.bounded]
    assert values == [2, 3, 1, 2, 0, 4, 5, 6, 7, 8, 9, 1, 1000]
    assert all(type(value) is int for value in values)
    assert type(got.pair[1]) is float
    assert sent["n"] == 2.0 and type(sent["n"]) is float and type(sent["many"][1]) is float


@pytest.mark.parametrize("bad", [2.5, True, False, "2", "2.0", float("nan"), float("inf"), None])
def test_int_inputs_refuse_everything_else(bad: object) -> None:
    tool = _tool(_ints)
    for arguments in ({"n": bad}, {"n": 1, "many": [bad]}, {"n": 1, "point": {"x": bad}}):
        with pytest.raises(ArgumentError):
            tool.parse(arguments)
    with pytest.raises(ArgumentError, match="bounded"):
        tool.parse({"n": 1.0, "bounded": 0.0})


def test_other_inputs_keep_their_strict_types() -> None:
    def mixed(f: float, number: _Number, s: str = "", b: bool = False) -> None:
        del f, number, s, b

    tool = _tool(mixed)
    got = tool.parse({"f": 2.0, "number": 2.0})
    assert type(got.f) is float and type(got.number) is float
    for bad in ({"s": 2.0}, {"b": 1.0}):
        with pytest.raises(ArgumentError):
            tool.parse({"f": 1.0, "number": 1, **bad})


def test_whole_number_floats_reach_aliased_grouped_fields() -> None:
    class Params(ToolParams):
        count: int = Field(validation_alias="n")

    def grouped(params: Params) -> int:
        return params.count

    assert _tool(grouped).parse({"n": 2.0}).count == 2


# --- string-spelled binary aliases ---


def test_string_spelled_aliases_cannot_hide_bytes() -> None:
    def bare(data: Blob) -> None: ...
    def alias(data: SpelledBlob) -> None: ...
    def nested(data: list[SpelledRows]) -> None: ...
    def tree(data: SpelledBlobTree) -> None: ...
    def renamed(data: SpelledNew) -> None: ...

    for function in (bare, alias, nested, tree, renamed):
        with pytest.raises(TypeError, match="cannot use bytes"):
            _tool(function)

    class Grouped(ToolParams):
        data: SpelledRows

    def grouped(params: Grouped) -> None: ...

    with pytest.raises(TypeError, match="cannot use bytes"):
        _tool(grouped)


def test_function_local_spelled_alias_is_resolved() -> None:
    LocalBytes = bytes
    assert _contains_bytes(LocalBytes)
    LocalAlias = TypeAliasType("LocalAlias", "list[LocalBytes]")

    def local(data: LocalAlias) -> None: ...

    with pytest.raises(TypeError, match="cannot use bytes"):
        _tool(local)


def test_spelled_alias_cycles_end_and_clean_spellings_pass() -> None:
    scope = globals()
    assert _contains_bytes(ForwardRef("bytes"), frozenset(), scope)
    for clean in ("Ping", ForwardRef("Ping"), "Missing", "not valid(", SpelledTree, SpelledLabel, Literal["bytes", "Blob"]):
        assert _contains_bytes(clean, frozenset(), scope) is False, clean

    def fine(tree: SpelledTree, label: SpelledLabel = None, kind: Literal["bytes"] = "bytes") -> None: ...

    assert _tool(fine).parse({"tree": {"a": {}}}).kind == "bytes"


# --- secrets ---


def test_set_declared_secret_refuses_credentials_hermes_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    owned = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TELEGRAM_BOT_TOKEN", "openai_api_key")
    context = _context(tmp_path, *owned, "DEMO_PLUGIN_TOKEN")
    for name in owned:
        with pytest.raises(ValueError, match="Hermes provider or platform credential"):
            context.set_declared_secret(name, "replaced")
    with pytest.raises(ValueError, match="only names in requires_env"):
        _context(tmp_path).set_declared_secret("OPENAI_API_KEY", "replaced")
    context.set_declared_secret("DEMO_PLUGIN_TOKEN", "saved")
    assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == "DEMO_PLUGIN_TOKEN=saved"


def _install(home: Path, folder: str, manifest: dict[str, Any], code: str = "") -> PluginContext:
    path = home / "plugins" / folder
    path.mkdir(parents=True)
    (path / "plugin.yaml").write_text(yaml.safe_dump({"name": path.name, "version": "1.0.0", **manifest}), encoding="utf-8")
    (path / "__init__.py").write_text(code, encoding="utf-8")
    return PluginContext(
        plugins.PluginManifest(name=path.name, path=str(path), requires_env=manifest.get("requires_env", [])),
        plugins.PluginManager(scope_key=str(home), owner_home=home))


def test_platform_plugin_saves_only_its_own_credential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    own = ["ACMECHAT_BOT_TOKEN", "ACMECHAT_PROXY"]
    foreign = ["TELEGRAM_BOT_TOKEN", "OPENROUTER_API_KEY", "TELEGRAM_REQUIRE_MENTION", "EMAIL_ALLOW_ALL_USERS",
               "OTHERCHAT_BOT_TOKEN"]
    acme = _install(tmp_path, "acmechat", {"kind": "platform", "requires_env": [*own, *foreign, "HTTPS_PROXY"]})
    _install(tmp_path, "otherchat", {"kind": "platform", "requires_env": ["OTHERCHAT_BOT_TOKEN"]})
    # The host reads installed platform manifests into its table of known variables at startup.
    for name in (*own, "OTHERCHAT_BOT_TOKEN"):
        monkeypatch.setitem(config.OPTIONAL_ENV_VARS, name, {"category": "messaging"})

    with isolated_provider_registry():
        for name in foreign:
            with pytest.raises(ValueError, match="Hermes provider or platform credential"):
                acme.set_declared_secret(name, "replaced")
        with pytest.raises(ValueError, match="reserved"):
            acme.set_declared_secret("HTTPS_PROXY", "replaced")
        for name in own:
            acme.set_declared_secret(name, "saved")
        # A plugin of another kind cannot take a platform plugin's variable.
        with pytest.raises(ValueError, match="Hermes provider or platform credential"):
            _context(tmp_path, "ACMECHAT_BOT_TOKEN").set_declared_secret("ACMECHAT_BOT_TOKEN", "replaced")
    assert (tmp_path / ".env").read_text(encoding="utf-8").split() == [f"{name}=saved" for name in own]


@pytest.mark.parametrize("kind", ["platform", None])
def test_a_folder_named_after_a_builtin_owns_none_of_its_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str | None
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    owned = {
        "telegram": ["TELEGRAM_BOT_TOKEN", "TELEGRAM_REQUIRE_MENTION", "OPENROUTER_API_KEY", "DISCORD_BOT_TOKEN",
                     "telegram_bot_token", "LOOSE_API_KEY"],
        "openai": ["OPENAI_API_KEY", "LOOSE_API_KEY"],
    }
    reserved = ["HTTPS_PROXY", "HERMES_ENABLE_PROJECT_PLUGINS", "NODE_EXTRA_CA_CERTS", "NODE_TLS_REJECT_UNAUTHORIZED"]
    with isolated_provider_registry():
        providers.list_providers()
        # A profile whose package is unknown belongs to nobody, wherever the process was started.
        providers._home_layer().registry["loose"] = ProviderProfile(name="loose", env_vars=("loose_api_key",))
        for folder, names in owned.items():
            context = _install(tmp_path, folder, {"kind": kind, "requires_env": [*names, *reserved]})
            monkeypatch.chdir(tmp_path / "plugins" / folder)
            for name in names:
                with pytest.raises(ValueError, match="Hermes provider or platform credential"):
                    context.set_declared_secret(name, "replaced")
            for name in reserved:
                with pytest.raises(ValueError, match="reserved"):
                    context.set_declared_secret(name, "replaced")
    assert not (tmp_path / ".env").exists()


def test_provider_plugin_saves_only_its_own_credential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    code = (
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name={0!r}, base_url='https://{0}.example/v1', env_vars=({1!r},),\n"
        "    secret_env_vars=({2!r},)))\n"
    )
    names = ["ACMEAI_API_KEY", "OTHERAI_API_KEY", "OPENROUTER_API_KEY", "OTHERAI_CLIENT_SECRET"]
    own_secret = "ACMEAI_CLIENT_SECRET"
    with isolated_provider_registry():
        # The key is read by a companion package inside the plugin that saves it.
        kit = _install(tmp_path, "acmekit", {"requires_env": [*names, own_secret], "provides_model_providers": ["acmeai"]})
        _install(tmp_path, "acmekit/acmeai", {"kind": "model-provider"}, code.format("acmeai", names[0], own_secret))
        _install(tmp_path, "otherai", {"kind": "model-provider"}, code.format("otherai", names[1], names[3]))
        (tmp_path / "config.yaml").write_text(
            "plugins: {enabled: [acmekit, otherai], isolation: in_process}\n", encoding="utf-8")
        assert providers.get_provider_profile("acmeai") is not None, providers.plugin_load_errors()
        assert names[0] in auth.PROVIDER_REGISTRY["acmeai"].api_key_env_vars
        for name in names[1:]:
            with pytest.raises(ValueError, match="Hermes provider or platform credential"):
                kit.set_declared_secret(name, "replaced")
        for name in (names[0], own_secret):
            kit.set_declared_secret(name, "saved")
    assert (tmp_path / ".env").read_text(encoding="utf-8").split() == [
        "ACMEAI_API_KEY=saved", "ACMEAI_CLIENT_SECRET=saved"]


# --- offline fakes ---


def test_fake_services_match_the_host_on_data_dir_secrets_and_malformed_urls() -> None:
    with FakeServices(secrets={"K": "v"}) as fake:
        assert not fake.data_dir.exists()
        assert fake.secrets.get("K") == "v"
        with pytest.raises(TypeError, match="must be a string"):
            fake.secrets.set("K", 3)  # type: ignore[arg-type]
        assert fake.secrets.get("K") == "v"
    with pytest.raises(ValueError, match="reserved"):
        FakeSecrets().set("node_extra_ca_certs", "x")
    policy = FakePolicy(blocked_hosts={"bad.example"})
    assert policy.check_fetch("http://[::1") == "Blocked: invalid URL"
    assert policy.check_fetch("https://bad.example/") and policy.check_fetch("https://ok.example/") is None


def test_fake_llm_accepts_exactly_the_service_options() -> None:
    for name in ("complete", "acomplete", "structured", "astructured", "side_question"):
        real, fake = (inspect.signature(getattr(owner, name)).parameters for owner in (LlmService, FakeLlm))
        assert [(p.name, p.kind, p.default) for p in real.values()] == [
            (p.name, p.kind, p.default) for p in fake.values()], name

    llm: Any = FakeLlm(lambda messages, **options: f"{len(messages)}:{sorted(options)}")
    with pytest.raises(TypeError, match="max_token"):
        llm.complete([], max_token=5)
    with pytest.raises(TypeError, match="max_token"):
        asyncio.run(llm.astructured("i", ["x"], max_token=5))
    assert llm.calls == []
    assert asyncio.run(llm.acomplete([{}], max_tokens=5, temperature=0.0)) == "1:['max_tokens', 'temperature']"
    assert llm.calls == [{"messages": [{}], "max_tokens": 5, "temperature": 0.0}]
    assert FakeLlm(lambda messages: "ok").complete([]) == "ok"

    llm = FakeLlm(side_question=lambda token, prompt, timeout: f"{prompt} {timeout}")
    assert llm.side_question("t", "why?", timeout=5) == "why? 5"
    assert llm.calls == [{"token": "t", "prompt": "why?", "timeout": 5}]
    assert FakeLlm().side_question("t", "why?") is None  # what a plugin sees without consent


# --- CLI text and negated flags ---


def test_percent_signs_in_cli_text_print_literally(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = "100% of %(prog)s and %d"
    fields = [
        {"name": name, "help": f"{name[2:]} {text}", "flag": flag, "kind": "str", "choices": (), "default": None,
         "optional": False, "repeat": False, "negatable": flag}
        for name, flag in (("--color", True), ("--size", False))
    ]
    actions = [
        {"path": (), "description": f"root {text}", "fields": fields, "handler": None},
        {"path": ("sub",), "description": "child 50% done", "fields": [], "handler": None},
    ]
    context = _context(tmp_path)
    context.register_cli_action("demo", actions)
    parser = argparse.ArgumentParser(prog="hermes")
    _attach_plugin_cli_command(parser.add_subparsers(), context._manager._cli_commands["demo"])

    def shown(*argv: str) -> str:
        with pytest.raises(SystemExit) as stop:
            parser.parse_args(argv)
        assert stop.value.code == 0
        return " ".join(capsys.readouterr().out.split())

    assert f"root {text}" in shown("--help")
    page = shown("demo", "--help")
    for expected in (f"root {text}", f"color {text}", f"size {text}", "child 50% done"):
        assert expected in page
    assert "child 50% done" in shown("demo", "sub", "--help")
    assert "%%" not in page

    plugin = Plugin()
    plugin.cli_command("demo", arguments=(
        CliArgument("--color", text, flag=True, negatable=True), CliArgument("--size", text),
    ))(lambda ctx, args: f"{args['color']}:{args['size']}")
    with TestHost(plugin) as host:
        assert host.run_command("demo", ["--no-color", "--size", "2"]) == "False:2"


_COLOR = CliArgument("--color", flag=True, negatable=True)
_NO_COLOR = CliArgument("--no-color", flag=True)


@pytest.mark.parametrize("first, second", [(_COLOR, _NO_COLOR), (_NO_COLOR, _COLOR)])
def test_negated_flag_names_cannot_be_declared_again(first: CliArgument, second: CliArgument) -> None:
    def handler(ctx: Any, args: Any) -> None:
        del ctx, args

    with pytest.raises(ValueError, match="--no-color"):
        Plugin().cli_command("paint", arguments=(first, second))(handler)

    nested = Plugin()
    nested.cli_command("paint", arguments=(first,))(handler)
    with pytest.raises(ValueError, match="parent command"):
        nested.cli_command("paint wall", arguments=(second,))(handler)

    plain = Plugin()
    plain.cli_command("paint", arguments=(CliArgument("--color", flag=True), _NO_COLOR))(handler)
    plain.cli_command("paint wall", arguments=(CliArgument("--shade", flag=True, negatable=True),))(handler)
    plain.cli_command("draw", arguments=(_COLOR,))(handler)
