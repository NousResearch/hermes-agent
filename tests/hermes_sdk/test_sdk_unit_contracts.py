"""Unit contract tests for ``hermes_sdk`` API guarantees, typing hygiene, and ``TestHost``.

Covers PR #172688 salvage fixes:
- ``CliArgument`` docstring and ``__post_init__`` validation
- ``tools.py`` strict-mode coercion (``StrEnum``/``Enum``/``tuple``/``set``/``frozenset``),
  primitive strictness, ``validation_alias`` hints, non-mapping arguments guard,
  local ``ToolParams`` under ``from __future__ import annotations``, nested model defaults,
  and optional-parameter ``availability_check``
- ``Plugin.owns()`` coverage for ``_models`` and ``tool.available``
- ``projection.py`` DAG-expansion protection, cycle rejection, and ``NaN``/``Inf`` rejection
- ``hooks.py`` deprecation metadata, ``DEPRECATED_HOOKS``/``ACTIVE_HOOKS``, and docstrings
- ``platform.py`` ``_EXPERIMENTAL_EXPORTS`` and experimental markers
- ``testing.py`` ``TestHost`` and ``FakeServices`` lifecycle and disposal guard
- Python 3.11 AST compatibility and typing hygiene across ``hermes_sdk/``
"""

from __future__ import annotations

import ast
import inspect
import os
import re
import time
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

import pytest
from pydantic import Field

import hermes_sdk
from hermes_cli.plugin_sdk import admission as sdk_admission
from hermes_cli.plugins import VALID_HOOKS
from hermes_sdk import (
    CliArgument,
    CliResult,
    CommandContext,
    HookContext,
    OAuthStatus,
    Plugin,
    Services,
    SetupContext,
    StateService,
    ToolCall,
    ToolError,
    ToolParams,
    commands,
    hooks,
    platform,
    providers,
    services as sdk_services,
    testing,
    tool,
)
from hermes_sdk.hooks import (
    ACTIVE_HOOKS,
    DEPRECATED_HOOKS,
    Hook,
    ModifyArgs,
    ToolBlock,
    ToolProposed,
)
from hermes_sdk.projection import UnrepresentableValue, freeze, thaw
from hermes_sdk.testing import (
    FakeLlm,
    FakeOAuth,
    FakePolicy,
    FakeRedaction,
    FakeServices,
    FakeSettings,
    FakeState,
    TestHost,
)
from hermes_sdk.tools import ArgumentError, availability_check, declare_tool
from scripts import check_plugin_sdk_usage

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_DIR = REPO_ROOT / "hermes_sdk"

EXPECTED_DEPRECATED_HOOKS = frozenset(
    {
        "kanban_task_claimed",
        "kanban_task_completed",
        "kanban_task_blocked",
        "on_kanban_dispatch_tick",
        "on_kanban_task_updated",
        "on_kanban_worker_exited",
        "on_kanban_worker_spawned",
        "on_kanban_worker_stale_claim",
        "on_stream_start",
        "on_stream_delta",
        "on_stream_end",
    }
)


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


class Mode(Enum):
    FAST = "fast"
    SAFE = "safe"


class Code(IntEnum):
    OK = 1
    FAIL = 2


class NestedConfig(ToolParams):
    label: str = "default"
    retries: int = 2
    color: Color = Color.RED


# ---------------------------------------------------------------------------
# 1. commands.py — CliArgument
# ---------------------------------------------------------------------------


def test_cli_argument_docstring_and_validation() -> None:
    doc = CliArgument.__doc__ or ""
    assert "into a tuple" in doc
    assert "into a list" not in doc
    assert "None" in doc
    assert "append" in doc

    assert CliArgument("--tag", repeat=True).default is None
    repeated = CliArgument("--tag", repeat=True, default=("a",))
    assert repeated.default == ("a",)
    assert CliArgument("--tag", repeat=True, choices=("a", "b"), default=("a",)).default == ("a",)
    assert CliArgument("--tag", repeat=True, choices=("a", "b"), default=()).default == ()
    assert CliArgument("--mode", choices=("fast", "slow"), default="fast").default == "fast"
    assert CliArgument("--mode", choices=("fast", "slow"), default=None).default is None

    with pytest.raises(ValueError, match="repeat defaults must be a tuple"):
        CliArgument("--tag", repeat=True, default="base")

    with pytest.raises(ValueError, match="repeat defaults must be a tuple"):
        CliArgument("--count", repeat=True, kind=int, default=1)

    with pytest.raises(ValueError, match="repeat defaults must be a tuple"):
        CliArgument("--tag", repeat=True, default=["base"])  # type: ignore[arg-type,invalid-argument-type]

    with pytest.raises(ValueError, match="repeat"):
        CliArgument("--tag", repeat=False, default=("a", "b"))

    with pytest.raises(ValueError, match="repeat"):
        CliArgument("--verbose", flag=True, repeat=True)

    with pytest.raises(ValueError, match="choices"):
        CliArgument("--mode", choices=("fast", "slow"), default="turbo")

    with pytest.raises(ValueError, match="choices"):
        CliArgument("--tag", repeat=True, choices=("a", "b"), default=("a", "c"))


# ---------------------------------------------------------------------------
# 2. tools.py — strict JSON coercion, aliases, non-mapping, localns, defaults
# ---------------------------------------------------------------------------


def test_tools_strict_coercion_and_primitive_rejections() -> None:
    def paint(
        color: Color,
        mode: Mode = Mode.FAST,
        code: Code = Code.OK,
        tags: tuple[str, ...] = (),
        pair: tuple[Color, int] = (Color.RED, 0),
        items: set[str] = Field(default_factory=set),
        frozen: frozenset[int] = frozenset(),
        weights: set[float] = Field(default_factory=set),
        ratio: float = 1.0,
        count: int = 1,
        optional_color: Color | None = None,
    ) -> dict[str, object]:
        return {
            "color": color,
            "mode": mode,
            "code": code,
            "tags": tags,
            "pair": pair,
            "items": items,
            "frozen": frozen,
            "weights": weights,
            "ratio": ratio,
            "count": count,
            "optional_color": optional_color,
        }

    declared = declare_tool(paint, None, None, "", ())
    parsed = declared.parse(
        {
            "color": "blue",
            "mode": "safe",
            "code": 2,
            "tags": ["a", "b"],
            "pair": ["blue", 3],
            "items": ["x", "y", "x"],
            "frozen": [1, 2],
            "weights": [1, 2.5, 1.0],
            "ratio": 4,
            "count": 7,
            "optional_color": "red",
        }
    )
    out = declared.run(ToolCall("s1"), parsed)
    assert out == {
        "color": Color.BLUE,
        "mode": Mode.SAFE,
        "code": Code.FAIL,
        "tags": ("a", "b"),
        "pair": (Color.BLUE, 3),
        "items": {"x", "y"},
        "frozen": frozenset({1, 2}),
        "weights": {1.0, 2.5},
        "ratio": 4.0,
        "count": 7,
        "optional_color": Color.RED,
    }
    assert isinstance(out, dict) and type(out["ratio"]) is float

    # Reject strict-mode primitive violations, bool/int collisions, and invalid enums/containers.
    for bad in (
        {"color": "red", "count": True},
        {"color": "red", "ratio": False},
        {"color": "red", "ratio": "1.5"},
        {"color": "red", "ratio": float("nan")},
        {"color": "red", "ratio": float("inf")},
        {"color": "red", "ratio": float("-inf")},
        {"color": "red", "ratio": 10**400},
        {"color": "red", "code": True},
        {"color": "green"},
        {"color": "red", "tags": "not-a-list"},
        {"color": "red", "items": "abc"},
        {"color": "red", "frozen": [1, True]},
        {"color": "red", "frozen": [1, 1.0]},
        {"color": "red", "frozen": [True]},
        {"color": "red", "items": [{"unhashable": 1}]},
    ):
        with pytest.raises(ArgumentError, match="invalid arguments"):
            declared.parse(bad)


def test_tools_validation_alias_description_and_non_mapping_arguments() -> None:
    class QueryParams(ToolParams):
        query: str = Field(validation_alias="q", description="search text")

    plugin = Plugin()

    @plugin.tool
    def search(params: QueryParams) -> str:
        return params.query

    declared = plugin.tools[0]
    with pytest.raises(ArgumentError) as missing:
        declared.parse({})
    assert "search text" in str(missing.value)
    assert "q:" in str(missing.value)

    for bad in (None, 123, [], ["ctx"], "x", "ctx"):
        with pytest.raises(ArgumentError) as exc_info:
            declared.parse(bad)  # type: ignore[arg-type]
        assert "invalid arguments" in str(exc_info.value)
        assert "supplied by Hermes" not in str(exc_info.value)


def test_tools_local_toolparams_under_future_annotations_and_nested_defaults() -> None:
    class LocalParams(ToolParams):
        cfg: NestedConfig = NestedConfig()
        limit: Annotated[int, Field(gt=0)] = 5
        tags: tuple[str, ...] = ("base",)
        kind: Literal["a", "b"] = "a"

    plugin = Plugin()

    @plugin.tool
    def run_local(p: LocalParams) -> dict[str, object]:
        return {"label": p.cfg.label, "limit": p.limit, "tags": p.tags}

    declared = plugin.tools[0]
    schema = declared.schema
    assert schema["parameters"]["properties"]["cfg"]["default"] == {
        "label": "default",
        "retries": 2,
        "color": "red",
    }
    assert declared.run(ToolCall("s"), declared.parse({})) == {
        "label": "default",
        "limit": 5,
        "tags": ("base",),
    }
    assert declared.run(
        ToolCall("s"),
        declared.parse({"cfg": {"label": "custom", "color": "blue"}, "tags": ["x"]}),
    ) == {"label": "custom", "limit": 5, "tags": ("x",)}


def test_availability_check_passes_services_to_optional_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[object] = []

    def with_default(services: Services | None = None) -> bool:
        seen.append(services)
        return services is not None

    def with_untyped_default(services=None) -> bool:
        seen.append(services)
        return services is not None

    def with_typed_renamed(svc: Services | None = None) -> bool:
        seen.append(svc)
        return svc is not None

    def zero_arg() -> bool:
        seen.append("zero")
        return True

    def required_arg(services: Services) -> bool:
        seen.append(services)
        return True

    def required_renamed(svc: Services) -> bool:
        seen.append(svc)
        return True

    def variadic(*args: object) -> bool:
        seen.append(args)
        return len(args) == 1

    def opt(strict: bool = False) -> bool:
        seen.append(("opt", strict))
        return not strict

    def two_optional(services: Services | None = None, strict: bool = False) -> bool:
        seen.append(("two_opt", services, strict))
        return services is None and not strict

    env_key = "HERMES_SDK_TEST_AVAIL_KEY"
    monkeypatch.setenv(env_key, "present")
    capture_lambda = lambda key=env_key: bool(os.environ.get(key))

    def two_required(a: object, b: object) -> bool:
        del a, b
        return True

    def kw_only(*, services: Services) -> bool:
        del services
        return True

    with FakeServices() as fake:
        bound = fake.to_services()
        assert availability_check(with_default)(bound) is True
        assert seen[-1] is bound
        assert availability_check(with_untyped_default)(bound) is True
        assert seen[-1] is bound
        assert availability_check(with_typed_renamed)(bound) is True
        assert seen[-1] is bound
        assert availability_check(zero_arg)(bound) is True
        assert seen[-1] == "zero"
        assert availability_check(required_arg)(bound) is True
        assert seen[-1] is bound
        assert availability_check(required_renamed)(bound) is True
        assert seen[-1] is bound
        assert availability_check(variadic)(bound) is True
        assert seen[-1] == (bound,)
        assert availability_check(opt)(bound) is True
        assert seen[-1] == ("opt", False)
        assert availability_check(two_optional)(bound) is True
        assert seen[-1] == ("two_opt", None, False)
        assert availability_check(capture_lambda)(bound) is True

        # Non-future-annotations exact Services / "Services" / Services | None annotations
        ns: dict[str, object] = {"Services": Services}
        exec("def exact(s: Services = None): return s is not None", ns)
        exec('def quoted(s: "Services" = None): return s is not None', ns)
        exec("def opt_union(s: Services | None = None): return s is not None", ns)
        assert availability_check(ns["exact"])(bound) is True  # type: ignore[arg-type,invalid-argument-type]
        assert availability_check(ns["quoted"])(bound) is True  # type: ignore[arg-type,invalid-argument-type]
        assert availability_check(ns["opt_union"])(bound) is True  # type: ignore[arg-type,invalid-argument-type]

    with pytest.raises(TypeError, match="available expects"):
        availability_check(two_required)
    with pytest.raises(TypeError, match="available expects"):
        availability_check(kw_only)


# ---------------------------------------------------------------------------
# 3. plugin.py — Plugin.owns()
# ---------------------------------------------------------------------------


def test_plugin_owns_models_and_tool_available_callbacks() -> None:
    plugin = Plugin()

    def build_model(services: object) -> object:
        return services

    def is_ready_zero() -> bool:
        return True

    def is_ready_with_services(services: Services) -> bool:
        del services
        return True

    def is_ready_optional(services: Services | None = None) -> bool:
        return services is not None

    def outsider() -> bool:
        return False

    plugin.model_provider(build_model)  # type: ignore[arg-type]

    @plugin.tool(available=is_ready_zero)
    def t_zero() -> str:
        return "ok"

    @plugin.tool(available=is_ready_with_services)
    def t_one() -> str:
        return "ok"

    @plugin.tool(available=is_ready_optional)
    def t_opt() -> str:
        return "ok"

    assert plugin.owns(build_model) is True
    assert plugin.owns(is_ready_zero) is True
    assert plugin.owns(plugin.tools[0].available) is True  # type: ignore[arg-type]
    assert plugin.owns(is_ready_with_services) is True
    assert plugin.owns(is_ready_optional) is True
    assert plugin.owns(t_zero) is True
    assert plugin.owns(outsider) is False


# ---------------------------------------------------------------------------
# 4. projection.py — DAG, cycle, depth, NaN/Inf
# ---------------------------------------------------------------------------


def test_projection_dag_cycle_and_nonfinite() -> None:
    # Exponential shared-node DAG (depth 30 -> 2^30 paths without memo/budget).
    dag: object = [1]
    for _ in range(30):
        dag = [dag, dag]

    start = time.monotonic()
    with pytest.raises(UnrepresentableValue):
        freeze(dag)
    assert time.monotonic() - start < 1.0

    start = time.monotonic()
    with pytest.raises(ValueError):
        thaw(dag)
    assert time.monotonic() - start < 1.0

    # Moderate shared references and ordinary distinct containers remain valid.
    shared = {"k": 1}
    frozen_shared = freeze({"a": shared, "b": shared})
    assert isinstance(frozen_shared, MappingProxyType)
    assert frozen_shared["a"] is frozen_shared["b"]
    thawed_shared = thaw({"a": shared, "b": shared})
    assert isinstance(thawed_shared, dict)
    assert thawed_shared["a"] == {"k": 1}
    assert thawed_shared["a"] is not thawed_shared["b"]

    distinct = [{"i": i} for i in range(500)]
    assert len(freeze(distinct)) == 500  # type: ignore[arg-type]
    assert len(thaw(distinct)) == 500  # type: ignore[arg-type]

    # Direct cycles stop cleanly without RecursionError.
    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(UnrepresentableValue, match="cycle"):
        freeze(cyclic_list)
    with pytest.raises(ValueError, match="cycle"):
        thaw(cyclic_list)

    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(UnrepresentableValue, match="cycle"):
        freeze(cyclic_dict)
    with pytest.raises(ValueError, match="cycle"):
        thaw(cyclic_dict)

    # Depth > 64 and NaN/Inf remain rejected.
    deep: object = 0
    for _ in range(65):
        deep = [deep]
    with pytest.raises(UnrepresentableValue, match="nesting"):
        freeze(deep)
    with pytest.raises(ValueError, match="nesting"):
        thaw(deep)

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(UnrepresentableValue, match="finite"):
            freeze(bad)
        with pytest.raises(TypeError, match="finite"):
            thaw(bad)


# ---------------------------------------------------------------------------
# 5. hooks.py & companion event/action modules
# ---------------------------------------------------------------------------


def _collect_hook_attribute_docs() -> dict[str, str]:
    tree = ast.parse((SDK_DIR / "hooks.py").read_text(encoding="utf-8"))
    found: dict[str, str] = {}

    def walk_class(node: ast.ClassDef, prefix: str) -> None:
        if not node.name.islower():
            return
        body = node.body
        for idx, stmt in enumerate(body):
            if isinstance(stmt, ast.ClassDef):
                walk_class(stmt, f"{prefix}.{stmt.name}")
                continue
            target_name: str | None = None
            value: ast.expr | None = None
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                target_name, value = stmt.target.id, stmt.value
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(
                stmt.targets[0], ast.Name
            ):
                target_name, value = stmt.targets[0].id, stmt.value
            if (
                target_name
                and isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in {"Hook", "OutputHook"}
            ):
                doc = ""
                if idx + 1 < len(body) and isinstance(body[idx + 1], ast.Expr):
                    expr_val = body[idx + 1].value
                    if isinstance(expr_val, ast.Constant) and isinstance(
                        expr_val.value, str
                    ):
                        doc = expr_val.value
                found[f"{prefix}.{target_name}"] = doc

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            walk_class(stmt, stmt.name)
    return found


def test_hooks_deprecation_sets_and_docstrings() -> None:
    assert DEPRECATED_HOOKS == EXPECTED_DEPRECATED_HOOKS
    assert len(DEPRECATED_HOOKS) == 11
    assert len(ACTIVE_HOOKS) == 41
    assert DEPRECATED_HOOKS.isdisjoint(ACTIVE_HOOKS)
    assert DEPRECATED_HOOKS | ACTIVE_HOOKS == VALID_HOOKS
    assert "DEPRECATED_HOOKS" in hooks.__all__
    assert "ACTIVE_HOOKS" in hooks.__all__

    all_descriptors = list(hooks._BY_PHASE.values())
    assert len(all_descriptors) == 53
    for descriptor in all_descriptors:
        assert isinstance(descriptor, Hook)
        assert descriptor.deprecated is (descriptor.name in EXPECTED_DEPRECATED_HOOKS)

    attr_docs = _collect_hook_attribute_docs()
    assert len(attr_docs) == 53
    prefix = "Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook."
    for qualname, doc in attr_docs.items():
        assert doc.strip(), f"Missing docstring on {qualname}"
        obj: object = hooks
        for part in qualname.split("."):
            obj = getattr(obj, part)
        assert isinstance(obj, Hook)
        if obj.deprecated:
            assert doc.startswith(prefix), f"Bad deprecated prefix on {qualname}: {doc}"
        else:
            assert not doc.startswith("Deprecated:"), qualname

    assert "observer-only" in attr_docs["command.before_dispatch"].lower()
    assert "SkipSkills" in attr_docs["review.before_start"]

    for module_name in ("snapshots", "actions", "messaging", "jobs"):
        tree = ast.parse((SDK_DIR / f"{module_name}.py").read_text(encoding="utf-8"))
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                assert ast.get_docstring(stmt), f"Missing docstring on {module_name}.{stmt.name}"


def test_deprecated_hooks_three_way_sync() -> None:
    assert len(DEPRECATED_HOOKS) == 11
    assert DEPRECATED_HOOKS == sdk_admission.DEPRECATED_HOOKS == check_plugin_sdk_usage.DEPRECATED_HOOKS


def test_service_type_reexports_from_hermes_sdk() -> None:
    for name in ("MediaKind", "OAuthFailure", "OAuthState", "StateService"):
        assert name in hermes_sdk.__all__
        assert getattr(hermes_sdk, name) == getattr(sdk_services, name)


def test_test_host_and_fake_services_state_and_disposal() -> None:
    for method in ("get", "set", "delete"):
        assert tuple(inspect.signature(getattr(FakeState, method)).parameters) == tuple(
            inspect.signature(getattr(StateService, method)).parameters
        )

    plugin = Plugin()
    captured: list[Services] = []

    @plugin.tool
    def mutate_state(ctx: ToolCall, key: str, value: str | None = None) -> object:
        captured.append(ctx.services)
        previous = ctx.services.state.get(key)
        if value is None:
            ctx.services.state.delete(key)
        else:
            ctx.services.state.set(key, value)
        return previous

    with FakeServices(state={"seed": "one"}) as fake:
        bound = fake.to_services()
        assert bound.state.get("seed") == "one"
        assert bound.state.get("missing", "fallback") == "fallback"
        bound.state.set("seed", "two")
        assert fake.state.get("seed") == "two"
        bound.state.delete("seed")
        bound.state.delete("never-existed")
        assert bound.state.get("seed") is None

    for action in (
        lambda: fake.state.get("seed"),
        lambda: fake.state.set("seed", "x"),
        lambda: fake.state.delete("seed"),
        lambda: bound.state.get("seed"),
        lambda: bound.state.set("seed", "x"),
        lambda: bound.state.delete("seed"),
    ):
        with pytest.raises(RuntimeError, match="disposed"):
            action()

    with TestHost(plugin, state={"k": "v1"}) as host:
        assert host.call_tool("mutate_state", {"key": "k", "value": "v2"}) == "v1"
        assert host.services.state.get("k") == "v2"
        assert host.call_tool("mutate_state", {"key": "k"}) == "v2"
        assert host.services.state.get("k", "gone") == "gone"
        host_services = captured[0]

    for action in (
        lambda: host.services.state.get("k"),
        lambda: host.services.state.set("k", "v3"),
        lambda: host.services.state.delete("k"),
        lambda: host_services.state.get("k"),
        lambda: host_services.state.set("k", "v3"),
        lambda: host_services.state.delete("k"),
    ):
        with pytest.raises(RuntimeError, match="disposed"):
            action()


# ---------------------------------------------------------------------------
# 6. platform.py & providers.py
# ---------------------------------------------------------------------------


def test_platform_experimental_exports_and_providers_doc() -> None:
    assert platform._EXPERIMENTAL_EXPORTS == frozenset(
        {"DirectMessage", "GraphNotification", "PlatformHandler"}
    )
    for name in platform._EXPERIMENTAL_EXPORTS:
        cls = getattr(platform, name)
        assert "Experimental:" in (cls.__doc__ or "")
    assert "outbound-text-only" in (platform.Platform.__doc__ or "").lower()
    assert "PEP 562" in (providers.__doc__ or "")
    assert "follow-up" in (providers.__doc__ or "").lower()


# ---------------------------------------------------------------------------
# 7. testing.py — TestHost & FakeServices
# ---------------------------------------------------------------------------


def test_test_host_lifecycle_tools_hooks_commands_and_disposal(tmp_path: Path) -> None:
    events: list[str] = []
    plugin = Plugin()

    @plugin.setup
    def setup(ctx: SetupContext):
        events.append("setup")
        (ctx.services.data_dir / "boot.txt").write_text("ok", encoding="utf-8")
        ctx.on_cleanup(lambda: events.append("cleanup-1"))
        return lambda: events.append("cleanup-2")

    @plugin.tool(available=lambda services: services.settings.get("enabled") is True)
    def greet(ctx: ToolCall, who: str) -> str:
        secret = ctx.services.secrets.get("TOKEN")
        return f"{ctx.session.session_id}:{ctx.session.surface}:{who}:{secret}"

    @plugin.tool
    def fail_tool() -> ToolError:
        return ToolError("expected failure", {"code": 7})

    @plugin.on(tool.before_call)
    def guard(ctx: HookContext, event: ToolProposed) -> ToolBlock | None:
        if event.tool_name == "danger":
            return ToolBlock(f"{ctx.plugin_id}: denied")
        return None

    @plugin.on(tool.edit_args)
    def rewrite(ctx: HookContext, event: ToolProposed) -> ModifyArgs | None:
        del ctx
        if event.tool_name == "greet" and event.args.get("who") == "raw":
            return ModifyArgs({"who": "clean"})
        return None

    @plugin.command("ping")
    def ping(ctx: CommandContext, raw: str) -> str:
        return f"pong:{ctx.platform}:{raw}"

    @plugin.command("aping")
    async def aping(ctx: CommandContext, raw: str) -> str:
        del ctx
        return f"apong:{raw}"

    @plugin.cli_command(
        "demo",
        arguments=(
            CliArgument("--tag", repeat=True, default=("base",)),
            CliArgument("--loud", flag=True),
        ),
    )
    def demo_cli(ctx: commands.CliContext, args: dict[str, commands.CliValue]) -> CliResult:
        ctx.echo("running")
        tags = args["tag"]
        assert isinstance(tags, tuple)
        return CliResult(",".join(str(t) for t in tags), 0 if not args["loud"] else 2)

    with TestHost(
        plugin,
        settings={"enabled": False},
        secrets={"TOKEN": "s3cr3t"},
        state={"count": 1},
        session_id="sess-1",
        surface="cli",
    ) as host:
        assert host.disposed is False
        assert host.is_tool_available("greet") is False
        host.services.settings.set("enabled", True)
        assert host.is_tool_available("greet") is True
        assert host.call_tool("greet", {"who": "Ada"}, tool_call_id="tc-1") == "sess-1:cli:Ada:s3cr3t"
        assert host.last_tool_call_id == "tc-1"
        assert host.call_tool("fail_tool") == ToolError("expected failure", {"code": 7})

        host.services.state.set("count", 2)
        assert host.services.state.get("count") == 2
        host.services.state.delete("count")
        assert host.services.state.get("count", 0) == 0

        assert host.fire_hook(tool.before_call, {"tool_name": "danger", "args": {}}) == [
            {"action": "block", "message": "test-plugin: denied"}
        ]
        assert host.fire_hook(tool.edit_args, {"tool_name": "greet", "args": {"who": "raw"}}) == [
            {"action": "modify", "args": {"who": "clean"}}
        ]
        assert host.fire_hook("pre_tool_call", {"tool_name": "greet", "args": {"who": "raw"}}) == [
            None,
            {"action": "modify", "args": {"who": "clean"}},
        ]

        assert host.run_command("ping", "hi") == "pong:cli:hi"
        assert host.run_command("/aping", ("there",)) == "apong:there"
        assert host.run_command("demo", ("--tag", "extra", "--loud")) == CliResult("base,extra", 2)
        assert host.echoed == ["running"]

        saved_data_dir = host.services.data_dir
        assert (saved_data_dir / "boot.txt").read_text(encoding="utf-8") == "ok"
        saved_profile_home = host.services.profile_home
        assert saved_profile_home.is_dir()
        audio_dir = host.services.media_dir("audio")
        assert audio_dir.is_dir()
        stashed_services = host.services
        stashed_bound = host.services.to_services()
        assert stashed_bound.profile_home == saved_profile_home

    assert events == ["setup", "cleanup-2", "cleanup-1"]
    assert host.disposed is True
    assert stashed_services.disposed is True
    assert not saved_data_dir.exists()
    assert not saved_profile_home.exists()
    assert not audio_dir.exists()
    host.dispose()  # idempotent

    for action in (
        lambda: stashed_services.settings.get("enabled"),
        lambda: stashed_services.secrets.get("TOKEN"),
        lambda: stashed_services.state.get("count"),
        lambda: stashed_services.data_dir,
        lambda: stashed_services.profile_home,
        lambda: stashed_services.media_dir("images"),
        lambda: stashed_services.has_provider("tts", "x"),
        lambda: stashed_bound.settings.get("enabled"),
        lambda: stashed_bound.data_dir,
        lambda: stashed_bound.profile_home,
        lambda: host.call_tool("fail_tool"),
        lambda: host.fire_hook(tool.before_call, {"tool_name": "x", "args": {}}),
        lambda: host.run_command("ping"),
        lambda: host.is_tool_available("greet"),
    ):
        with pytest.raises(RuntimeError, match="disposed"):
            action()

    custom_home = tmp_path / "custom-home"
    custom_home.mkdir()
    with TestHost(Plugin(), profile_home=custom_home) as custom_host:
        assert custom_host.services.profile_home == custom_home
        assert custom_host.services.to_services().profile_home == custom_home
    assert custom_home.is_dir()


def test_fake_services_helpers_and_exports() -> None:
    expected = {
        "FakeSettings",
        "FakeSecrets",
        "FakeState",
        "FakeSession",
        "FakeRedaction",
        "FakePolicy",
        "FakeLlm",
        "FakeOAuth",
        "FakeServices",
        "TestHost",
    }
    assert expected <= set(testing.__all__)
    llm = FakeLlm(default_reply="ok")
    assert llm.complete([{"role": "user", "content": "hi"}], task="t") == "ok"
    assert len(llm.calls) == 1
    redaction = FakeRedaction(secrets=("abc",), registered=("xyz",))
    assert redaction.redact("abc-xyz") == "[REDACTED]-[REDACTED]"
    assert redaction.redact_registered("abc-xyz") == "abc-[REDACTED]"
    policy = FakePolicy(managed={"tts.provider"}, blocked_hosts={"evil.invalid"})
    assert policy.is_managed("tts") is True
    assert policy.check_navigation("https://evil.invalid/x")["error"] is not None
    oauth = FakeOAuth()
    assert oauth.status("svc").signed_in is False
    assert oauth.sign_in("svc").signed_in is True
    assert oauth.sign_out("svc") is True


def test_fake_settings_dotted_seeds_and_test_host_fake_kwargs() -> None:
    # Dotted seed keys normalize into nested dicts so writes never leave stale values behind.
    settings = FakeSettings({"ui.font": "small"})
    assert settings.get("ui.font") == "small"
    assert settings.get("ui") == {"font": "small"}
    settings.set("ui.font", "large")
    assert settings.get("ui.font") == "large"
    assert settings.get("ui") == {"font": "large"}

    # Overlapping flat and nested seeds merge in insertion order and avoid aliasing caller data.
    raw_nested = {"size": 12, "tags": ["a"]}
    merged_a = FakeSettings({"ui": raw_nested, "ui.font": "small"})
    raw_nested["tags"].append("mutated")
    assert merged_a.get("ui") == {"size": 12, "tags": ["a"], "font": "small"}
    assert FakeSettings({"ui.font": "small", "ui": {"size": 12}}).get("ui") == {
        "font": "small",
        "size": 12,
    }
    assert FakeSettings(
        {"ui.font": "small", "ui": {"font": "medium", "size": 12}}
    ).get("ui") == {"font": "medium", "size": 12}
    assert FakeSettings({"ui": "compact", "ui.font": "small"}).get("ui") == {"font": "small"}
    assert FakeSettings({"ui.font": "small", "ui": "compact"}).get("ui") == "compact"

    # TestHost wires llm, policy, oauth, and redaction into FakeServices before to_services().
    plugin = Plugin()

    @plugin.tool
    def probe(ctx: ToolCall) -> dict[str, object]:
        reply = ctx.services.llm.complete([{"role": "user", "content": "ping"}])
        nav = ctx.services.policy.check_navigation("https://blocked.invalid/x")
        status = ctx.services.oauth.status("gh")
        clean = ctx.services.redaction.redact("token=TOPSECRET")
        font = ctx.services.settings.get("ui.font")
        return {
            "reply": reply,
            "version": ctx.services.policy.version(),
            "blocked": nav["error"],
            "signed_in": status.signed_in,
            "clean": clean,
            "font": font,
        }

    fake_llm = FakeLlm(default_reply="stubbed")
    fake_policy = FakePolicy(version="9.9.9", blocked_hosts={"blocked.invalid"})
    fake_oauth = FakeOAuth(statuses={"gh": OAuthStatus(client="gh", state="signed_in")})
    fake_redaction = FakeRedaction(secrets=("TOPSECRET",))

    with TestHost(
        plugin,
        settings={"ui.font": "small"},
        llm=fake_llm,
        policy=fake_policy,
        oauth=fake_oauth,
        redaction=fake_redaction,
    ) as host:
        host.services.settings.set("ui.font", "large")
        assert host.call_tool("probe") == {
            "reply": "stubbed",
            "version": "9.9.9",
            "blocked": "Blocked host: blocked.invalid",
            "signed_in": True,
            "clean": "token=[REDACTED]",
            "font": "large",
        }
        assert len(fake_llm.calls) == 1

    for action in (
        lambda: fake_llm.complete([]),
        lambda: fake_policy.version(),
        lambda: fake_oauth.status("gh"),
        lambda: fake_redaction.redact("x"),
    ):
        with pytest.raises(RuntimeError, match="disposed"):
            action()

    # Unused dead `env=` parameter is absent from FakeServices and TestHost.
    with pytest.raises(TypeError):
        FakeServices(env={"A": "1"})  # type: ignore[call-arg,unknown-argument]
    with pytest.raises(TypeError):
        TestHost(Plugin(), env={"A": "1"})  # type: ignore[call-arg,unknown-argument]


# ---------------------------------------------------------------------------
# 8. Python 3.11 AST syntax & typing hygiene
# ---------------------------------------------------------------------------


def test_hermes_sdk_py311_syntax_and_typing_hygiene() -> None:
    any_usage_count: dict[str, int] = {}
    suppression_re = re.compile(r"#\s*(type:\s*ignore|pyright:\s*ignore|noqa\b)")
    pep695_nodes = tuple(
        cls
        for name in ("TypeAlias",)
        if (cls := getattr(ast, name, None)) is not None
    )

    for path in sorted(SDK_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 11))
        assert not suppression_re.search(source), f"Suppression found in {path.name}"
        if path.name == "testing.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(
                        alias.name != "hermes_cli"
                        and not alias.name.startswith("hermes_cli.")
                        for alias in node.names
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module != "hermes_cli" and not node.module.startswith(
                        "hermes_cli."
                    )
        if pep695_nodes:
            for node in ast.walk(tree):
                assert not isinstance(node, pep695_nodes), f"PEP 695 in {path.name}"
        for node in ast.walk(tree):
            if getattr(node, "type_params", None):
                raise AssertionError(f"PEP 695 type_params in {path.name}")
        count = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == "Any"
        )
        if count:
            any_usage_count[path.name] = count

    assert any_usage_count.get("tools.py", 0) <= 1, any_usage_count
    assert {k: v for k, v in any_usage_count.items() if k != "tools.py"} == {}
