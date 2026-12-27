"""A forced discovery activates an unchanged SDK plugin again without a new module; live adapters must follow."""

import asyncio
import logging
import re
import sys
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import unused_port

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_plugin_rewire import GatewayPluginRewireMixin, wire_platform_handlers
from hermes_cli import plugins
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.hermes_cli.plugin_host_support import _home_with_plugins

SOURCE = """
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.button("vote")
def vote(services, press): return f"voted {press.payload}"
"""


class _App:
    def __init__(self):
        self.handlers = {}
        self.error_handlers = {}

    def add_error_handler(self, callback):
        self.error_handlers.setdefault(callback, True)

    def remove_error_handler(self, callback):
        self.error_handlers.pop(callback, None)

    def add_handler(self, handler, group=0):
        self.handlers.setdefault(group, []).append(handler)

    def remove_handler(self, handler, group=0):
        self.handlers[group].remove(handler)


def _tap(app) -> str:
    """Press the one wired button; the text Telegram shows for the tap."""
    [(callback, pattern)] = app.handlers[0]
    assert re.match(pattern, "vote:yes")
    answers = []

    async def answer(text=None):
        answers.append(text)

    message = SimpleNamespace(chat_id=1, message_id=2, message_thread_id=None, chat=SimpleNamespace(type="private"))
    user = SimpleNamespace(id=3, first_name="Ada")
    query = SimpleNamespace(data="vote:yes", from_user=user, message=message, answer=answer)
    asyncio.run(callback(SimpleNamespace(callback_query=query), None))
    return answers[0]


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_forced_discovery_replaces_the_live_button_of_an_unchanged_plugin(tmp_path, monkeypatch, mode):
    _home_with_plugins(tmp_path, monkeypatch, {"voter": SOURCE}, isolation=mode)
    monkeypatch.setattr(TelegramAdapter, "button_handler", lambda self, callback, pattern: (callback, pattern))
    monkeypatch.setattr(TelegramAdapter, "_is_callback_user_authorized", lambda self, *args, **kwargs: True)
    manager = plugins.get_plugin_manager()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    app = _App()

    class Runner(GatewayPluginRewireMixin):
        adapters = {Platform.TELEGRAM: adapter}

    async def reload():
        Runner()._subscribe_plugin_rewire(manager)
        await asyncio.to_thread(manager.discover_and_load, True)
        await asyncio.sleep(0)

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        module = manager._plugins["voter"].module
        assert (module is None) == (mode == "host")
        adapter._wire_plugin_handlers(app)
        assert _tap(app) == "voted yes"
        [first] = app.handlers[0]

        reloaded = []
        manager.on_plugins_reloaded(reloaded.append)
        manager.discover_and_load()  # already discovered: nothing is activated
        assert reloaded == []
        asyncio.run(reload())

        assert reloaded == [["voter"]]
        assert manager._plugins["voter"].module is module
        [fresh] = app.handlers[0]
        assert fresh is not first
        assert _tap(app) == "voted yes"
        adapter.rewire_plugin_handlers()  # same activation: the wired handler stays
        assert app.handlers[0] == [fresh] and app.handlers[0][0] is fresh
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


_INSTALLED = """
from aiohttp import web

sent = []


def telegram(app, adapter):
    async def on_error(update, context):
        pass

    app.add_error_handler(on_error)
    send = adapter.send

    async def counted(*args, **kwargs):
        sent.append(args)
        return await send(*args, **kwargs)

    adapter.send = counted


def api(app, adapter):
    async def hello(request):
        return web.Response(text="hello")

    app.router.add_get("/plugins/pipkit/hello", hello)


def register(ctx):
    ctx.register_telegram_handler(telegram)
    ctx.register_platform_handler("api_server", api)
"""


def _install(tmp_path, monkeypatch, plugin: str, module: str, source: str, target: str) -> None:
    """Put a package on the path whose entry point provides ``plugin``."""
    site = tmp_path / "site"
    info = site / f"{module}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(f"[hermes_agent.plugins]\n{plugin} = {target}\n", encoding="utf-8")
    (site / f"{module}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))


def _enable(home, *names: str) -> None:
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [{', '.join(names)}]\n  isolation: in_process\n", encoding="utf-8")


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
@pytest.mark.parametrize("target", ["{module}", "{module}:register"])
def test_forced_discovery_never_stacks_an_installed_packages_native_handlers(
        tmp_path, monkeypatch, caplog, target, client):
    """Its module outlives the reload, but its factories run again for each activation."""
    app = _App() if client == "stand_in" else pytest.importorskip("telegram.ext").Application.builder().token("1:t").build()
    module = "pipkit_function" if ":" in target else "pipkit_module"
    _install(tmp_path, monkeypatch, "pipkit", module, _INSTALLED, target.format(module=module))
    _enable(_home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process"), "pipkit")
    manager = plugins.get_plugin_manager()
    telegram = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra={}))
    key, port = "k" * 40, unused_port()
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key, "host": "127.0.0.1", "port": port}))
    delivered = []

    async def send(*args, **_kwargs):
        delivered.append(args)

    monkeypatch.setattr(telegram, "send", send)

    async def exercise() -> None:
        assert await api.connect()
        try:
            telegram._wire_plugin_handlers(app)
            for _ in range(3):
                record = manager._plugins["pipkit"]
                plugins.discover_plugins(force=True)
                assert manager._plugins["pipkit"] is not record
                telegram.rewire_plugin_handlers()
                api.rewire_plugin_handlers()
            assert len(app.error_handlers) == 1
            await telegram.send("chat", "hi")
            assert sys.modules[module].sent == delivered == [("chat", "hi")]
            async with ClientSession() as client:
                async with client.get(f"http://127.0.0.1:{port}/plugins/pipkit/hello") as reply:
                    assert (reply.status, await reply.text()) == (200, "hello")
        finally:
            await api.disconnect()

    try:
        plugins.discover_plugins(force=True)
        assert manager._plugins["pipkit"].enabled
        with caplog.at_level(logging.ERROR, logger="gateway.run_plugin_rewire"):
            asyncio.run(exercise())
        assert [r.getMessage() for r in caplog.records if r.name == "gateway.run_plugin_rewire"] == []
    finally:
        manager.unload()
        sys.modules.pop(module, None)


_KIT = """
import functools
from types import SimpleNamespace

try:
    from telegram.ext import TypeHandler
except ImportError:
    def TypeHandler(_kind, callback): return SimpleNamespace(callback=callback)

runs = []
sent = []


class Resource:
    open = True

    def close(self):
        self.open = False


def mount(app, resource):
    async def callback(update, context):
        return resource

    handler = TypeHandler(object, callback)
    app.add_handler(handler)
    app.add_error_handler(callback)
    runs.append(resource)
    return handler


def wrap_send(adapter, resource):
    send = adapter.send

    async def wrapper(*args, **kwargs):
        sent.append(resource.open)
        return await send(*args, **kwargs)

    adapter.send = wrapper

"""

_FACTORIES = {
    "closure": """
def register(ctx):
    resource = Resource()

    def wire(app, adapter):
        mount(app, resource)

    ctx.register_telegram_handler(wire)
    ctx.on_unload(resource.close)
""",
    "closure_removes_its_handler": """
def register(ctx):
    resource, mounted = Resource(), []

    def wire(app, adapter):
        mounted.append((app, mount(app, resource)))

    def unload():
        resource.close()
        for app, handler in mounted:
            app.remove_handler(handler)

    ctx.register_telegram_handler(wire)
    ctx.on_unload(unload)
""",
    "published_closure": """
def register(ctx):
    global wire
    resource = Resource()

    def wire(app, adapter):
        mount(app, resource)

    ctx.register_telegram_handler(wire)
    ctx.on_unload(resource.close)
""",
    "callable_instance": """
class Wire(Resource):
    def __call__(self, app, adapter):
        mount(app, self)


def register(ctx):
    wire = Wire()
    ctx.register_telegram_handler(wire)
    ctx.on_unload(wire.close)
""",
    "bound_method": """
class Kit(Resource):
    def wire(self, app, adapter):
        mount(app, self)


def register(ctx):
    kit = Kit()
    ctx.register_telegram_handler(kit.wire)
    ctx.on_unload(kit.close)
""",
    "partial": """
def wire(resource, app, adapter):
    mount(app, resource)


def register(ctx):
    resource = Resource()
    ctx.register_telegram_handler(functools.partial(wire, resource))
    ctx.on_unload(resource.close)
""",
    "decorated_in_register": """
def wire(app, adapter):
    raise AssertionError("replaced by the wrapper")


def register(ctx):
    resource = Resource()

    @functools.wraps(wire)
    def wrapper(app, adapter):
        mount(app, resource)

    ctx.register_telegram_handler(wrapper)
    ctx.on_unload(resource.close)
""",
    "module_level": """
def wire(app, adapter):
    mount(app, client)


def register(ctx):
    global client
    client = Resource()
    ctx.register_telegram_handler(wire)
    ctx.on_unload(client.close)
""",
    "decorated_module_level": """
def logged(factory):
    @functools.wraps(factory)
    def wrapper(app, adapter):
        return factory(app, adapter)
    return wrapper


@logged
def wire(app, adapter):
    mount(app, client)


def register(ctx):
    global client
    client = Resource()
    ctx.register_telegram_handler(wire)
    ctx.on_unload(client.close)
""",
}

_CLOSURE_WRAPS_SEND = """
def register(ctx):
    resource = Resource()

    def wire(app, adapter):
        mount(app, resource)
        wrap_send(adapter, resource)

    ctx.register_telegram_handler(wire)
    ctx.on_unload(resource.close)
"""

_MODULE_LEVEL_WRAPS_SEND = """
def wire(app, adapter):
    mount(app, client)
    wrap_send(adapter, client)


def register(ctx):
    global client
    client = Resource()
    ctx.register_telegram_handler(wire)
    ctx.on_unload(client.close)
"""


class _Live:
    """A Telegram adapter connected to a client while ``sources`` provide its plugins, in order."""

    def __init__(self, tmp_path, monkeypatch, sources: dict[str, str], *, installed=True, client="stand_in",
                 core=False):
        self.app = _App() if client == "stand_in" else (
            pytest.importorskip("telegram.ext").Application.builder().token("1:t").build())
        self.home = _home_with_plugins(
            tmp_path, monkeypatch, {} if installed else {k: _KIT + v for k, v in sources.items()},
            isolation="in_process")
        for name, source in sources.items() if installed else ():
            _install(tmp_path, monkeypatch, name, f"{name}_module", _KIT + source, f"{name}_module")
            monkeypatch.delitem(sys.modules, f"{name}_module", raising=False)
        _enable(self.home, *sources)
        self.delivered = []

        async def send(_adapter, *args, **_kwargs):
            self.delivered.append(args)

        monkeypatch.setattr(TelegramAdapter, "send", send)
        self.manager = plugins.get_plugin_manager()
        self.adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra={}))
        plugins.discover_plugins(force=True)
        assert all(self.manager._plugins[name].enabled for name in sources)
        if core:
            self.adapter._register_handlers(self.app)
        self.adapter._wire_plugin_handlers(self.app)

    def module(self, name="kit"):
        return self.manager._plugins[name].module

    def reload(self):
        plugins.discover_plugins(force=True)
        self.adapter.rewire_plugin_handlers()
        self.adapter.rewire_plugin_handlers()  # the same activation: nothing more to do

    def resources(self):
        """What each live handler, then each live error handler, holds."""
        callbacks = [h.callback for hs in self.app.handlers.values() for h in hs]
        return [asyncio.run(callback(None, None)) for callback in [*callbacks, *self.app.error_handlers]]


@pytest.fixture
def live(tmp_path, monkeypatch):
    def start(sources, **options):
        return _Live(tmp_path, monkeypatch, sources, **options)

    yield start
    plugins.get_plugin_manager().unload()


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "directory"])
@pytest.mark.parametrize("factory", _FACTORIES)
def test_every_activation_wires_its_factory_again_and_never_stacks(live, factory, installed, client):
    gateway = live({"kit": _FACTORIES[factory]}, installed=installed, client=client)
    for _ in range(3):
        gateway.reload()
        current = gateway.module().runs[-1]
        assert current.open
        assert gateway.resources() == [current, current]


_VOTES = """
from telegram.ext import CallbackQueryHandler


def handler(name, pattern):
    async def callback(update, context):
        sent.append(name)

    return CallbackQueryHandler(callback, pattern=pattern)


def fallback(app, adapter):
    app.add_handler(handler("fallback", "^vote:"))


def register_yes(ctx):
    def yes(app, adapter):
        app.add_handler(handler("yes", "^vote:yes$"))

    ctx.register_telegram_handler(yes)

"""


@pytest.mark.parametrize("sources", [
    {"kit": "def register(ctx):\n    register_yes(ctx)\n    ctx.register_telegram_handler(fallback)\n"},
    {"kit": "def register(ctx):\n    register_yes(ctx)\n",
     "other": "def register(ctx):\n    ctx.register_telegram_handler(fallback)\n"},
], ids=["one_plugin", "two_plugins"])
def test_telegram_dispatches_to_the_same_plugin_handler_after_reloads(live, sources):
    telegram = pytest.importorskip("telegram")
    gateway = live({name: _VOTES + source for name, source in sources.items()}, client="ptb", core=True)
    gateway.app._initialized = True  # initialize() would call Telegram

    def tap(data):
        for name in sources:
            gateway.module(name).sent.clear()
        user = telegram.User(id=3, first_name="Ada", is_bot=False)
        query = telegram.CallbackQuery(id="1", from_user=user, chat_instance="1", data=data)
        asyncio.run(gateway.app.process_update(telegram.Update(update_id=1, callback_query=query)))
        return [hit for name in sources for hit in gateway.module(name).sent]

    assert (tap("vote:yes"), tap("vote:no")) == (["yes"], ["fallback"])
    for _ in range(3):
        gateway.reload()
        assert (tap("vote:yes"), tap("vote:no")) == (["yes"], ["fallback"])


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
def test_a_factory_that_failed_is_tried_again_on_the_next_discovery(live, client):
    gateway = live({"kit": """
attempts = []


def wire(app, adapter):
    attempts.append(app)
    if len(attempts) == 1:
        raise RuntimeError("not ready")
    mount(app, Resource())


def register(ctx):
    ctx.register_telegram_handler(wire)
"""}, client=client)
    assert gateway.resources() == []
    gateway.reload()
    assert gateway.resources() == [gateway.module().runs[-1]] * 2


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
def test_disabling_a_plugin_keeps_an_error_callback_another_one_shares(live, client):
    wire = """
def wire(app, adapter):
    app.add_error_handler(on_error)


def register(ctx):
    ctx.register_telegram_handler(wire)
"""
    gateway = live({"kit": "async def on_error(update, context):\n    pass\n\n" + wire,
                    "other": "from kit_module import on_error\n\n" + wire}, client=client)
    [shared] = gateway.app.error_handlers
    _enable(gateway.home, "other")
    gateway.reload()
    assert list(gateway.app.error_handlers) == [shared]
    _enable(gateway.home)
    gateway.reload()
    assert not gateway.app.error_handlers


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
def test_retiring_a_plugin_keeps_an_equal_error_callback_registered_since(live, client):
    gateway = live({"kit": """
class Errors:
    async def on_error(self, update, context):
        pass


errors = Errors()


def wire(app, adapter):
    app.add_error_handler(errors.on_error)


def register(ctx):
    ctx.register_telegram_handler(wire)
"""}, client=client)
    later = gateway.module().errors.on_error
    gateway.app.remove_error_handler(later)
    gateway.app.add_error_handler(later)
    _enable(gateway.home)
    gateway.reload()
    [kept] = gateway.app.error_handlers
    assert kept is later


@pytest.mark.parametrize("first", [_CLOSURE_WRAPS_SEND, _MODULE_LEVEL_WRAPS_SEND], ids=["closure", "module_level"])
@pytest.mark.parametrize("second", [None, _CLOSURE_WRAPS_SEND, _MODULE_LEVEL_WRAPS_SEND],
                         ids=["alone", "closure", "module_level"])
def test_one_send_runs_each_plugins_current_wrapper_once(live, first, second):
    gateway = live({"kit": first} | ({"other": second} if second else {}))
    for count in range(1, 4):
        gateway.reload()
        modules = [gateway.module(name) for name in ("kit", "other") if name == "kit" or second]
        for module in modules:
            module.sent.clear()
        asyncio.run(gateway.adapter.send("chat", "hi"))
        assert [module.sent for module in modules] == [[True]] * len(modules)
        assert gateway.delivered == [("chat", "hi")] * count


@pytest.mark.parametrize("other", [_CLOSURE_WRAPS_SEND, _MODULE_LEVEL_WRAPS_SEND], ids=["closure", "module_level"])
@pytest.mark.parametrize("client", ["stand_in", "ptb"])
def test_a_disabled_plugin_leaves_nothing_behind(live, client, other):
    gateway = live({"kit": _CLOSURE_WRAPS_SEND, "other": other}, client=client)
    gateway.reload()
    retired = gateway.module()
    _enable(gateway.home, "other")
    gateway.reload()
    assert gateway.resources() == [gateway.module("other").runs[-1]] * 2
    asyncio.run(gateway.adapter.send("chat", "hi"))
    assert (retired.sent, gateway.module("other").sent) == ([], [True])

    _enable(gateway.home)
    gateway.reload()
    assert gateway.resources() == []
    assert "send" not in vars(gateway.adapter)


def test_retiring_a_wrapper_keeps_a_method_replaced_since(live):
    gateway = live({"kit": _CLOSURE_WRAPS_SEND})

    async def newer(*_args, **_kwargs):
        pass

    gateway.adapter.send = newer
    _enable(gateway.home)
    gateway.reload()
    assert gateway.adapter.send is newer


_SERVES_HELLO = """
from aiohttp import web


def serve(app):
    async def hello(request):
        return web.Response(text="hello")

    app.router.add_get("/plugins/kit/hello", hello)

"""


def _reload_running_api_server(monkeypatch, caplog, reloads=3):
    """Each reload's (level, message) records, with the plugin's own route answering throughout."""
    delivered, logged = [], []

    async def send(_adapter, *args, **_kwargs):
        delivered.append(args)

    monkeypatch.setattr(APIServerAdapter, "send", send)
    key, port = "k" * 40, unused_port()
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key, "host": "127.0.0.1", "port": port}))
    module = sys.modules["kit_module"]

    async def exercise():
        assert await api.connect()
        try:
            for count in range(1, reloads + 1):
                caplog.clear()
                plugins.discover_plugins(force=True)
                api.rewire_plugin_handlers()
                api.rewire_plugin_handlers()
                logged.append([(r.levelname, r.getMessage()) for r in caplog.records
                               if r.name == "gateway.run_plugin_rewire"])
                async with ClientSession() as client, client.get(f"http://127.0.0.1:{port}/plugins/kit/hello") as reply:
                    assert (reply.status, await reply.text()) == (200, "hello")
                module.sent.clear()
                await api.send("chat", "hi")
                assert len(delivered) == count
        finally:
            await api.disconnect()

    with caplog.at_level(logging.INFO, logger="gateway.run_plugin_rewire"):
        asyncio.run(exercise())
    return logged


def _assert_routes_wait(logged, refusal):
    """Each reload logged one info line, which carries aiohttp's *refusal*."""
    assert len(logged) == 3
    for [(level, message)] in logged:
        assert level == "INFO" and refusal in message
        assert message.startswith("[Api_Server] Native API routes from plugin 'kit' take effect after a restart: ")


@pytest.mark.parametrize("extra, refusal", [
    ("", "Added route will never be executed"),
    ("    app.router.add_get('/plugins/kit/bye', hello)\n", "frozen router"),
], ids=["one_route", "two_routes"])
@pytest.mark.parametrize("wire", ["closure", "module_level"])
def test_a_running_api_server_keeps_a_reloaded_plugins_route_without_an_error(
        live, monkeypatch, caplog, wire, extra, refusal):
    """aiohttp takes no routes once the server runs, so the first activation's route stays."""
    live({"kit": _SERVES_HELLO.rstrip("\n") + "\n" + extra + {"closure": """
def register(ctx):
    def wire(app, adapter):
        serve(app)

    ctx.register_platform_handler("api_server", wire)
""", "module_level": """
def wire(app, adapter):
    serve(app)


def register(ctx):
    ctx.register_platform_handler("api_server", wire)
"""}[wire]})
    _assert_routes_wait(_reload_running_api_server(monkeypatch, caplog), refusal)


def test_a_sub_application_on_a_running_api_server_waits_without_an_error(live, monkeypatch, caplog):
    live({"kit": """
from aiohttp import web


def wire(app, adapter):
    async def hello(request):
        return web.Response(text="hello")

    sub = web.Application()
    sub.router.add_get("/hello", hello)
    app.add_subapp("/plugins/kit", sub)


def register(ctx):
    ctx.register_platform_handler("api_server", wire)
"""})
    _assert_routes_wait(_reload_running_api_server(monkeypatch, caplog), "sub application to frozen application")


@pytest.mark.parametrize("failure", ["RuntimeError('not ready')", "ValueError('frozen router')"])
def test_a_factory_failing_on_a_running_api_server_for_another_reason_is_an_error(live, monkeypatch, caplog, failure):
    live({"kit": _SERVES_HELLO + f"""
def wire(app, adapter):
    if app.router.frozen:
        raise {failure}
    serve(app)


def register(ctx):
    ctx.register_platform_handler("api_server", wire)
"""})
    logged = _reload_running_api_server(monkeypatch, caplog)
    assert [[level for level, _ in records] for records in logged] == [["ERROR"]] * 3


def test_a_frozen_router_message_is_an_error_while_routes_can_still_be_added(live, caplog):
    gateway = live({"kit": """
def register(ctx):
    pass
"""})

    def wire(app, adapter):
        raise RuntimeError("Cannot register a resource into frozen router.")

    gateway.adapter._plugin_handlers_wired = {}
    with caplog.at_level(logging.INFO, logger="gateway.run_plugin_rewire"):
        wire_platform_handlers(gateway.adapter, web.Application(), [(wire, "kit", None)])
    [record] = [r for r in caplog.records if r.name == "gateway.run_plugin_rewire"]
    assert record.levelname == "ERROR" and record.exc_info


def test_an_api_server_factory_wraps_a_method_with_its_current_resource(live, monkeypatch, caplog):
    gateway = live({"kit": _SERVES_HELLO + """
def register(ctx):
    resource = Resource()

    def wire(app, adapter):
        wrap_send(adapter, resource)
        serve(app)

    ctx.register_platform_handler("api_server", wire)
    ctx.on_unload(resource.close)
"""})
    _assert_routes_wait(_reload_running_api_server(monkeypatch, caplog), "Added route will never be executed")
    assert gateway.module().sent == [True]
