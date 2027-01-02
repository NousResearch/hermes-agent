"""Central cross-file state reset for pooled pytest workers.

Split out of ``tests/conftest.py`` to keep it under the file-size cap.
All lookups go through ``loaded_module(...)`` so an unimported subsystem
costs zero import time.

Resets execute inside ``pytest_runtest_teardown`` AFTER ``yield``, so every
test fixture (``monkeypatch.undo()``, ``TestClient.__exit__``, module-scoped
teardowns on file boundaries) has already completed before shared process
singletons are cleared.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import queue
import signal
import ssl
import sys
import threading
import time
import types
from unittest.mock import MagicMock, NonCallableMock

import pytest



class _EveryScratchRootPruned(set):
    """``hermes_constants._scratch_pruned_roots`` for the test process: every scratch root reads
    as already pruned, so resolving a scratch dir starts no detached prune and leaves no
    ``.last_prune`` stamp. A test of the gate swaps in an empty ``set()``."""

    def __contains__(self, _root: object) -> bool:
        return True


EVERY_SCRATCH_ROOT_PRUNED = _EveryScratchRootPruned()

_ORIG_IMPORTORSKIP = pytest.importorskip
_VERSION_INFO_SEED: object | None = None
_WEB_SERVER_INITIAL_SESSION_TOKEN: str | None = None
_UVICORN_NAMES = ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")
_uvicorn_before_file: dict[str, tuple[list[logging.Handler], int, bool, bool]] = {}
_INITIAL_CWD = os.getcwd()
_SESSION_SSL_CONTEXT = ssl.SSLContext
_SESSION_SIGNAL_HANDLERS = {
    sig: signal.getsignal(sig)
    for sig in (getattr(signal, name, None) for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"))
    if sig is not None
}
# Functions tests patch at their SOURCE module, (source, name). ``from <source> import <name>``
# in any production module binds whatever the source holds at that module's FIRST import, so a
# module first imported while a test had the source patched keeps the double after undo.
_SOURCE_BOUND_REEXPORTS = (
    ("hermes_cli.config", "get_env_value"),
    ("hermes_constants", "get_hermes_home"),
    ("hermes_constants", "get_default_hermes_root"),
    ("gateway.config", "load_gateway_config"),
)
_TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
# agent.model_metadata's in-process per-endpoint verdicts (probe path, TCP blackhole, local
# context probe, Bedrock probe failure, endpoint catalog memo): each answers the next file.
_MODEL_METADATA_VERDICT_CACHES = (
    "_endpoint_probe_path_cache", "_endpoint_blackhole_cache", "_LOCAL_CTX_PROBE_CACHE",
    "_BEDROCK_PROBE_FAILURE_CACHE", "_endpoint_model_metadata_cache", "_endpoint_model_metadata_cache_time",
)

_LEAKED_ENV_VARS_TO_CLEAR = (
    "HERMES_CONFIG_BACKEND",
    "HERMES_CONFIG_REMOTE_URL",
    "HERMES_CONFIG_INSTANCE_ID",
    "HERMES_SINGLE_QUERY_SESSION",
    "HERMES_SERVE_HEADLESS",
    "HERMES_LANGUAGE",
)


class _SnapshotLoggers(dict):
    """``logging``'s logger table whose ``values()`` is a snapshot.

    pytest loops over ``loggerDict.values()`` around every test phase to attach its log capture. A
    background thread that outlived its test and imports a module there creates loggers, and the
    phase dies with "dictionary changed size during iteration" in whichever test is running.
    """

    def values(self):
        return list(super().values())


def install_logger_table_snapshots() -> None:
    manager = logging.Logger.manager
    if not isinstance(manager.loggerDict, _SnapshotLoggers):
        manager.loggerDict = _SnapshotLoggers(manager.loggerDict)


def loaded_module(name: str) -> types.ModuleType | None:
    """``sys.modules[name]`` once its import finished, else None.

    A leftover background thread can be importing it right now: it is in ``sys.modules`` already but
    lacks the attributes a reset reads, and it holds nothing an earlier test could have left there.
    """
    mod = sys.modules.get(name)
    return None if getattr(getattr(mod, "__spec__", None), "_initializing", False) else mod


def _is_test_stub_module(mod: object) -> bool:
    """True when *mod* is an in-memory test stub rather than an installed package."""
    if isinstance(mod, (MagicMock, types.SimpleNamespace)):
        return True
    if isinstance(mod, types.ModuleType):
        return bool(mod.__dict__.get("_hermes_test_stub"))
    return False


def install_importorskip_stub_guard() -> None:
    """Make ``pytest.importorskip`` skip when ``sys.modules`` only holds a test stub.

    ``tests/gateway/conftest.py`` registers ``MagicMock`` stubs for optional
    platform SDKs (``telegram``, ``discord``) so unit tests can import adapters
    without the ``messaging`` extra. In a persistent pooled worker, a later
    real-SDK test calling ``pytest.importorskip("telegram")`` would see that
    mock and fail instead of skipping.
    """
    if getattr(pytest.importorskip, "_hermes_stub_guarded", False):
        return

    def _guarded_importorskip(modname: str, minversion: str | None = None, reason: str | None = None, *, exc_type=None):
        existing = sys.modules.get(modname)
        if existing is not None and _is_test_stub_module(existing):
            pytest.skip(reason or f"could not import {modname!r}: only a test stub is loaded", allow_module_level=True)
        root = modname.split(".", 1)[0]
        if root != modname:
            root_mod = sys.modules.get(root)
            if root_mod is not None and _is_test_stub_module(root_mod):
                pytest.skip(reason or f"could not import {modname!r}: only a test stub is loaded", allow_module_level=True)
        kwargs = {"exc_type": exc_type} if exc_type is not None else {}
        return _ORIG_IMPORTORSKIP(modname, minversion=minversion, reason=reason, **kwargs)

    _guarded_importorskip._hermes_stub_guarded = True  # type: ignore[attr-defined]
    pytest.importorskip = _guarded_importorskip  # type: ignore[assignment]


def register_seeded_version_info(seed: object) -> None:
    global _VERSION_INFO_SEED
    _VERSION_INFO_SEED = seed


def capture_initial_singletons_before_test() -> None:
    """Snapshot import-time defaults before a test can mutate them."""
    global _WEB_SERVER_INITIAL_SESSION_TOKEN
    if not _uvicorn_before_file:  # the first test of a file
        _restore_signal_handlers()
        _bind_botocore_to_current_ssl_context()
        for name in _UVICORN_NAMES:
            logger = logging.getLogger(name)
            _uvicorn_before_file[name] = (list(logger.handlers), logger.level, logger.propagate, logger.disabled)
    if _WEB_SERVER_INITIAL_SESSION_TOKEN is None:
        ws = loaded_module("hermes_cli.web_server")
        if ws is not None and isinstance(getattr(ws, "_SESSION_TOKEN", None), str):
            _WEB_SERVER_INITIAL_SESSION_TOKEN = ws._SESSION_TOKEN


def _restore_signal_handlers() -> None:
    """Hand each file the handlers the worker started with.

    Entry points install theirs for the life of a process, some at import (``tui_gateway.entry`` ignores
    Ctrl-C). Collection imports every file of the batch, so this runs before a file rather than after one.
    """
    for sig, handler in _SESSION_SIGNAL_HANDLERS.items():
        if handler is not None and signal.getsignal(sig) != handler:
            signal.signal(sig, handler)


def _bind_botocore_to_current_ssl_context() -> None:
    """Let botocore build whichever ``SSLContext`` is installed when it builds one.

    Production injects ``truststore`` before botocore is imported. Here an earlier file, or the batch's
    collection, imports ``botocore.httpsession`` first and it keeps the stdlib class; once a provider
    client injects, ssl.py's ``options`` setter recurses on that class until RecursionError.
    """
    httpsession = loaded_module("botocore.httpsession")
    if httpsession is not None:
        httpsession.SSLContext = lambda *args, **kwargs: ssl.SSLContext(*args, **kwargs)


def _restore_uvicorn_logging() -> None:
    # Both real test servers and the Hermes listener configure these process-wide loggers.
    # A handler that outlives its file points at the previous capture stream.
    for name, (handlers, level, propagate, disabled) in _uvicorn_before_file.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate
        logger.disabled = disabled
    _uvicorn_before_file.clear()


def _reset_web_server() -> None:
    global _WEB_SERVER_INITIAL_SESSION_TOKEN
    ws = loaded_module("hermes_cli.web_server")
    if ws is not None:
        if _WEB_SERVER_INITIAL_SESSION_TOKEN is None and isinstance(getattr(ws, "_SESSION_TOKEN", None), str):
            _WEB_SERVER_INITIAL_SESSION_TOKEN = ws._SESSION_TOKEN
        elif _WEB_SERVER_INITIAL_SESSION_TOKEN is not None and hasattr(ws, "_SESSION_TOKEN"):
            ws._SESSION_TOKEN = _WEB_SERVER_INITIAL_SESSION_TOKEN
        app = getattr(ws, "app", None)
        state_dict = getattr(getattr(app, "state", None), "_state", None)
        if isinstance(state_dict, dict):
            state_dict.clear()
        # ``_LAST_GATEWAY_RESTART``: a file's fake restart child (no ``poll()``) would answer the next
        # file's restart-failure reads and coalesce its restarts.
        for attr in ("_SSH_OWNER_NONCE", "_SSH_RUNTIME_PURELIB", "_SSH_RUNTIME_MARKER", "_LAST_GATEWAY_RESTART"):
            if hasattr(ws, attr):
                setattr(ws, attr, None)
    da = loaded_module("hermes_cli.dashboard_auth")
    if da is not None and callable(getattr(da, "clear_providers", None)):
        da.clear_providers()
    # /api/status's 10 s topology cache is keyed by collector, not by home: a file's status read
    # would otherwise answer the next file's, scanned under the previous file's HERMES_HOME.
    wsg = loaded_module("hermes_cli.web_server_gateway")
    if wsg is not None:
        wsg._TOPOLOGY_CACHE.update(ts=0.0, data=None, fn=None)
        # A fake import left "running" would refuse the next file's import with 409.
        for actions in (wsg._ACTION_PROCS, wsg._ACTION_COMMANDS, wsg._ACTION_IDS, wsg._ACTION_RESULTS):
            actions.clear()


def _no_gateway_runner() -> None:
    return None


def _reset_gateway_runner() -> None:
    """Point ``gateway.run._gateway_runner_ref`` back at "no gateway", as a fresh process has it.

    A file that started a real gateway leaves its stopped runner (``_draining`` set by the stop's
    final drain) pinned by process registries (cron owners, the cron store listener); the weakref
    then still resolves, and every API server adapter of the next file answers 503
    ``gateway_draining``.
    """
    run_mod = loaded_module("gateway.run")
    if run_mod is not None:
        run_mod._gateway_runner_ref = _no_gateway_runner


def _reset_config_backend() -> None:
    cb = loaded_module("hermes_cli.config_backend")
    if cb is not None:
        if hasattr(cb, "_BOOTSTRAPPED"):
            cb._BOOTSTRAPPED = False
        if hasattr(cb, "_BOOTSTRAP_OWNER"):
            cb._BOOTSTRAP_OWNER = None
        for var_name in ("_REFUSE_LOCKED_OMISSIONS", "_PINNED_KEYS"):
            var = getattr(cb, var_name, None)
            if var is not None and hasattr(var, "set"):
                var.set(())
    remote = loaded_module("plugins.config_backends.remote")
    if remote is not None and callable(getattr(remote, "_reset_for_tests", None)):
        remote._reset_for_tests()


def _reset_env_loader() -> None:
    el = loaded_module("hermes_cli.env_loader")
    if el is None:
        return
    # A dotenv load writes os.environ itself, so no monkeypatch undoes it: put back what each name held
    # before, unless something else has changed it since.
    for name, (baseline, value, _pass) in el.dotenv_publication_record().items():
        if os.environ.get(name) == value:
            if baseline is None:
                del os.environ[name]
            else:
                os.environ[name] = baseline
    for name in (
        "_WARNED_KEYS", "_WARNED_UTF32_PATHS", "_SCOPED_SKIP_LOGGED",
        "_WARNED_UNREADABLE_PATHS", "_SECRET_SOURCES", "_SOURCE_SUPPLIED_NAMES",
        "_LOADED_DOTENV_KEYS", "_MANAGED_DOTENV_KEYS",
        "_SECRET_SOURCE_VALUES_BY_HOME", "_SECRET_SOURCE_RESTORE_BY_HOME",
        "_SECRET_SOURCE_WRITES_BY_HOME", "_RELEASED_BRIDGE_CLAIMS_BY_HOME",
        "_APPLIED_HOMES", "_DOTENV_PUBLISHED",
    ):
        obj = getattr(el, name, None)
        if isinstance(obj, (dict, set)):
            obj.clear()
    if hasattr(el, "_LAUNCH_ENVIRON"):
        el._LAUNCH_ENVIRON = None
    private_urls_env = loaded_module("hermes_cli.private_urls_env")
    if private_urls_env is not None:
        private_urls_env._START_VALUE.clear()
        private_urls_env._WARNED_HOMES.clear()


def _reset_auth_store(*, clear_holders: bool = False) -> None:
    auth = loaded_module("hermes_cli.auth")
    if auth is None:
        return
    if hasattr(auth, "_global_auth_store_cache"):
        auth._global_auth_store_cache = None
    holders = getattr(auth, "_auth_target_lock_holders", None)
    if isinstance(holders, dict):
        for holder in list(holders.values()):
            if getattr(holder, "depth", 0):
                holder.depth = 0
        if clear_holders:
            holders.clear()


def _reset_version_info(is_e2e: bool) -> None:
    if is_e2e or _VERSION_INFO_SEED is None:
        return
    vi = loaded_module("hermes_cli.version_info")
    if vi is not None and hasattr(vi, "_cached_version_info"):
        vi._cached_version_info = _VERSION_INFO_SEED


def _reset_i18n() -> None:
    i18n = loaded_module("agent.i18n")
    if i18n is not None and callable(getattr(i18n, "reset_language_cache", None)):
        i18n.reset_language_cache()


def _reset_persistence() -> None:
    pa = loaded_module("persistence_assembly")
    if pa is None:
        return
    if callable(getattr(pa, "close_all_stores", None)):
        pa.close_all_stores()
    shared = getattr(pa, "_shared", None)
    if not isinstance(shared, dict):
        return
    cache_lock = getattr(pa, "_cache_lock", None)
    if cache_lock is not None:
        with cache_lock:
            entries = list(shared.values())
            shared.clear()
    else:
        entries = list(shared.values())
        shared.clear()
    for entry in entries:
        backend = entry[0] if isinstance(entry, list) and entry else None
        if backend is not None and callable(getattr(backend, "close", None)):
            try:
                backend.close()
            except Exception:
                pass
    tui_srv = loaded_module("tui_gateway.server")
    if tui_srv is not None:
        if hasattr(tui_srv, "_db"):
            tui_srv._db = None
        if hasattr(tui_srv, "_db_error"):
            tui_srv._db_error = None


def _prune_layer_provider_slugs(prov_mod: object, layer_slugs: set[str]) -> None:
    mcs = loaded_module("hermes_cli.models_catalog_static")
    if mcs is None:
        return
    canon = getattr(mcs, "CANONICAL_PROVIDERS", None)
    if not isinstance(canon, list):
        return
    keep = (
        set(getattr(mcs, "_BUILTIN_SLUGS", frozenset()))
        | set(getattr(prov_mod, "_REGISTRY", {}).keys())
        | set(getattr(prov_mod, "_BUNDLED", {}).keys())
    )
    candidates = {p.slug for p in canon} if getattr(prov_mod, "_discovered", False) else layer_slugs
    dropped = [slug for slug in candidates if slug not in keep]
    if not dropped:
        return
    dropped_set = set(dropped)
    canon[:] = [p for p in canon if p.slug not in dropped_set]
    cslugs = getattr(mcs, "_canonical_slugs", None)
    if isinstance(cslugs, set):
        cslugs.difference_update(dropped_set)
    plabels = getattr(mcs, "_PROVIDER_LABELS", None)
    if isinstance(plabels, dict):
        for slug in dropped:
            plabels.pop(slug, None)
    auth_mod = loaded_module("hermes_cli.auth")
    auth_reg = getattr(auth_mod, "PROVIDER_REGISTRY", None) if auth_mod is not None else None
    if isinstance(auth_reg, dict):
        for slug in dropped:
            auth_reg.pop(slug, None)


def _reset_providers() -> None:
    prov_mod = loaded_module("providers")
    if prov_mod is None:
        return
    layers = getattr(prov_mod, "_HOME_LAYERS", None)
    layer_slugs: set[str] = set()
    if isinstance(layers, dict):
        for layer in layers.values():
            reg = getattr(layer, "registry", None)
            if isinstance(reg, dict):
                layer_slugs.update(reg.keys())
        layers.clear()
    if hasattr(prov_mod, "_PROVIDER_LIST_CACHE"):
        prov_mod._PROVIDER_LIST_CACHE = None
    if isinstance(getattr(prov_mod, "_REGISTRY_GENERATION", None), int):
        prov_mod._REGISTRY_GENERATION += 1
    _prune_layer_provider_slugs(prov_mod, layer_slugs)


def _reset_plugins_and_persistence() -> None:
    _reset_persistence()
    plugins_mod = loaded_module("hermes_cli.plugins")
    if plugins_mod is not None and callable(getattr(plugins_mod, "_reset_plugin_managers_for_tests", None)):
        plugins_mod._reset_plugin_managers_for_tests()
    _reset_providers()
    ul = loaded_module("hermes_cli.update_lock")
    if ul is not None:
        own_ct = getattr(ul, "_OWN_CT", None)
        if isinstance(own_ct, dict):
            own_ct.clear()
    hc = loaded_module("hermes_constants")
    if hc is not None and hasattr(hc, "_scratch_pruned_roots"):
        hc._scratch_pruned_roots = EVERY_SCRATCH_ROOT_PRUNED
    pc = loaded_module("hermes_cli.plugin_catalog")
    if pc is not None and hasattr(pc, "_live_fetch_failed_until"):
        # The test network fence fails every real live-catalog fetch, and the failure is remembered
        # for 60 s: the next file would read "catalog unreachable" from a fetch it never made.
        pc._live_fetch_failed_until = 0.0


def _reset_relay_and_pools() -> None:
    rsm = loaded_module("hermes_cli.observability.relay_shared_metrics")
    if rsm is not None:
        if callable(getattr(rsm, "shutdown_runtimes", None)):
            rsm.shutdown_runtimes()
        runtimes = getattr(rsm, "_RUNTIMES", None)
        if isinstance(runtimes, dict):
            runtimes.clear()
        if hasattr(rsm, "_consent_reconcile_done"):
            rsm._consent_reconcile_done = False
    rr = loaded_module("agent.relay_runtime")
    if rr is not None:
        cache = getattr(rr, "_PROFILE_KEY_CACHE", None)
        if isinstance(cache, dict):
            cache.clear()
    tui_srv = loaded_module("tui_gateway.server")
    if tui_srv is not None:
        pool = getattr(tui_srv, "_pool", None)
        if pool is not None and getattr(pool, "_shutdown", False):
            workers = getattr(tui_srv, "_rpc_pool_workers", 4)
            new_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers if isinstance(workers, int) and workers > 0 else 4,
                thread_name_prefix="tui-rpc",
            )
            tui_srv._pool = new_pool
            rpc_disp = loaded_module("tui_gateway.rpc_dispatch")
            if rpc_disp is not None and hasattr(rpc_disp, "_pool"):
                rpc_disp._pool = new_pool
    sched = loaded_module("cron.scheduler")
    if sched is not None:
        # One pool per home a file ticked; they otherwise live until the worker exits.
        sched.discard_parallel_pools(list(sched._parallel_pools))
    bg = loaded_module("agent.subagents.background")
    if bg is not None and getattr(getattr(bg, "_executor", None), "_shutdown", False):
        # A test that joined its worker with ``_executor.shutdown()`` and kept the global would get
        # every later background dispatch (delegate_task, cronjob run) rejected; the next dispatch
        # builds a fresh executor, as in a solo process.
        with bg._executor_lock:
            bg._executor = None
            bg._executor_max_workers = 0
    reg_mod = loaded_module("tools.registry")
    if reg_mod is not None and callable(getattr(reg_mod, "invalidate_check_fn_cache", None)):
        # Module-level verdicts, incl. the 60 s last-good grace: a True one file's real plugin
        # discovery earned would keep a tool (and its dynamic schema's forced rediscovery) live
        # for the next file, whose own probe says False.
        reg_mod.invalidate_check_fn_cache()
    tt = loaded_module("tools.terminal_tool")
    if tt is not None:
        cwds = getattr(tt, "_session_cwd", None)
        if isinstance(cwds, dict):
            cwds.clear()
        # A live env a real agent turn left under the shared "default" container key names the
        # backend for every later task (over TERMINAL_ENV and the task's own env). Cleared in place:
        # test modules hold the dicts by from-import.
        for name in ("_active_environments", "_last_activity"):
            envs = getattr(tt, name, None)
            if isinstance(envs, dict):
                envs.clear()
    ft = loaded_module("tools.builtin.files.tool")
    if ft is not None:
        # The file-ops wrapper cached for those envs outlives them: the next file's first file tool call
        # finds it orphaned and "rescues" its cwd (a directory of the previous file's tmp_path, often
        # deleted) into its own session record, so its commands run there.
        ft.clear_file_ops_cache()


def _reset_approval_state() -> None:
    gate = loaded_module("approval.gate")
    if gate is not None:
        for name in (
            "_session_approved", "_session_yolo", "_launch_yolo_applied",
            "_permanent_approved", "_permanent_approved_by_home", "_denial_tally",
            "_gateway_queues", "_gateway_notify_cbs", "_permanent_baseline_by_home",
        ):
            obj = getattr(gate, name, None)
            if isinstance(obj, (dict, set)):
                obj.clear()
    for mod_name, attrs in (
        ("approval.clarify_gateway", ("_entries", "_session_index")),
        ("approval.slash_confirm", ("_pending",)),
        ("approval.human_wait", ("_human_wait_states",)),
    ):
        mod = loaded_module(mod_name)
        if mod is None:
            continue
        for attr in attrs:
            obj = getattr(mod, attr, None)
            if isinstance(obj, (dict, set)):
                obj.clear()


def _reset_retirement_and_receipts() -> None:
    br = loaded_module("hermes_cli.backend_retirement")
    fence = getattr(br, "retirement", None) if br is not None else None
    if fence is not None and hasattr(fence, "_lock"):
        with fence._lock:
            fence._active = 0
            fence._preparing = False
            fence._token = None
            fence._committed = False
            fence._expires_at = 0.0
    ur = loaded_module("hermes_cli.update_receipt")
    if ur is not None:
        finalized = getattr(ur, "_FINALIZED", None)
        if isinstance(finalized, dict):
            finalized.clear()
    ssh_fs = loaded_module("hermes_cli.ssh_workspace_fs")
    if ssh_fs is not None:
        for attr in ("_BACKENDS", "_DIAL_LOCKS", "_ENDPOINT_LOCKS"):
            obj = getattr(ssh_fs, attr, None)
            if isinstance(obj, dict):
                obj.clear()
    try:
        if os.getcwd() != _INITIAL_CWD and os.path.isdir(_INITIAL_CWD):
            os.chdir(_INITIAL_CWD)
    except OSError:
        if os.path.isdir(_INITIAL_CWD):
            os.chdir(_INITIAL_CWD)


def _reset_startup_snapshots() -> None:
    """Forget process-wide values a solo process would only have after its own startup.

    ``pm.environments._inherited_path`` keeps PATH from before the first startup step that rewrote
    it (kept once per process); once any file reaches such a step, the doctor's PATH check reads
    that file's PATH instead of the next file's monkeypatched one.
    """
    environments = loaded_module("pm.environments")
    if environments is not None and hasattr(environments, "_inherited_path"):
        environments._inherited_path = None
    # The built-in packages register while their module is first imported. When that happens under a
    # test's temporary registry, undoing the patch loses them for the rest of the process.
    registry = loaded_module("pm.registry")
    if registry is not None:
        for name in registry._BUILTIN_MODULES:
            for cls in list(vars(loaded_module(name) or types.SimpleNamespace()).values()):
                if (isinstance(cls, type) and issubclass(cls, registry.Package) and cls.__module__ == name
                        and getattr(cls, "name", "") and cls.name not in registry._packages):
                    registry.register(cls)


def _reset_code_kernels() -> None:
    """End the ``execute_code`` sessions a file left open; production ends them at process exit."""
    kernels = loaded_module("tools.code_kernel")
    if kernels is not None:
        kernels.shutdown_all_kernels()


def _reset_process_registry() -> None:
    """Start the next file on an empty ``process_registry``, as a solo process does.

    Background delegations, cron ``run`` dispatches and watched processes push their completion
    events onto this process-wide queue; most tests that dispatch one never drain it, so the next
    file's ``completion_queue.empty()`` assertions read another file's events. Sessions linger
    the same way: a killed process stays in ``_finished`` (the CLI dock lists it for
    ``RETAIN_SECONDS``) and a hand-injected fake stays in ``_running``, so the next file's dock
    paints another file's Processes block. Cleared in place: tests hold the registry by import.

    ``kill_process`` returns before the killed session's reader thread drains; that reader's own
    ``_move_to_finished`` writes ``_finished`` unconditionally, so it is joined (bounded, outside
    the registry lock it needs) before the clear. A live leaked process's reader is not waited on.
    """
    pr = loaded_module("terminal_backends.process_registry")
    registry = getattr(pr, "process_registry", None) if pr is not None else None
    if registry is not None:
        with registry._lock:
            sessions = [*registry._running.values(), *registry._finished.values()]
        deadline = time.monotonic() + 2.0
        for session in sessions:
            reader = session._reader_thread
            if session.exited and reader is not None:
                reader.join(max(0.0, deadline - time.monotonic()))
        registry.completion_queue = queue.Queue()
        with registry._lock:
            registry._running.clear()
            registry._finished.clear()


def _reset_update_attempt() -> None:
    """End the ``hermes update`` attempt a test left armed past its commit point.

    ``cmd_update`` keeps its commit-point state for the process; the next attempt clears it at
    its start. In a shared worker, a test that only drives the fleet restart would otherwise
    read the earlier test's attempt as past the commit point and skip the stale-unit check.
    """
    commit = loaded_module("hermes_cli.update_cmd_commit")
    if commit is not None:
        commit.begin_update_attempt()


def _reset_process_owners() -> None:
    """Forget owners a file left behind that a solo process would not have yet."""
    ownership = loaded_module("gateway.runtime_ownership")
    if ownership is not None:
        # A test's fake writer keeps ``close()`` from releasing any home; a real live one still does
        # (a thread, or the cron ticker that wraps one). ``start`` is all a registered writer must have.
        owner = ownership.process_ownership
        with owner._mutex:
            owner._writers[:] = [w for w in owner._writers if not _is_test_double(w.start)]
            owner.close()
    pause = loaded_module("hermes_cli.update_cmd_posix_pause")
    if pause is not None:
        # The run's pause token caches its verdict: one test's "gateway PID N still running" would
        # refuse every later checkout move in the process.
        pause._RUN = None
    runtime = loaded_module("hermes_cli.local_runtime.bootstrap")
    if runtime is not None:
        # The booted engine answers hardware probes ahead of the next file's configured one.
        runtime._SUPERVISOR = runtime._SERVING_ENGINE = None


def _restore_module_bindings() -> None:
    """Undo what a test's patches leave in module namespaces after monkeypatch's own undo.

    ``pm`` resolves its API lazily, so a patch of ``pm.<name>`` reads (and later "restores") whatever
    the home module held then, which may be the test's own double: drop the resolved names, the next
    read resolves again. A test that evicts and restores ``sys.modules`` entries leaves the parent
    package's attribute on the evicted copy, so ``import a.b as x`` and ``from a.b import y`` see
    different modules: point it back at the loaded one.
    """
    pm = loaded_module("pm")
    if pm is not None:
        for name in pm._HOME:
            pm.__dict__.pop(name, None)
    for name, module in list(sys.modules.items()):
        parent, _, child = name.rpartition(".")
        package = sys.modules.get(parent) if parent else None
        # A bare stub (no spec) or a module still being imported never replaces a real one.
        if (isinstance(module, types.ModuleType) and isinstance(package, types.ModuleType)
                and getattr(module, "__spec__", None) is not None and loaded_module(name) is module):
            bound = package.__dict__.get(child)
            if isinstance(bound, types.ModuleType) and bound is not module and bound.__name__ == name:
                setattr(package, child, module)


def _reset_truststore_injection() -> None:
    """Undo a mid-run ``truststore.inject_into_ssl()`` so the next file starts on the
    ``ssl.SSLContext`` the session started with, as it would solo.

    Production injects once at process start (pm/launch.py, hermes_cli.main), before any HTTPS
    library binds the class. Here the first test that builds a provider client reaches
    ``agent.ssl_verify.install_truststore()`` mid-process, after ``botocore.httpsession`` bound
    the stdlib class at import; ssl.py's ``options`` setter resolves ``SSLContext`` through the
    module global, so every context botocore builds afterwards recurses into RecursionError.
    """
    api = loaded_module("truststore._api")
    if api is None or ssl.SSLContext is _SESSION_SSL_CONTEXT or _SESSION_SSL_CONTEXT is not api._original_SSLContext:
        return
    api.extract_from_ssl()
    ssl_verify = loaded_module("agent.ssl_verify")
    if ssl_verify is not None:
        ssl_verify._installed = None
        ssl_verify._CA_CONTEXTS.clear()


def _reset_contextvars() -> None:
    specs: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = (
        ("hermes_scope", (("_STATE", None),)),
        ("gateway.session_policy", (("_ACTIVE_POLICY", None), ("_TURN_PROFILE", None))),
        ("gateway.hosted_room_execution_policy", (("_CURRENT_POLICY", None), ("_PROFILE_ROUTED", False))),
        ("agent.relay_runtime", (("_CURRENT_TURN", None), ("_MANAGED_CALLBACK_DEPTH", 0))),
        ("hermes_cli.update_receipt", (("_current", None), ("_scope_terminal", None))),
        # turn_trace_begin() sets the trace without a reset (production runs it in the turn's own
        # task); a test driving the turn runner in the main context leaves it for later files.
        ("agent.stream_diag", (("TURN_TRACE", None),)),
        (
            "approval.context",
            (
                ("_approval_session_key", ""),
                ("_approval_turn_id", ""),
                ("_approval_tool_call_id", ""),
                ("_approval_session_id", ""),
                ("_hermes_interactive_ctx", None),
            ),
        ),
    )
    for mod_name, entries in specs:
        mod = loaded_module(mod_name)
        if mod is None:
            continue
        for attr, default in entries:
            var = getattr(mod, attr, None)
            if var is not None and hasattr(var, "set"):
                var.set(default)
    # ``clear_session_vars`` sets every session var to ``""`` (explicitly cleared), not back to
    # "never bound", and pytest runs every test in the main thread's context: one file's
    # set/clear pair then masks ``HERMES_SESSION_*`` env that a later file sets with monkeypatch.
    session_context = loaded_module("gateway.session_context")
    if session_context is not None:
        session_context.reset_session_vars()
        session_context._session_context_engaged = False


def _reset_speech_interrupt_latch() -> None:
    """Drop a barge-in latch a test set but no turn consumed.

    ``speech.synthesis.streaming`` keeps one process-wide "the user interrupted the spoken reply"
    latch (120 s TTL) that the next submitted turn takes and prepends as a model note. A test that
    latches it (``prompt.submit`` with ``interrupted``, a TTS cut, a listener trip) without running
    a turn leaves it set, and the next file's first turn sees ``[Note: ...]`` before its prompt.
    """
    streaming = loaded_module("speech.synthesis.streaming")
    if streaming is not None:
        streaming._interrupted_at = None


def _reset_httpx_error_map() -> None:
    """Let httpx rebuild its httpcore-to-httpx error table from the httpcore loaded now.

    httpx imports httpcore only when its first client is built. When a test does that inside a
    ``patch.dict(sys.modules)`` window, httpcore is dropped as the window closes and the next client
    loads a second copy, but the table still names the first copy's classes: from then on a refused
    connection slips past every ``except httpx.HTTPError``.
    """
    transports = loaded_module("httpx._transports.default")
    if transports is not None:
        transports.HTTPCORE_EXC_MAP = {}


def _is_test_double(value: object) -> bool:
    if isinstance(value, NonCallableMock):
        return True
    code = getattr(value, "__code__", None)
    return code is not None and os.path.abspath(code.co_filename).startswith(_TESTS_DIR)


def _restore_source_bound_reexports() -> None:
    """Re-bind every loaded module's copy of a ``_SOURCE_BOUND_REEXPORTS`` function that is a
    test double back to its source's function.

    By the file boundary every monkeypatch is undone, so the source holds the real function again;
    a module first imported under the patch still holds the double (e.g. ``cron.jobs`` keeps a
    dead ``tmp_path`` as its ambient home and the next file's jobs are not found). Only doubles
    defined under ``tests/`` (or mocks, or a dict's method) are replaced: a production module's own same-named
    function stays.
    """
    sources = [(loaded_module(src), name) for src, name in _SOURCE_BOUND_REEXPORTS]
    sources = [(src, name) for src, name in sources if src is not None]
    for mod in list(sys.modules.values()):
        if not isinstance(mod, types.ModuleType):
            continue
        namespace = mod.__dict__
        origin = namespace.get("__file__")
        if isinstance(origin, str) and os.path.abspath(origin).startswith(_TESTS_DIR):
            continue
        for source, name in sources:
            value = namespace.get(name)
            # A built-in method is a double too: tests patch in a dict's ``get``.
            if mod is not source and (_is_test_double(value) or isinstance(value, types.BuiltinMethodType)):
                namespace[name] = getattr(source, name)


def reset_test_state_after_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Reset leaked process singletons after *item*'s fixtures have torn down."""
    is_e2e = "e2e" in item.path.parts
    crossing_file = nextitem is None or item.path != nextitem.path
    _reset_config_backend()
    _reset_env_loader()
    _reset_auth_store(clear_holders=crossing_file)
    _reset_version_info(is_e2e)
    _reset_i18n()
    _reset_update_attempt()
    _reset_speech_interrupt_latch()
    _reset_httpx_error_map()
    if crossing_file:
        for env_key in _LEAKED_ENV_VARS_TO_CLEAR:
            os.environ.pop(env_key, None)
        metadata = loaded_module("agent.model_metadata")
        if metadata is not None:
            # A failed localhost probe in one file must not answer the next file's HTTP probe.
            for cache in _MODEL_METADATA_VERDICT_CACHES:
                getattr(metadata, cache).clear()
        tool_context = loaded_module("tools.context")
        if tool_context is not None:
            # A Stop a test left pending (by design: "a Stop during turn-end settlement stays
            # pending") marks the MAIN thread interrupted, so the next file's tool-activity
            # heartbeat, which exits on its worker's interrupt bit, never stamps. Dead threads'
            # bits go too (a new thread can reuse the ident); a live leaked worker keeps its Stop.
            alive = {t.ident for t in threading.enumerate()} - {threading.main_thread().ident}
            with tool_context._lock:
                for bits in (tool_context._interrupted_threads, tool_context._yield_threads):
                    bits.intersection_update(alive)
                for tid in list(tool_context._interrupt_reasons):
                    if tid not in alive:
                        del tool_context._interrupt_reasons[tid]
        _restore_module_bindings()
        _restore_source_bound_reexports()
        _restore_uvicorn_logging()
        _reset_web_server()
        _reset_gateway_runner()
        _reset_plugins_and_persistence()
        _reset_relay_and_pools()
        _reset_approval_state()
        _reset_retirement_and_receipts()
        _reset_startup_snapshots()
        _reset_code_kernels()
        _reset_process_registry()
        _reset_process_owners()
        _reset_contextvars()
        _reset_truststore_injection()
