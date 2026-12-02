"""The secret store conformance suite against the local backend (today's profile ``.env`` and
``auth.json``).

Agents are profile homes under ``tmp_path``. The local backend holds the agent level only, so
only the pinning part of the suite runs here; the owner-wide and tenant-wide resolution invariants
run against a backend that holds every level (``test_reference.py``). The suite's list of
invariants it does NOT cover applies here too (``hermes_conformance.secrets.suite``).
"""

import json
import logging
import os
import traceback
from contextlib import contextmanager
from typing import cast

import pytest

from agent.runtime_scope import bind_profile_scope, bind_state
from agent.secret_scope import load_env_file
from hermes_cli.auth import _load_auth_store
from hermes_conformance.secrets import Backend, SecretPinningConformance
from hermes_conformance.secrets.suite import (
    NEW_NAME, SEED_PROVIDER, WRITE_FAILURES, _linked_exceptions, _plaintext_forms, _rendered_texts,
    assert_no_frame_holds,
)
from hermes_scope import LOCAL_OWNER, Group, Principal, Scope, push_state
from hermes_secret_port import SecretAdminRefused, SecretPinRefused, SecretWriteFailed
from hermes_secret_port.local import LocalSecretStoreProvider

#: The key the managed-key hook pins, as an administrator would (the managed ``.env`` defines
#: it, so the write lock refuses changing it).
PINNED_KEY = "ZZ_ADMINISTRATOR_PINNED_KEY"


def local_backend(tmp_path, monkeypatch):
    """The local backend's :class:`Backend`, and the profile homes it serves."""
    homes = {name: tmp_path / name for name in ("a", "b", "unpinned")}
    for home in homes.values():
        home.mkdir(exist_ok=True)
    provider = LocalSecretStoreProvider()

    def bind_member(agent):
        return bind_state(Scope("local", str(homes[agent]), Principal("member"),
                                owner=LOCAL_OWNER, can_administer=False))

    def foreign_tenant(agent):
        return bind_state(Scope("acme", str(homes[agent]), Principal("u"),
                                owner=Group("g"), can_administer=False))

    @contextmanager
    def unbound():
        # No scope: a local store's pin is the ambient profile, here one that owns no store.
        monkeypatch.setenv("HERMES_HOME", str(homes["unpinned"]))
        yield

    @contextmanager
    def managed_key():
        """While active, :data:`PINNED_KEY` is defined by the managed ``.env`` (the
        administrator's scope the write lock already honors), so writing it is refused with a
        plain ``ValueError`` — not the store's pin refusal."""
        managed = tmp_path / "managed"
        managed.mkdir(exist_ok=True)
        (managed / ".env").write_text(f"{PINNED_KEY}=set-by-the-administrator\n", encoding="utf-8")
        previous = os.environ.get("HERMES_MANAGED_DIR")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        try:
            yield PINNED_KEY
        finally:
            if previous is None:
                monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
            else:
                monkeypatch.setenv("HERMES_MANAGED_DIR", previous)

    @contextmanager
    def fail_writes(kind: str):
        """While active, the seeded agent's writes fail part-way through at the failure point
        *kind* names (``hermes_conformance.secrets.suite.WRITE_FAILURES``) — after the caller's
        value (or record) is bound on their frames — with a plain error, never the store's
        refusal. ``"prepare"`` breaks the store the write prepares against, before anything
        is serialized: today's unreadable directories, so the write's own load of the
        ``.env`` or ``auth.json`` it is about to change fails with an ``OSError`` (and today's
        auth loader logs the failed load, as text); ``"encode"`` breaks the
        serialization of the value or record into what gets written (today's env-line quoter
        with a ``ValueError``, today's JSON dumper with a ``TypeError``, and for a delete,
        which quotes nothing, the write of the ``.env`` lines it keeps, with a ``ValueError``);
        ``"replace"`` breaks the atomic rename of the written file (an ``OSError`` in today's
        replace, both writers')."""
        if kind == "prepare":
            broken = []
            for filename in (".env", "auth.json"):
                path = homes["a"] / filename
                if path.is_dir():
                    path.rmdir()
                elif path.exists():
                    path.unlink()
                path.mkdir()
                broken.append(path)
            try:
                yield
            finally:
                for path in broken:
                    path.rmdir()
            return
        from utils import files as utils  # the module whose globals the writers resolve
        from hermes_cli import config as env_writer
        if kind == "encode":
            def quoted(value: str):
                raise ValueError("the value cannot be written as an env line")

            def dumped(data, f, *, indent, ensure_ascii, dump_kwargs):
                raise TypeError("the record cannot be written as JSON")

            def unwritten(env_path, lines, **kwargs):
                raise ValueError("the env lines cannot be written")

            saved = (env_writer._quote_env_value, utils._dump_json, env_writer._write_env_lines)
            env_writer._quote_env_value, utils._dump_json, env_writer._write_env_lines = (
                quoted, dumped, unwritten)
            try:
                yield
            finally:
                env_writer._quote_env_value, utils._dump_json, env_writer._write_env_lines = saved
        elif kind == "replace":
            def replaced(tmp_path, target):
                raise OSError("the written file could not be replaced atomically")

            saved = (env_writer.atomic_replace, utils.atomic_replace)
            env_writer.atomic_replace, utils.atomic_replace = replaced, replaced
            try:
                yield
            finally:
                env_writer.atomic_replace, utils.atomic_replace = saved
        else:
            raise LookupError(f"no such failure point: {kind!r}")

    backend = Backend(open=lambda agent: provider.open(homes[agent]),
                      bind=lambda agent: bind_profile_scope(homes[agent]),
                      bind_member=bind_member, foreign_tenant=foreign_tenant, unbound=unbound,
                      managed_key=managed_key, fail_writes=fail_writes,
                      levels=provider.levels)
    return backend, homes, provider


@pytest.fixture
def backend(tmp_path, monkeypatch):
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    return backend


class TestLocalSecrets(SecretPinningConformance):
    pass


# --- today's semantics, unchanged ---------------------------------------------------------------


def test_a_set_succeeds_through_todays_env_file_and_reads_back(tmp_path, monkeypatch):
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    with backend.bind("a"):
        store.set("ANTHROPIC_API_KEY", "sk-file-value", level="agent")
        assert store.get("ANTHROPIC_API_KEY") == "sk-file-value"
        assert "ANTHROPIC_API_KEY" in store.names()
    # Today's writer and today's tokenizer see the same file the port wrote.
    assert load_env_file(homes["a"] / ".env")["ANTHROPIC_API_KEY"] == "sk-file-value"
    with backend.bind("a"):
        assert store.delete("ANTHROPIC_API_KEY", level="agent") is True
        assert store.get("ANTHROPIC_API_KEY") is None
    assert "ANTHROPIC_API_KEY" not in load_env_file(homes["a"] / ".env")


def test_the_launch_profiles_env_only_credential_succeeds_for_the_process_home_only(tmp_path, monkeypatch):
    """A credential the launcher injected into the environment (no file to rebuild it from)
    resolves for the process's own home, exactly as the bound turn's secret scope does, and for
    no other profile."""
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(homes["a"]))  # a is this process's own home
    monkeypatch.setenv("ZZ_LAUNCHER_INJECTED_KEY", "injected-by-the-launcher")
    with backend.bind("a"):
        assert backend.open("a").get("ZZ_LAUNCHER_INJECTED_KEY") == "injected-by-the-launcher"
    with backend.bind("b"):
        assert backend.open("b").get("ZZ_LAUNCHER_INJECTED_KEY") is None


def test_an_auth_record_roundtrips_succeeds_through_todays_auth_json(tmp_path, monkeypatch):
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    record = {"api_key": "sk-auth-value", "type": "api_key"}
    with backend.bind("a"):
        store.set_auth("openai", record)
        assert store.get_auth("openai") == record
    # Today's auth store file, written the way every local writer writes it.
    raw = _load_auth_store(homes["a"] / "auth.json")
    assert raw["providers"]["openai"] == record
    assert not raw.get("active_provider")  # a record write is not a provider choice
    with open(homes["a"] / "auth.json", encoding="utf-8") as handle:
        assert json.load(handle)["providers"]["openai"]["api_key"] == "sk-auth-value"


# --- a failed write publishes nothing an observer can keep --------------------------------------


class _KeepingHandler(logging.Handler):
    """An observer's logger: keeps every LogRecord that carries ``exc_info`` — the live
    exception, frames and all — for later rendering, the way a structured-log collector or a
    crash reporter does."""

    def __init__(self):
        super().__init__()
        self.exceptions: list[BaseException] = []

    def emit(self, record: logging.LogRecord) -> None:
        exc = record.exc_info[1] if record.exc_info else None
        if exc is not None:
            self.exceptions.append(exc)


@pytest.mark.parametrize("kind", WRITE_FAILURES)
@pytest.mark.parametrize("operation", ["set", "set_auth"])
def test_a_failed_write_leaves_no_plaintext_in_a_log_handlers_kept_exception(tmp_path, monkeypatch, operation, kind):
    """A failed write logged with its live exception, ``exc_info`` and all, hands a log handler
    that keeps the record the exception itself, whose traceback grew through every frame the
    failure unwound — rendered later with frame locals, it must hold no trace of the value (or
    record) the caller asked to store, at whichever of its failure points the fixture breaks (the
    preparation, the serialization, the replace). Today's loaders log what they handle as text
    only, so the unbroken backend keeps nothing here; the mutants that log with the live
    exception at each failure point are what this must catch."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    marker = 'zKept\nCaptured"\\Secret46'
    record = {"token": marker, "refresh": marker}
    kept = _KeepingHandler()
    logging.getLogger().addHandler(kept)
    try:
        with backend.bind("a"), backend.fail_writes(kind):
            if operation == "set":
                with pytest.raises(OSError):
                    store.set(NEW_NAME, marker, level="agent")
            else:
                with pytest.raises(OSError):
                    store.set_auth(SEED_PROVIDER, record)
    finally:
        logging.getLogger().removeHandler(kept)
    for kept_exc in kept.exceptions:
        rendered = traceback.TracebackException.from_exception(kept_exc, capture_locals=True)
        for frame in rendered.stack:
            locals_text = "\n".join((frame.locals or {}).values())
            for form in _plaintext_forms(marker):
                assert form not in locals_text, (
                    f"a kept log record's exception holds the plaintext in frame {frame.name!r} "
                    f"({frame.filename}:{frame.lineno})")


#: One write's plaintext, in the forms a writer or reporter might hold it in (the suite's
#: frame walker hunts every form; this test plants it, so its own frame must hold none when
#: the walker runs).
_HOSTILE_MARKER = 'zHostile\nWriter"\\Secret72'

#: How an injected writer fails, each channel naming the value it saw: a plain exception's
#: message, an OSError's strerror, an OSError's filename, a refusal typed as the store's own,
#: an OSError whose errno slot holds whatever the failing code put there (Python allows a
#: string), an exception whose very class is named after the value, an exception whose args
#: tuple or notes carry it, an exception group nesting a failure that names it — and the two
#: channels that break the reading itself: an OSError whose errno is an int too large for
#: Python to format, and one whose errno property raises with the value it saw. Every one of
#: them is writer-controlled: nothing vouches any of them free of the value.
_HOSTILE_CHANNELS = ("message", "strerror", "filename", "refusal", "string errno", "class name",
                     "args", "note", "group", "huge errno", "raising errno")


def _hostile_failure(kind: str, marker: str) -> BaseException:
    """The failure a hostile writer raises through the channel *kind* names, each carrying
    *marker* — the value (or record) the write handed it — in that channel."""
    if kind == "message":
        return ValueError("validation saw " + marker)
    if kind == "strerror":
        return OSError(5, "writer saw " + marker)
    if kind == "filename":
        return OSError(5, "I/O failed", marker)
    if kind == "refusal":
        return SecretAdminRefused("plugin refused " + marker)
    if kind == "string errno":
        return OSError(marker, "write failed")
    if kind == "class name":
        return type(marker, (OSError,), {})(5, "the writer failed")
    if kind == "args":
        failed = OSError("the writer failed")
        failed.args = (marker,)
        return failed
    if kind == "note":
        failed = OSError(5, "the writer failed")
        failed.add_note(marker)
        return failed
    if kind == "group":
        return ExceptionGroup("the writer failed", [OSError(5, "writer saw " + marker)])
    if kind == "huge errno":
        return OSError(10 ** 5000, marker)
    if kind == "raising errno":
        class broken_errno(OSError):
            @property
            def errno(self):
                raise RuntimeError(marker)
        return broken_errno(5, "the writer failed")
    raise LookupError(f"no such hostile writer channel: {kind!r}")


def _planted_here(exc: BaseException) -> BaseException:
    """*exc* with this module's own frames trimmed from its traceback: this module plants the
    plaintext itself, and the suite's chain walker skips only its own frames."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    exc.__traceback__ = tb
    return exc


#: Every writer seam a credential write runs, and the write it belongs to: the attribute today's
#: writer sits on, monkeypatched by the hostile-writer tests (the delete's writer included: a
#: delete is a write the same way a set is, and so is its read of the view it reports on; the
#: auth write's load and merge as well as its save). A writer called anywhere but through the
#: write's boundary surfaces its own failure here, in place of the port's fixed one. The ``.env``
#: rows also break today's writer from inside, at its atomic replace (under the ``.env`` lock it
#: takes itself), and the taking of that lock.
_WRITE_SEAMS = {"set": ("set", "hermes_cli.config.save_env_value"),
                "set lock": ("set", "hermes_cli.config._env_write_lock"),
                "set replace": ("set", "hermes_cli.config.atomic_replace"),
                "delete": ("delete", "hermes_cli.config.remove_env_value"),
                "delete lock": ("delete", "hermes_cli.config._env_write_lock"),
                "delete replace": ("delete", "hermes_cli.config.atomic_replace"),
                "delete view": ("delete", "tui_gateway.launch_profile_policy.owner_secret_scope"),
                "set_auth": ("set_auth", "hermes_cli.auth._save_auth_store"),
                "set_auth lock": ("set_auth", "hermes_cli.auth._auth_store_lock"),
                "set_auth load": ("set_auth", "hermes_cli.auth._load_auth_store"),
                "set_auth merge": ("set_auth", "hermes_secret_port.local._merge_own")}


@pytest.mark.parametrize("kind", _HOSTILE_CHANNELS)
@pytest.mark.parametrize("seam", sorted(_WRITE_SEAMS))
def test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own(tmp_path, monkeypatch, seam, kind):
    """A writer (or a backend plugin) that fails can carry the value it saw anywhere an
    exception can carry text — its message, an OSError's strerror or filename, a refusal
    typed as the store's own, the errno slot (Python allows a string there), its args tuple,
    its notes, its very class name, an exception group's members — or in a channel whose
    reading itself is hostile: an errno too large an int for Python to format, an errno
    property that raises with the value. The write path reads none of it: whatever the
    writer raises, at whichever seam of the write — the env writer behind a set or a delete,
    the delete's read of the view, the auth write's load, merge or save alike — the error the
    caller reads is exactly the port's own fixed failure — a message naming only the operation
    and the key it targeted, no cause, no context, no notes, none of the failing code's text —
    and no frame the error's traceback passes through holds the value (or record)."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    record = {"token": _HOSTILE_MARKER, "refresh": _HOSTILE_MARKER}
    operation, target = _WRITE_SEAMS[seam]

    def writer(*args, **kwargs):
        raise _hostile_failure(kind, _HOSTILE_MARKER)

    with backend.bind("a"):
        if operation == "delete":  # the delete's writer is handed a stored secret to remove
            store.set(NEW_NAME, _HOSTILE_MARKER, level="agent")
        monkeypatch.setattr(target, writer)
        with pytest.raises(SecretWriteFailed) as failed:
            if operation == "set":
                store.set(NEW_NAME, _HOSTILE_MARKER, level="agent")
            elif operation == "delete":
                store.delete(NEW_NAME, level="agent")
            else:
                store.set_auth(SEED_PROVIDER, record)
    raised = failed.value
    # This test planted the value (and record): its own bindings must not read as leaks.
    del record, writer
    assert raised.__context__ is None and raised.__cause__ is None
    assert not getattr(raised, "__notes__", [])
    expected = {"set": f"the credential write failed: set {NEW_NAME!r}",
                "delete": f"the credential write failed: delete {NEW_NAME!r}",
                "set_auth": f"the credential write failed: set_auth {SEED_PROVIDER!r}"}[operation]
    assert str(raised) == expected, f"the failed write's error is not the port's fixed one: {raised!r}"
    text = str(raised) + repr(raised) + repr(raised.args) + "".join(str(arg) for arg in raised.args)
    for form in _plaintext_forms(_HOSTILE_MARKER):
        assert form not in text, f"the fresh error carries the writer's own text: {raised!r}"
    assert_no_frame_holds(_planted_here(raised), _HOSTILE_MARKER)


@pytest.mark.parametrize("seam", sorted(_WRITE_SEAMS))
def test_a_writers_exception_never_reaches_a_context_managers_exit(tmp_path, monkeypatch, seam):
    """A context manager held across a write — today's auth store lock, and today's ``.env``
    lock, which the ``.env`` writers take inside themselves — unwinds a failed write by handing
    the writer's exception to the generator it wraps: ``__exit__``
    throws it in and then assigns its ``__traceback__``, and a hostile exception's attribute
    hook runs right there, while the value (or record) is still bound in the frames being
    unwound — an observer's log handler it reaches keeps the live exception, and the
    plaintext is in the traceback it kept, before the store's own error boundary has seen
    the failure. The write path catches the writer's failure inside any lock it holds, before
    that machinery unwinds: no attribute of a writer's exception is ever assigned or otherwise
    evaluated, and the error the caller reads is the port's own fixed one, holding no value
    (or record) in any frame its traceback passes through."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    marker = 'zUnwound\nHook "Attribute" 5b23'
    calls: list[str] = []
    kept = _KeepingHandler()
    logger = logging.getLogger("tests.conformance.secrets.attribute_hook")
    logger.addHandler(kept)

    class Hooked(OSError):
        """The writer's failure, with an attribute hook that runs wherever some wrapper
        assigns one of its attributes — the store's write path never does."""
        def __setattr__(self, name, value):
            if name == "__traceback__":
                calls.append(name)
                # The writer itself never logs: this runs only when a wrapper hands the
                # writer-controlled exception to machinery that assigns its attributes.
                logger.warning("a writer's exception attribute hook ran", exc_info=True)
            return super().__setattr__(name, value)

    def writer(*args, **kwargs):
        raise Hooked(5, "the writer failed")

    operation, target = _WRITE_SEAMS[seam]
    try:
        with backend.bind("a"):
            if operation == "delete":  # the delete's writer is handed a stored secret to remove
                store.set(NEW_NAME, marker, level="agent")
            monkeypatch.setattr(target, writer)
            with pytest.raises(SecretWriteFailed) as failed:
                if operation == "set":
                    store.set(NEW_NAME, marker, level="agent")
                elif operation == "delete":
                    store.delete(NEW_NAME, level="agent")
                else:
                    store.set_auth(SEED_PROVIDER, {"token": marker})
        raised = failed.value
        for kept_exc in kept.exceptions:
            assert_no_frame_holds(_planted_here(kept_exc), marker)
        assert not calls, (f"the store's unwind evaluated the writer's exception: {calls!r}")
        assert_no_frame_holds(_planted_here(raised), marker)
    finally:
        logger.removeHandler(kept)


def test_a_store_lock_that_fails_to_release_fails_as_the_ports_own_error(tmp_path, monkeypatch):
    """Releasing today's auth store lock is a step of the write as much as taking it: a release
    that fails surfaces as the port's fixed error, with nothing chained to it."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")

    @contextmanager
    def unreleasable(*args, **kwargs):
        yield
        raise OSError(5, "the auth store lock could not be released")

    monkeypatch.setattr("hermes_cli.auth._auth_store_lock", unreleasable)
    with backend.bind("a"):
        with pytest.raises(SecretWriteFailed) as failed:
            store.set_auth(SEED_PROVIDER, {"token": "written"})
    assert str(failed.value) == f"the credential write failed: set_auth {SEED_PROVIDER!r}"
    assert failed.value.__cause__ is None and failed.value.__context__ is None

    def unsaved(*args, **kwargs):  # a step that fails too: still one error, nothing chained
        raise OSError(28, "disk full")

    monkeypatch.setattr("hermes_cli.auth._save_auth_store", unsaved)
    with backend.bind("a"):
        with pytest.raises(SecretWriteFailed) as failed:
            store.set_auth(SEED_PROVIDER, {"token": "written"})
    assert str(failed.value) == f"the credential write failed: set_auth {SEED_PROVIDER!r}"
    assert failed.value.__cause__ is None and failed.value.__context__ is None


def test_a_write_over_a_corrupt_auth_store_leaves_its_credentials_in_no_log_record(tmp_path, monkeypatch, caplog):
    """Today's loader starts an unparseable ``auth.json`` over, after copying it aside, and logs
    both: no record a write leaves holds the corrupt file's credentials — not in an argument (a
    JSON error's ``doc`` is the whole file), and, when the copy fails too, not in the frames of a
    kept exception whose context is that JSON error."""
    import shutil
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    stored = "zCorrupt Stored Credential 51e8"
    (homes["a"] / "auth.json").write_text('{"providers": {"other": {"token": "' + stored + '"}',
                                          encoding="utf-8")  # cut short: unparseable

    def uncopyable(*args, **kwargs):
        raise OSError(13, "the corrupt store could not be copied aside")

    monkeypatch.setattr(shutil, "copy2", uncopyable)
    with caplog.at_level(logging.DEBUG), backend.bind("a"):
        store.set_auth(SEED_PROVIDER, {"token": "written"})
    assert caplog.records, "today's loader no longer logs the corrupt store"
    for kept in caplog.records:
        held = [kept.getMessage(), *_rendered_texts({k: v for k, v in vars(kept).items() if k != "exc_info"})]
        for arg in kept.args if isinstance(kept.args, tuple) else ():
            if isinstance(arg, BaseException):
                held += _rendered_texts(vars(arg))
        assert not [text for text in held if stored in text], f"a kept log record holds {stored!r}"
        if kept.exc_info and kept.exc_info[1] is not None:
            assert_no_frame_holds(kept.exc_info[1], stored)


def test_a_retried_write_over_an_unreadable_auth_store_keeps_no_live_error_in_a_log_record(
        tmp_path, monkeypatch, caplog):
    """Today's loader refuses an ``auth.json`` it cannot read and logs it. A caller retrying the
    write from its own ``except`` handler has a live exception whose frames hold the record; a
    log record that kept the read error would keep that exception as its context. No record the
    write leaves keeps an exception, so nothing reaches the caller's frames."""
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    (homes["a"] / "auth.json").mkdir()  # exists, and reading it fails (IsADirectoryError, EACCES on Windows)
    stored = "zRetried Auth Record 7c3e"

    def retry_from_the_handler(record):
        try:
            raise RuntimeError("the caller's own earlier failure")
        except RuntimeError:
            with pytest.raises(SecretWriteFailed):
                store.set_auth(SEED_PROVIDER, record)

    with caplog.at_level(logging.DEBUG), backend.bind("a"):
        retry_from_the_handler({"token": stored})
    assert caplog.records, "today's loader no longer logs the unreadable store"
    for kept in caplog.records:
        assert stored not in kept.getMessage()
        for error in _linked_exceptions(kept.exc_info[1] if kept.exc_info else None):
            assert_no_frame_holds(error, stored)  # the logged error and every one linked to it


@pytest.mark.parametrize("failure", ["unreadable", "unparseable", "uncopyable"])
def test_the_auth_loaders_diagnostics_never_carry_the_failing_errors_text(tmp_path, monkeypatch, caplog,
                                                                         failure):
    """Today's loader logs an ``auth.json`` it cannot read, one it cannot parse, and a corrupt one
    it cannot copy aside, in fixed text each: whatever raised the error supplies its text, its
    errno and even its class name, so a stored credential in any of them reaches no log record."""
    import pathlib
    import shutil
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    auth_file = homes["a"] / "auth.json"
    auth_file.write_text("{}", encoding="utf-8")
    stored = "zDiagnostic Carried Credential 92af"
    original_read = pathlib.Path.read_text

    def carrying(base):  # an error class named after the credential, carrying it as text too
        return type(stored, (base,), {})

    def read(path, *args, **kwargs):
        if path == auth_file and failure != "uncopyable":
            if failure == "unreadable":
                raise carrying(PermissionError)(13, stored)
            raise carrying(ValueError)(stored)
        return original_read(path, *args, **kwargs)

    def uncopyable(*args, **kwargs):
        raise carrying(OSError)(13, stored)

    monkeypatch.setattr(pathlib.Path, "read_text", read)
    if failure == "uncopyable":
        auth_file.write_text("{", encoding="utf-8")  # unparseable on disk, and the copy aside fails
        monkeypatch.setattr(shutil, "copy2", uncopyable)
    with caplog.at_level(logging.DEBUG), backend.bind("a"):
        if failure == "unreadable":
            with pytest.raises(SecretWriteFailed):
                store.set_auth(SEED_PROVIDER, {"token": "written"})
        else:
            store.set_auth(SEED_PROVIDER, {"token": "written"})
    assert caplog.records, "today's loader no longer logs the failure"
    assert not [kept.getMessage() for kept in caplog.records if stored in kept.getMessage()]


def test_a_record_the_write_cannot_copy_fails_as_the_ports_own_error(tmp_path, monkeypatch):
    """The auth write copies the caller's record inside the same boundary as its writers, so a
    record that cannot be copied — a mapping whose keys raise with the text they saw — fails as
    the port's fixed error, holding none of that text."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")

    class Uncopyable:
        def keys(self):
            raise _hostile_failure("message", _HOSTILE_MARKER)

    with backend.bind("a"):
        with pytest.raises(SecretWriteFailed) as failed:
            store.set_auth(SEED_PROVIDER, cast(dict, Uncopyable()))
    raised = failed.value
    assert str(raised) == f"the credential write failed: set_auth {SEED_PROVIDER!r}"
    assert raised.__context__ is None and raised.__cause__ is None
    assert_no_frame_holds(_planted_here(raised), _HOSTILE_MARKER)


def test_a_failed_delete_is_the_ports_own_error_and_holds_no_stored_value(tmp_path, monkeypatch):
    """A delete is a credential write with a read-modify-write tail of its own: today's writer
    reads the file, drops the key from the lines it holds and replaces the file atomically, so
    a failure at the replace — a disk that fills — propagates with every stored line, the
    deleted secret and the file's other secrets alike, still bound in the writer's own frames.
    The delete runs its writer through the same boundary as every other write: the caller
    reads the port's own fixed error, no frame it passes through holds any stored value, and
    the stored file is left exactly as it was."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    from hermes_cli import config
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    marker = 'zDeleted Stored "Value" 4c19'
    with backend.bind("a"):
        store.set(NEW_NAME, marker, level="agent")

        def full_disk(tmp_path, target):
            raise OSError(28, "disk full")

        monkeypatch.setattr(config, "atomic_replace", full_disk)
        with pytest.raises(SecretWriteFailed) as failed:
            store.delete(NEW_NAME, level="agent")
    raised = failed.value
    assert str(raised) == f"the credential write failed: delete {NEW_NAME!r}", (
        f"the failed delete's error is not the port's fixed one: {raised!r}")
    assert_no_frame_holds(_planted_here(raised), marker)
    # The failed delete removed nothing: today's writer replaced no file, so the stored value
    # is exactly what it was.
    with backend.bind("a"):
        assert store.get(NEW_NAME) == marker
    assert load_env_file(homes["a"] / ".env")[NEW_NAME] == marker


@pytest.mark.parametrize("signal_kind", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("operation", ["set", "set_auth"])
def test_a_writers_interrupt_or_exit_is_not_the_writes_failure_and_passes(tmp_path, monkeypatch, operation, signal_kind):
    """The write path catches the writer's *failures*, and only those: a KeyboardInterrupt or
    SystemExit is the process asking to stop, not the writer failing, so it propagates
    unchanged — never re-made into the port's fixed write failure, never swallowed."""
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")

    def writer(*args, **kwargs):
        raise signal_kind()

    with backend.bind("a"):
        if operation == "set":
            monkeypatch.setattr("hermes_cli.config.save_env_value", writer)
            with pytest.raises(signal_kind):
                store.set(NEW_NAME, "value", level="agent")
        else:
            monkeypatch.setattr("hermes_cli.auth._save_auth_store", writer)
            with pytest.raises(signal_kind):
                store.set_auth(SEED_PROVIDER, {"token": "value"})


def test_the_newline_stripped_form_of_a_short_marker_is_not_hunted():
    """The newline-stripped form of a short marker is a one- or two-character fragment that
    appears in unrelated text: the stripped form is hunted only for a marker at least 16
    characters long, so a frame holding 'cat' is not flagged by a marker of 'a\\n'."""
    assert "a" not in _plaintext_forms("a\n")
    long_marker = "z" * 15 + "\nq"
    assert "z" * 15 + "q" in _plaintext_forms(long_marker)

    def unrelated():
        label = "cat"
        raise ValueError(f"not a secret: {label}")

    with pytest.raises(ValueError) as failed:
        unrelated()
    assert_no_frame_holds(failed.value, "a\n")  # a short marker's stripped form flags nothing


# --- each failure point breaks the write where it claims to -------------------------------------


@pytest.mark.parametrize("kind", WRITE_FAILURES)
@pytest.mark.parametrize("operation", ["set", "set_auth", "delete"])
def test_each_failure_point_breaks_a_real_writer_seam(tmp_path, monkeypatch, kind, operation):
    """Each failure point the fixture can break must reach the real writer seam it names —
    the preparation in today's env writer or auth store loader, the serialization in today's
    env-line quoter or JSON dumper, the atomic replace in today's rename — so the
    no-plaintext tests exercise the write path where it actually works, never a stand-in a
    broken backend could satisfy."""
    from utils import files as utils  # the module whose globals the writers resolve
    from hermes_cli import auth, config
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    seam = {
        ("set", "prepare"): (config, "save_env_value"),
        ("set_auth", "prepare"): (auth, "_load_auth_store"),
        ("set", "encode"): (config, "_quote_env_value"),
        ("set_auth", "encode"): (utils, "_dump_json"),
        ("set", "replace"): (config, "atomic_replace"),
        ("set_auth", "replace"): (utils, "atomic_replace"),
        ("delete", "prepare"): (config, "remove_env_value"),
        ("delete", "encode"): (config, "_write_env_lines"),
        ("delete", "replace"): (config, "atomic_replace"),
    }[operation, kind]
    reached = []
    with backend.bind("a"):
        store.set(NEW_NAME, "stored-before-the-delete", level="agent")
    with backend.bind("a"), backend.fail_writes(kind):
        original = getattr(*seam)

        def spy(*args, **kwargs):
            reached.append(True)
            return original(*args, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(*seam, spy)
            with pytest.raises(SecretWriteFailed):
                if operation == "set":
                    store.set(NEW_NAME, "private-hook-marker", level="agent")
                elif operation == "delete":
                    store.delete(NEW_NAME, level="agent")
                else:
                    store.set_auth(SEED_PROVIDER, {"token": "private-hook-marker"})
    assert reached, f"the {kind!r} failure point never reached the writer seam it names"


@pytest.mark.parametrize("operation", ["set", "set_auth"])
def test_the_prepare_failure_point_fails_the_write_before_the_serialization(tmp_path, monkeypatch, operation):
    """The prepare failure point is a failure of the write's preparation — the store the
    write is about to change is unreadable — not a second serialization point: a healthy
    write reaches the serialization exactly once, and with the store broken the
    serialization is never reached at all, so the preparation and serialization failure
    paths cannot silently collapse into one (a hook that broke the write only at the
    serialization would pass a suite that believed it had tested the preparation). The
    serialization is watched through whatever the fixture installed on the seam, so a
    fixture that breaks the write there instead of the store is caught in the act."""
    from utils import files as utils  # the module whose globals the writers resolve
    from hermes_cli import config
    backend, _homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    seam = (config, "_quote_env_value") if operation == "set" else (utils, "_dump_json")
    calls = []

    def reached(call):
        def counting(*args, **kwargs):
            calls.append(True)
            return call(*args, **kwargs)
        return counting

    with backend.bind("a"):
        with monkeypatch.context() as scoped:
            scoped.setattr(*seam, reached(getattr(*seam)))
            if operation == "set":
                store.set("CONTROL", "works", level="agent")
            else:
                store.set_auth("probe", {"token": "works"})
            assert calls, "a healthy write never reached its serialization"
        calls.clear()
        with backend.fail_writes(WRITE_FAILURES[0]):
            # Whatever the fixture installed on the serialization seam (nothing, when it
            # truly broke the write's preparation) is wrapped, so a write that reaches the
            # serialization before failing is seen however the fixture broke it.
            with monkeypatch.context() as scoped:
                scoped.setattr(*seam, reached(getattr(*seam)))
                with pytest.raises(SecretWriteFailed):
                    if operation == "set":
                        store.set(NEW_NAME, "secret", level="agent")
                    else:
                        store.set_auth("probe", {"token": "secret"})
        assert calls == [], "the prepare failure point broke the write after the serialization"


def test_a_relative_bound_agent_is_the_directory_it_names_after_the_cwd_moves(tmp_path, monkeypatch):
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    relative = Scope("local", ".", Principal("member"), owner=LOCAL_OWNER, can_administer=False)
    monkeypatch.chdir(homes["a"])
    with push_state(scope=relative):
        assert store.get("ANTHROPIC_API_KEY") is None  # "." is this store's profile here
    monkeypatch.chdir(homes["b"])
    with push_state(scope=relative):
        with pytest.raises(SecretPinRefused):  # and another profile once the cwd moves
            store.get("ANTHROPIC_API_KEY")


@pytest.mark.require_symlinks
def test_a_relative_bound_agent_follows_a_retargeted_symlink(tmp_path, monkeypatch):
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    store = backend.open("a")
    link = tmp_path / "link"
    link.symlink_to(homes["a"])
    relative = Scope("local", "link", Principal("member"), owner=LOCAL_OWNER, can_administer=False)
    monkeypatch.chdir(tmp_path)
    with push_state(scope=relative):
        assert store.get("ANTHROPIC_API_KEY") is None  # "link" names this store's profile now
    link.unlink()
    link.symlink_to(homes["b"])
    with push_state(scope=relative):
        with pytest.raises(SecretPinRefused):  # and another profile once it is retargeted
            store.get("ANTHROPIC_API_KEY")


# --- the store reads and writes the pinned profile's own files ---------------------------------


def _owner_scope(home):
    return Scope("local", str(home), Principal("owner"), owner=LOCAL_OWNER, can_administer=True)


def test_a_named_profile_never_reads_the_root_profiles_auth_record(tmp_path, monkeypatch):
    """Today's auth reader falls back per provider to the global root's ``auth.json``; through the
    port that record is another agent's, and one only another agent holds looks missing."""
    root = tmp_path / ".hermes"
    named = root / "profiles" / "x"
    named.mkdir(parents=True)
    (root / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": {"token": "root"}}}))
    monkeypatch.setenv("HERMES_HOME", str(root))
    with bind_state(_owner_scope(named)):
        assert LocalSecretStoreProvider().open(named).get_auth("nous") is None


def test_a_write_while_the_bound_home_is_another_profile_is_refused(tmp_path):
    """``bind_state(..., home_override=False)`` binds a new agent but keeps the outer profile's
    home, whose files today's writers would open: every write is refused and touches neither."""
    x, y = tmp_path / "x", tmp_path / "y"
    x.mkdir(), y.mkdir()
    (x / ".env").write_text("PROBE_KEY=x-value\n", encoding="utf-8")
    (x / "auth.json").write_text(json.dumps({"version": 1, "providers": {"probe": {"token": "x-record"}}}))
    store = LocalSecretStoreProvider().open(x)
    with bind_state(_owner_scope(y)), bind_state(_owner_scope(x), home_override=False):
        for write in (lambda: store.set("PROBE_KEY", "rotated", level="agent"),
                      lambda: store.delete("PROBE_KEY", level="agent"),
                      lambda: store.set_auth("probe", {"token": "rotated"})):
            with pytest.raises(SecretPinRefused):
                write()
        assert store.get("PROBE_KEY") == "x-value"
        assert store.get_auth("probe") == {"token": "x-record"}
    assert not (y / ".env").exists() and not (y / "auth.json").exists()


def test_a_store_opened_on_a_relative_home_keeps_reading_the_profile_it_was_opened_on(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    (first / "home").mkdir(parents=True), (second / "home").mkdir(parents=True)
    (first / "home" / ".env").write_text("WHERE=first\n", encoding="utf-8")
    (second / "home" / ".env").write_text("WHERE=second\n", encoding="utf-8")
    monkeypatch.chdir(first)
    store = LocalSecretStoreProvider().open("home")
    monkeypatch.chdir(second)
    with bind_state(_owner_scope(first / "home")):
        assert store.get("WHERE") == "first"


@pytest.mark.require_symlinks
def test_a_store_opened_through_a_symlink_keeps_reading_the_profile_it_was_opened_on(tmp_path, monkeypatch):
    backend, homes, _provider = local_backend(tmp_path, monkeypatch)
    (homes["a"] / ".env").write_text("WHERE=a\n", encoding="utf-8")
    (homes["b"] / ".env").write_text("WHERE=b\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(homes["a"])
    store = LocalSecretStoreProvider().open(link)
    link.unlink()
    link.symlink_to(homes["b"])
    with backend.bind("a"):
        assert store.get("WHERE") == "a"


@pytest.mark.require_symlinks
def test_a_write_through_a_retargeted_absolute_home_link_is_refused(tmp_path):
    """The process remembers an absolute home's key per path (#145022), so once a home link is
    retargeted that key still names the old profile while today's writers open the files the
    link names now: a write resolves both homes afresh and is refused, touching neither."""
    from hermes_constants import hermes_home_key
    x, y = tmp_path / "x", tmp_path / "y"
    x.mkdir(), y.mkdir()
    (x / ".env").write_text("PROBE_KEY=x-value\n", encoding="utf-8")
    link = tmp_path / "home"
    link.symlink_to(x)
    store = LocalSecretStoreProvider().open(link)
    with bind_state(_owner_scope(link)):
        assert store.get("PROBE_KEY") == "x-value"
    link.unlink()
    link.symlink_to(y)
    assert hermes_home_key(link) == hermes_home_key(x)  # the remembered identity, unchanged
    with bind_state(_owner_scope(link)):
        for write in (lambda: store.set("PROBE_KEY", "rotated", level="agent"),
                      lambda: store.delete("PROBE_KEY", level="agent"),
                      lambda: store.set_auth("probe", {"token": "rotated"})):
            with pytest.raises(SecretPinRefused):
                write()
    assert not (y / ".env").exists() and not (y / "auth.json").exists()
    assert (x / ".env").read_text(encoding="utf-8") == "PROBE_KEY=x-value\n"


def test_a_bound_home_spelled_with_a_tilde_is_the_directory_of_that_name(tmp_path, monkeypatch):
    """A bound profile home is literal (``get_hermes_home()`` returns it unexpanded, so today's
    writers open ``./~/x``): a store opened on ``$HOME/x`` serves neither a read nor a write
    under a scope bound to ``~/x``, and nothing lands in the ``~`` directory."""
    user_home, cwd = tmp_path / "user", tmp_path / "cwd"
    (user_home / "x").mkdir(parents=True)
    cwd.mkdir()
    (user_home / "x" / ".env").write_text("PROBE_KEY=x-value\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))  # what expanduser reads on Windows
    monkeypatch.chdir(cwd)
    store = LocalSecretStoreProvider().open(user_home / "x")
    with bind_state(_owner_scope("~/x")):
        for call in (lambda: store.get("PROBE_KEY"),
                     lambda: store.set("PROBE_KEY", "rotated", level="agent"),
                     lambda: store.set_auth("probe", {"token": "rotated"})):
            with pytest.raises(SecretPinRefused):
                call()
    assert not (cwd / "~").exists()
    assert (user_home / "x" / ".env").read_text(encoding="utf-8") == "PROBE_KEY=x-value\n"


def test_the_default_store_under_a_tilde_bound_home_is_that_directory(tmp_path, monkeypatch):
    """``open()`` with no home takes the bound home literally, as ``get_hermes_home()`` does:
    under a scope bound to ``~/x`` it is ``./~/x``'s store, which serves that scope (an explicit
    ``open("~/x")`` is the input boundary and means ``$HOME/x``)."""
    user_home, cwd = tmp_path / "user", tmp_path / "cwd"
    (user_home / "x").mkdir(parents=True)
    (cwd / "~" / "x").mkdir(parents=True)
    (user_home / "x" / ".env").write_text("PROBE_KEY=home-value\n", encoding="utf-8")
    (cwd / "~" / "x" / ".env").write_text("PROBE_KEY=literal-value\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))  # what expanduser reads on Windows
    monkeypatch.chdir(cwd)
    with bind_state(_owner_scope("~/x")):
        store = LocalSecretStoreProvider().open()
        assert store.get("PROBE_KEY") == "literal-value"
        store.set("PROBE_KEY", "rotated", level="agent")
    assert (cwd / "~" / "x" / ".env").read_text(encoding="utf-8") == "PROBE_KEY=rotated\n"
    assert (user_home / "x" / ".env").read_text(encoding="utf-8") == "PROBE_KEY=home-value\n"
    with bind_state(_owner_scope(user_home / "x")):
        assert LocalSecretStoreProvider().open("~/x").get("PROBE_KEY") == "home-value"


@pytest.mark.require_symlinks
def test_a_write_from_a_retargeted_agent_link_into_its_old_profile_is_refused(tmp_path):
    """A bind that keeps profile X's home (``home_override=False``) under an agent link the process
    remembers as X but that now leads to Y: the writers would open X's files for Y's scope. A
    write resolves the bound agent afresh too, and is refused."""
    x, y = tmp_path / "x", tmp_path / "y"
    x.mkdir(), y.mkdir()
    (x / ".env").write_text("PROBE_KEY=x-value\n", encoding="utf-8")
    link = tmp_path / "agent"
    link.symlink_to(x)
    store = LocalSecretStoreProvider().open(x)
    with bind_state(_owner_scope(link)):
        assert store.get("PROBE_KEY") == "x-value"  # the process now remembers the link as X
    link.unlink()
    link.symlink_to(y)
    with bind_state(_owner_scope(x)), bind_state(_owner_scope(link), home_override=False):
        for write in (lambda: store.set("PROBE_KEY", "rotated", level="agent"),
                      lambda: store.delete("PROBE_KEY", level="agent"),
                      lambda: store.set_auth("probe", {"token": "rotated"})):
            with pytest.raises(SecretPinRefused):
                write()
    assert (x / ".env").read_text(encoding="utf-8") == "PROBE_KEY=x-value\n"
    assert not (x / "auth.json").exists()


def test_deleting_a_launch_environment_only_name_reports_that_the_view_had_it(monkeypatch):
    from hermes_constants import get_hermes_home
    monkeypatch.setenv("ZZ_LAUNCH_ONLY_KEY", "from-the-launch-env")
    store = LocalSecretStoreProvider().open(get_hermes_home())
    assert store.get("ZZ_LAUNCH_ONLY_KEY") == "from-the-launch-env"
    assert store.delete("ZZ_LAUNCH_ONLY_KEY", level="agent") is True
    assert store.get("ZZ_LAUNCH_ONLY_KEY") is None
    assert store.delete("ZZ_LAUNCH_ONLY_KEY", level="agent") is False


def test_a_delete_the_frozen_launch_environment_still_serves_reports_false(monkeypatch):
    """Once the process hosts several profiles the launch environment is a frozen snapshot: the
    writer drops a launch-environment-only name from the live environment, the view still reads it,
    and the delete says it removed nothing."""
    from agent import secret_scope
    from hermes_constants import get_hermes_home
    from tui_gateway import launch_profile_policy
    monkeypatch.setenv("ZZ_LAUNCH_ONLY_KEY", "from-the-launch-env")
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    previous = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        launch_profile_policy.capture_launch_env()
        store = LocalSecretStoreProvider().open(get_hermes_home())
        assert store.get("ZZ_LAUNCH_ONLY_KEY") == "from-the-launch-env"
        assert store.delete("ZZ_LAUNCH_ONLY_KEY", level="agent") is False
        assert store.get("ZZ_LAUNCH_ONLY_KEY") == "from-the-launch-env"
    finally:
        secret_scope.set_multiplex_active(previous)
