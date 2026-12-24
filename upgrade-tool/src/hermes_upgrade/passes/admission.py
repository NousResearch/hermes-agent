"""Capability views for pass admission and writable members (not a Python sandbox)."""

import sqlite3
from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from inspect import signature
from typing import Never, cast

from hermes_upgrade.engine.api import HomeView, StepContext, UpgradeError


class PassViolation(UpgradeError):
    """A framework contract violation, never a tagged release error."""


def _fail_pair(ctx: StepContext, cause: Exception) -> None:
    """Bridge to H3 when provided; older engines only have callback-local checks."""
    if fail := getattr(ctx, 'fail_pair', None):
        fail(cause)


def _owe(ctx: StepContext, kind: str, message: str, id: str) -> None:
    """Bridge to H1: carry the catalogue notice id when the engine's ``owe`` accepts one.

    Once H1 lands the body is ``ctx.owe(kind, message, id=id)``. An older engine reports the
    same row without an id; ids are never guessed from the text afterwards.
    """
    if 'id' in signature(ctx.owe).parameters:
        ctx.owe(kind, message, id=id)
    else:
        ctx.owe(kind, message)


class Guard:
    def __init__(self, ctx: StepContext | None = None) -> None:
        self._ctx = ctx
        self.error: PassViolation | None = None
        self.readers = ExitStack()
        self._images: set[sqlite3.Connection] = set()

    def read_store(self, source: sqlite3.Connection) -> sqlite3.Connection:
        if source in self._images:
            return source
        image = self.readers.enter_context(admission_work(source))
        self._images.add(image)
        return image

    def close(self) -> None:
        self.readers.close()
        self._images.clear()

    def fail(self, message: str) -> Never:
        if self.error is None:
            self.error = PassViolation(message)
            if self._ctx is not None:
                _fail_pair(self._ctx, self.error)
        raise self.error

    def check(self) -> None:
        if self.error is not None:
            raise self.error


# Argument positions that mutate an entry; copies read their source.
_WRITES = dict.fromkeys(('writable', 'create', 'write_bytes', 'write_text', 'remove', 'mkdir',
                         'chmod', 'discard', 'store', 'write_in_place', 'verify_published', 'rmdir',
                         'grant_user_access', 'savepoint'), (0,)) | {
    'copy': (1,), 'copy_text': (1,), 'copy_store': (1,), 'move': (0, 1), 'promote_store': (0, 1),
    'move_store_raw': (0, 1),
}


# Allow metadata queries with arguments; SQLite also puts PRAGMA assignment values in arg2.
_PRAGMA_ARGS = frozenset({'table_info', 'table_xinfo', 'index_list', 'index_info', 'index_xinfo',
                          'foreign_key_list', 'foreign_key_check', 'integrity_check', 'quick_check'})
_PRAGMA_READS = _PRAGMA_ARGS | {'application_id', 'user_version', 'schema_version', 'journal_mode',
                               'foreign_keys', 'query_only', 'busy_timeout', 'database_list', 'page_size',
                               'auto_vacuum', 'encoding', 'table_list'}


def _authorize(action, arg1, arg2, database, source):
    if action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 != 'load_extension':
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 in _PRAGMA_READS and (arg2 is None or arg1 in _PRAGMA_ARGS):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@contextmanager
def admission_work(work):
    """Use a detached SQLite image so introspection cannot reveal the stage path."""
    if not isinstance(work, sqlite3.Connection):
        yield work
        return
    with closing(sqlite3.connect(':memory:', autocommit=True)) as image:
        work.backup(image)
        image.row_factory = work.row_factory
        image.text_factory = work.text_factory
        image.set_authorizer(_authorize)
        yield image


_READS = frozenset({'id', 'is_root', 'profile', 'exists', 'is_file', 'is_dir', 'read_bytes', 'read_prefix',
                    'read_text', 'iterdir', 'glob', 'store_exists', 'store_reader', 'store_digest', 'info',
                    'location', 'opener_writable', 'unlinkable', 'linked_store_fault', 'companion',
                    'store_directory', 'store_wal_mode', 'fingerprint', 'permits', 'user_access',
                    'store_remnants', 'store_journal_idle', 'companion_removable', 'may_chmod',
                    'staged', 'own_failure'})


class GuardedHome:
    """Expose view operations only. location() is informational, never a path for I/O."""

    __slots__ = ('__before', '__check', '__reader', '__view')

    def __init__(self, view: HomeView, check: Callable[[HomeView, str, str], None], reader=None) -> None:
        self.__view = view
        self.__check = check
        self.__reader = reader
        self.__before: GuardedHome | None = None

    def before(self):
        """The pair-start view of this home (engine P1), under the same guard and read-only.

        On an engine without ``HomeView.before`` this raises: the view the steps left is never
        substituted for the original evidence.
        """
        start = getattr(self.__view, 'before', None)
        if start is None:
            raise UpgradeError('pair-start view requires HomeView.before, which this engine lacks')
        if self.__before is None:
            self.__before = GuardedHome(start(), self.__check, self.__reader)
        return self.__before

    def __getattr__(self, name):
        if name not in _READS and name not in _WRITES:
            raise AttributeError(name)
        view = self.__view
        value = getattr(view, name)
        if name not in _WRITES:
            if not callable(value):
                return value

            def read(*args, **kwargs):
                result = value(*args, **kwargs)
                if name == 'store_reader' and self.__reader is not None:
                    return self.__reader(result)
                return result

            return read

        def mutate(*args, **kwargs):
            keys = ('src', 'dst') if _WRITES[name] != (0,) else ('rel',)
            for i in _WRITES[name]:
                self.__check(view, name, args[i] if i < len(args) else kwargs[keys[i]])
            for target in (kwargs.get('companions') or {}).values():
                if target is not None:
                    self.__check(view, name, target)
            if isinstance(origin := kwargs.get('source_home'), GuardedHome):
                kwargs['source_home'] = origin.__view  # read there; the engine compares its own views
            return value(*args, **kwargs)

        return mutate


# Original: one opaque value per pair. The engine makes new home views for every pair, and guarded
# views are made per callback, so only the engine's own root view identifies the pair.
_pair: tuple[HomeView, object] | None = None


def pair_token(ctx: StepContext) -> object:
    """An identity shared by every callback of one pair and by no other pair; compare it with ``is``."""
    return ctx.pair if isinstance(ctx, GuardedContext) else ctx.root


class GuardedContext:
    __slots__ = ('__ctx', '__guard', '__home', '__readonly', 'machine')

    def __init__(self, ctx: StepContext, home, guard: Guard, *, readonly: bool, machine=None) -> None:
        self.machine = machine
        self.__ctx = ctx
        self.__guard = guard
        self.__readonly = readonly
        self.__home = home

    @property
    def pair(self) -> object:
        global _pair
        root = self.__ctx.root
        if isinstance(self.__ctx, GuardedContext):
            return self.__ctx.pair
        if _pair is None or _pair[0] is not root:
            _pair = root, object()
        return _pair[1]

    @property
    def home(self):
        return self.__home(self.__ctx.home)

    @property
    def root(self):
        return self.__home(self.__ctx.root)

    @property
    def homes(self):
        return tuple(self.__home(view) for view in self.__ctx.homes)

    def __getattr__(self, name):
        if name not in {'source', 'target', 'evidence', 'held', 'progress', 'owe'}:
            raise AttributeError(name)
        value = getattr(self.__ctx, name)
        if name not in {'progress', 'owe'}:
            return value

        def forward(*args, **kwargs):
            return value(*args, **kwargs)

        return forward

    def before(self):
        """This context over the pair-start views: what was stored before any step of the pair.

        Read-only whatever this context is. ``home``, ``root`` and ``homes`` are the engine's
        ``HomeView.before()`` views under the same guard; everything else is unchanged.
        """
        wrap = self.__home
        return GuardedContext(
            self.__ctx, lambda view: wrap(view).before(), self.__guard, readonly=True, machine=self.machine,
        )

    def external(self, id):
        view = self.__ctx.external(id)
        return _ReadOnlyExternal(view, self.__guard) if self.__readonly else view


class _ReadOnlyExternal:
    __slots__ = ('__guard', '__view')

    def __init__(self, view, guard: Guard) -> None:
        self.__view = view
        self.__guard = guard

    @property
    def id(self):
        return self.__view.id

    def locations(self):
        return self.__view.locations()

    def read_bytes(self, index: int = 0):
        return self.__view.read_bytes(index)

    def write_bytes(self, data: bytes) -> None:
        self.__guard.fail('Admission and probes are read-only')


def guarded_views(ctx: StepContext, member_home: HomeView, check: Callable[[HomeView, str, str], None],
                  guard: Guard, *, readonly: bool, machine=None) -> tuple[StepContext, HomeView]:
    # One wrapper per engine view: callers compare views (`home is ctx.home`, membership in `homes`).
    wrapped: dict[int, tuple[HomeView, GuardedHome]] = {}

    def wrap(view):
        entry = wrapped.get(id(view))
        if entry is None:
            entry = wrapped[id(view)] = view, GuardedHome(view, check, guard.read_store if readonly else None)
        return entry[1]

    return (
        cast(StepContext, GuardedContext(ctx, wrap, guard, readonly=readonly, machine=machine)),
        cast(HomeView, wrap(member_home)),
    )
