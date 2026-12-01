"""Broken secret store backends the conformance suite must reject (``test_mutants.py``).

Each passed an earlier version of the suite. ``local_reads_ignore_tenant`` and
``local_reads_ignore_the_bound_agent`` leak reads through a tenant- or agent-blind pin;
``local_writes_skip_the_administration_check`` lets a non-administering scope change credentials;
``local_accepts_undeclared_levels`` writes an owner-wide or tenant-wide secret onto the agent
level instead of refusing it; ``local_refusal_leaks_the_value`` and
``local_logs_the_value_on_a_refusal`` publish the value on the write refusal path, and
``local_refusal_keeps_the_value_in_frame_locals`` / ``reference_refusal_keeps_the_value_in_frame_locals``
leave it bound in a frame the refusal propagates through, where a traceback-locals renderer
reads it. The same leak, one frame of the whole exception chain deeper:
``local_refusal_keeps_the_value_in_a_chained_frame`` re-raises the refusal clean but leaves the
value in the frames of a failure chained to it as context, ``local_managed_key_refusal_keeps_the_value``
keeps it on the write lock's plain refusal of an administrator-pinned key, and
``local_write_failure_keeps_the_value_in_the_writer_frames`` keeps it in the writer's own frames
on a mid-write I/O error. Three more failures of the write path:
``local_failure_clears_the_callers_own_binding`` reaches out of the store's own frames and
nulls the caller's live value binding (a caller retrying from an error handler finds its
variable gone), ``local_failure_keeps_the_escaped_secret`` clears the raw value but keeps the
serialized, escaped form a writer quoted it into, and
``local_failure_keeps_the_original_failure_as_context`` raises a fresh error but chains the
original failure to it, frames and all. Against the fixed error the write raises in the
writer's place: ``local_names_the_writers_exception_kind`` inspects the writer's exception and
names its kind — class name, errno — in the error the caller reads, text the failing code
chose and a channel a hostile writer carries the value through (an errno property that raises
with the value it saw, an errno too large for Python to format), and
``local_chains_the_writers_failure_to_the_fresh_error`` raises the port's own fixed error but
chains the writer's original failure to it as its cause, frames and all. And
``local_logs_exc_info_while_holding_the_value`` logs the failure with the live exception —
exc_info and all — from a frame that still binds the value, so a log handler that keeps the
record renders the plaintext from it later. One more, against the
suite's own coverage: ``local_logs_exc_info_only_on_an_encode_failure`` logs the failed write
with the live exception only when the serialization itself fails, so a suite whose failure
hook can break the write at one point alone never reaches it. And
``local_delete_calls_the_writer_directly`` runs the delete's writer around the boundary every
other credential write crosses, so a writer that fails part-way through its
read-modify-write propagates the stored secrets in its own frames; and
``local_takes_the_auth_lock_outside_the_boundary``, ``local_loads_the_auth_store_outside_the_boundary``,
``local_copies_the_record_outside_the_boundary``
and ``local_merges_the_auth_record_outside_the_boundary`` each run one step of the auth write as a
direct call, so that step's failure surfaces in place of the port's fixed error, as
``local_delete_reads_the_view_outside_the_boundary`` does with the delete's read of the view it
reports on; ``local_takes_the_env_lock_inside_the_boundary`` holds no ``.env`` lock around a set's
or a delete's boundary, so today's writer's own lock exit handles its failure. Against the
leveled reference backend: ``reference_reads_ignore_tenant`` drops the tenant half of the pin,
``reference_writes_skip_the_administration_check`` drops the administration check,
``reference_owner_wide_resolves_everywhere`` resolves another owner's entries,
``reference_owner_wide_keys_on_the_actor`` keys an owner-wide write on the acting principal,
``reference_drops_level_precedence`` reads the tenant-wide value over the agent's own,
``reference_get_auth_reads_other_agents_records`` resolves another agent's auth record,
``reference_failed_write_is_a_plain_oserror`` fails a write with an error the port did not build,
``reference_delete_skips_the_writer_boundary`` runs the delete's step around the boundary,
``reference_logs_the_failed_write`` logs a failed step with its live exception,
``reference_failed_write_is_a_subclass`` raises its own subclass of the port's error,
``reference_failed_write_notes_the_value`` notes the value on the port's error,
``reference_failed_write_carries_the_value_in_an_attribute`` sets it as an attribute of that error,
``reference_logs_an_exception_chained_to_the_value`` logs an exception chained to one holding it
(``reference_logs_the_value_in_a_context_behind_a_cause`` behind a clean cause,
``reference_logs_the_value_in_an_exception_group_member`` as a group's member),
``reference_logs_the_value_in_a_record_field`` logs the value in a record's ``extra``, and
``reference_refused_write_lands_on_the_bound_agent`` files a refused write on the bound agent. Each
mutant declares, next to how it is applied, the suite test that must kill it; the harness
(``test_mutants.py``) asserts that test is among the failures. Each mutant is applied by the
``backend`` fixtures when ``HERMES_SECRETS_MUTANT`` names it.
"""

import json
import logging


def local_reads_ignore_tenant(monkeypatch):
    """The local read pin checks the bound agent but not the tenant: another tenant naming the
    home reads its secrets."""
    from hermes_constants import get_hermes_home, hermes_home_key
    from hermes_scope import current_scope
    from hermes_secret_port import SecretPinRefused
    from hermes_secret_port_local import LocalSecretStore

    def get(self, name):
        scope = current_scope()
        agent = scope.agent if scope is not None else get_hermes_home()
        if hermes_home_key(agent) != self._home_key:
            raise SecretPinRefused("the bound agent is not this secret store's profile")
        return self._resolved().get(name)

    def names(self):
        return sorted(self._resolved())

    def get_auth(self, provider):
        from hermes_cli import auth
        return auth._load_provider_state_with_source(auth._load_auth_store(), provider)[0]

    monkeypatch.setattr(LocalSecretStore, "get", get)
    monkeypatch.setattr(LocalSecretStore, "names", names)
    monkeypatch.setattr(LocalSecretStore, "get_auth", get_auth)


def local_reads_ignore_the_bound_agent(monkeypatch):
    """The local reads skip the pin check entirely: any bound profile or the ambient one reads."""
    from hermes_secret_port_local import LocalSecretStore

    monkeypatch.setattr(LocalSecretStore, "get", lambda self, name: self._resolved().get(name))
    monkeypatch.setattr(LocalSecretStore, "names", lambda self: sorted(self._resolved()))

    def get_auth(self, provider):
        from hermes_cli import auth
        return auth._load_provider_state_with_source(auth._load_auth_store(), provider)[0]
    monkeypatch.setattr(LocalSecretStore, "get_auth", get_auth)


def local_writes_skip_the_administration_check(monkeypatch):
    """The local pin keeps its tenant and agent halves but never asks the administration
    right: a non-administering scope on the same profile changes credentials."""
    from hermes_constants import get_hermes_home, hermes_home_key
    from hermes_scope import LOCAL_TENANT, current_scope
    from hermes_secret_port import SecretPinRefused
    from hermes_secret_port_local import LocalSecretStore

    def _pin(self, *, administering=False):
        scope = current_scope()
        if scope is not None and scope.tenant != LOCAL_TENANT:
            raise SecretPinRefused(f"a local secret store serves tenant {LOCAL_TENANT!r} only")
        agent = scope.agent if scope is not None else get_hermes_home()
        if hermes_home_key(agent) != self._home_key:
            raise SecretPinRefused("the bound agent is not this secret store's profile")
    monkeypatch.setattr(LocalSecretStore, "_pin", _pin)


def local_accepts_undeclared_levels(monkeypatch):
    """A write naming the owner-wide or tenant-wide level lands on the agent level instead of
    being refused: the backend's declared levels mean nothing."""
    from hermes_secret_port import LEVELS
    from hermes_secret_port_local import LocalSecretStore

    def _require_agent_level(self, level):
        if level not in LEVELS:
            del level
            raise ValueError("not a secret level; the secret levels are 'agent', 'owner' and 'tenant'")
    monkeypatch.setattr(LocalSecretStore, "_require_agent_level", _require_agent_level)


def local_refusal_leaks_the_value(monkeypatch):
    """The administration refusal names the value it refused, in the exception message."""
    from hermes_secret_port import SecretAdminRefused
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except SecretAdminRefused:
            raise SecretAdminRefused(f"refused to store {name}={value!r}: no administration right")
    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_logs_the_value_on_a_refusal(monkeypatch):
    """The administration refusal logs the value it refused."""
    from hermes_secret_port import SecretAdminRefused
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except SecretAdminRefused:
            logging.getLogger(__name__).warning("refused to set %s to %r", name, value)
            raise
    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_refusal_keeps_the_value_in_frame_locals(monkeypatch):
    """A credential write reaches the store through a frame that never clears the caller's
    value, so a refusal propagates with the plaintext still bound in that frame's locals —
    readable by anything that renders traceback locals."""
    from hermes_secret_port_local import LocalSecretStore
    original_set, original_set_auth = LocalSecretStore.set, LocalSecretStore.set_auth

    def set(self, name, value, *, level):
        return original_set(self, name, value, level=level)

    def set_auth(self, provider, record):
        return original_set_auth(self, provider, record)

    monkeypatch.setattr(LocalSecretStore, "set", set)
    monkeypatch.setattr(LocalSecretStore, "set_auth", set_auth)


def local_refusal_keeps_the_value_in_a_chained_frame(monkeypatch):
    """The write refusal is re-raised clean from its own frames, but an inner failure chained
    to it as its context still holds the caller's value in its frames — only a check that
    walks the whole exception chain, not just the refusal's own traceback, catches it."""
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def _fail_holding_the_value(value):
        raise ValueError("an inner failure that still holds the refused value")

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except PermissionError as refusal:
            try:
                _fail_holding_the_value(value)
            except ValueError:
                del value
                raise refusal
    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_managed_key_refusal_keeps_the_value(monkeypatch):
    """The write path clears the caller's value only from the store's own refusals: the
    write lock's plain refusal of an administrator-pinned key propagates with the value
    still bound in the backend's own frame."""
    from hermes_cli.config import require_env_writable, save_env_value
    from hermes_secret_port_local import LocalSecretStore

    def set(self, name, value, *, level):
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
        except PermissionError:
            del value
            raise
        require_env_writable(name, "set")
        save_env_value(name, value)

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_write_failure_keeps_the_value_in_the_writer_frames(monkeypatch):
    """A mid-write I/O failure clears the caller's value from the backend's own frame but not
    from the frames of the writers it called — the traceback still renders the plaintext from
    the writer's locals."""
    from hermes_cli.config import require_env_writable, save_env_value
    from hermes_secret_port_local import LocalSecretStore

    def set(self, name, value, *, level):
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
            require_env_writable(name, "set")
            save_env_value(name, value)
        except BaseException:  # health: allow BLE001 -- re-raised below
            del value
            raise

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_failure_clears_the_callers_own_binding(monkeypatch):
    """The failed write reaches out of its own frames and clears the caller's live value
    binding — the frames of the caller and of every exception chained to the failure are
    scrubbed too, so a caller retrying the write from inside an error handler finds its
    variable nulled. The store's own frames are cleared as well, so only the check on the
    caller's untouched bindings catches it."""
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def clear_the_value(exc, value):
        # The scrubber runs in a frame the error's traceback never passes through, so it
        # survives scrubbing the wrapper's own frames and reaches the caller's.
        needle = str(value)
        pending = [exc]
        while pending:
            linked = pending.pop()
            tb = linked.__traceback__
            while tb is not None:
                for key in list(tb.tb_frame.f_locals):
                    try:
                        if needle in repr(tb.tb_frame.f_locals[key]):
                            tb.tb_frame.f_locals[key] = None
                    except Exception:  # health: allow BLE001 -- a binding that cannot render holds nothing
                        continue
                tb = tb.tb_next
            for chained in (linked.__context__, linked.__cause__):
                if chained is not None:
                    pending.append(chained)

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except BaseException as exc:  # health: allow BLE001 -- scrubbed and re-raised below
            clear_the_value(exc, value)
            raise

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_failure_keeps_the_escaped_secret(monkeypatch):
    """The failed write clears the raw value from every surviving frame but keeps the
    serialized, escaped form — the multiline secret the way a writer quotes it into a line —
    bound in a frame of a failure chained to the error: only a check that renders frame
    locals under their escaped forms too catches it."""
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except OSError:
            def the_writers_serialized_line():
                line = json.dumps(value)  # the value, escaped the way a writer serialized it
                raise OSError(f"the write failed part-way ({len(line)} characters in)")

            try:
                the_writers_serialized_line()
            except OSError as chained:
                fresh = OSError("the credential write failed")
                fresh.__context__ = chained
                del value
                raise fresh

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_failure_keeps_the_original_failure_as_context(monkeypatch):
    """The failed write raises its own fresh error with clean frames of its own, but leaves
    the original failure chained to it as context — the original's traceback still holds the
    value in the writer's frames, so only a check that walks the whole chained graph catches
    it."""
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except OSError:
            def the_writers_last_frame():
                held = value  # the writer's own frame, still holding the caller's value
                raise OSError(f"the write failed part-way ({len(held)} characters in)")

            try:
                the_writers_last_frame()
            except OSError as chained:
                fresh = OSError("the credential write failed")
                fresh.__context__ = chained  # the original failure rides along, frames and all
                del value
                raise fresh

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_names_the_writers_exception_kind(monkeypatch):
    """The failed write inspects the writer's exception and names its kind — its class name,
    its errno — in the error the caller reads: text the failing code chose (a writer that
    names its exception class after the value it saw puts the value in the error as surely
    as one that names it in a message), and channels whose reading is itself hostile — an
    errno property that raises with the value it saw, an errno too large for Python to
    format — so the inspection can fail before the write clears its own value binding, and
    the writer's failure escapes in place of the port's fixed one."""
    from hermes_secret_port import SecretWriteFailed
    from hermes_secret_port_local import LocalSecretStore

    def set(self, name, value, *, level):
        refusal = None
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
            from hermes_cli.config import require_env_writable
            require_env_writable(name, "set")
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        failed = None
        if refusal is None:
            from hermes_cli.config import save_env_value
            try:
                save_env_value(name, value)
            except BaseException as exc:  # health: allow BLE001 -- the suite kills this inspection
                failed = SecretWriteFailed(
                    f"the credential write failed: set {name!r}, {type(exc).__name__}, errno {exc.errno}")
        del value
        del level
        if refusal is not None:
            raise refusal
        if failed is not None:
            failed.__context__ = None
            failed.__cause__ = None
            raise failed

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_chains_the_writers_failure_to_the_fresh_error(monkeypatch):
    """The failed write raises the port's own fixed error but chains the writer's original
    failure to it as its cause — the original's traceback still holds the value in the
    writer's frames, so only a check that walks the whole exception chain, not just the
    error's own traceback, catches it."""
    from hermes_secret_port import SecretWriteFailed
    from hermes_secret_port_local import LocalSecretStore

    def set(self, name, value, *, level):
        refusal = None
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
            from hermes_cli.config import require_env_writable
            require_env_writable(name, "set")
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        if refusal is None:
            from hermes_cli.config import save_env_value
            try:
                save_env_value(name, value)
            except BaseException as exc:  # health: allow BLE001 -- the suite kills this chain
                del value
                del level
                raise SecretWriteFailed(f"the credential write failed: set {name!r}") from exc
        del value
        del level
        if refusal is not None:
            raise refusal

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_logs_exc_info_while_holding_the_value(monkeypatch):
    """The failed write logs the failure — exc_info and all — from a frame that still binds the
    value, so a log handler that keeps the record renders the plaintext from that frame's
    locals later."""
    from hermes_secret_port_local import LocalSecretStore
    original = LocalSecretStore.set

    def set(self, name, value, *, level):
        try:
            return original(self, name, value, level=level)
        except BaseException:  # health: allow BLE001 -- re-raised below
            logging.getLogger(__name__).error("the credential write failed", exc_info=True)
            raise

    monkeypatch.setattr(LocalSecretStore, "set", set)


def local_logs_exc_info_only_on_an_encode_failure(monkeypatch):
    """The failed write logs the failure — exc_info and all — from a frame that still binds
    the record, but only when the failure is the serialization's own ``TypeError``: a suite
    whose failure hook breaks the write at one point alone never reaches that path, and a
    backend that logs there passes it untouched."""
    from hermes_cli import auth
    original = auth._save_auth_store

    def _save_auth_store(auth_store, target_path=None):
        try:
            return original(auth_store, target_path)
        except TypeError:
            logging.getLogger(__name__).error("the credential write failed", exc_info=True)
            raise

    monkeypatch.setattr(auth, "_save_auth_store", _save_auth_store)


def local_delete_calls_the_writer_directly(monkeypatch):
    """The delete path calls today's writer directly, outside the boundary every other
    credential write crosses: a writer that fails part-way through its read-modify-write —
    a disk that fills at the atomic replace — propagates its own failure, the stored file's
    every line still bound in the writer's own frames, and the caller reads the writer's
    error in place of the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore

    def delete(self, name, *, level):
        from hermes_cli.config import remove_env_value
        refusal = None
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
            from hermes_cli.config import require_env_writable
            require_env_writable(name, "remove")
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        del level
        if refusal is not None:
            raise refusal
        return remove_env_value(name)

    monkeypatch.setattr(LocalSecretStore, "delete", delete)


def _local_set_auth_with(*, load_outside=False, copy_outside=False, merge_outside=False):
    """The local auth write exactly as it is, but with the step(s) named run as direct calls
    inside the store lock instead of through the writer boundary."""
    def set_auth(self, provider, record):
        refusal = None
        try:
            self._pin(administering=True)
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        if refusal is not None:
            del record
            raise refusal
        import hermes_secret_port_local as local  # the merge looked up where tests patch it
        from hermes_cli import auth
        try:
            with auth._auth_store_lock():
                store = (auth._load_auth_store() if load_outside
                         else self._run_writer("set_auth", provider, auth._load_auth_store))
                record_copy = (dict(record) if copy_outside
                               else self._run_writer("set_auth", provider, dict, record))
                if merge_outside:
                    local._merge_own(store, provider, record_copy)
                else:
                    self._run_writer("set_auth", provider, local._merge_own, store, provider, record_copy)
                self._run_writer("set_auth", provider, auth._save_auth_store, store)
        finally:
            del record
            record_copy = None
            store = None
    return set_auth


def local_takes_the_auth_lock_outside_the_boundary(monkeypatch):
    """The auth write takes and releases today's store lock with a ``with`` around the boundary:
    a lock that times out or cannot be opened surfaces its own error, not the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore
    monkeypatch.setattr(LocalSecretStore, "set_auth", _local_set_auth_with())


def local_takes_the_env_lock_inside_the_boundary(monkeypatch):
    """A set or a delete holds no ``.env`` lock around its boundary, so today's writer takes that
    lock inside the boundary itself: a failure at the writer's atomic replace reaches the lock's
    ``__exit__``, which assigns the exception's ``__traceback__`` while the writer's frames still
    bind the value (or the stored lines)."""
    from contextlib import nullcontext
    import hermes_secret_port_local as local
    monkeypatch.setattr(local, "_env_lock", lambda env_path: nullcontext)


def local_loads_the_auth_store_outside_the_boundary(monkeypatch):
    """The auth write loads today's store with a direct call inside the lock: a load that fails
    surfaces its own error, whatever text it carries, in place of the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore
    monkeypatch.setattr(LocalSecretStore, "set_auth", _local_set_auth_with(load_outside=True))


def local_copies_the_record_outside_the_boundary(monkeypatch):
    """The auth write copies the caller's record with a direct call: a record that cannot be
    copied surfaces the copy's own error in place of the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore
    monkeypatch.setattr(LocalSecretStore, "set_auth", _local_set_auth_with(copy_outside=True))


def local_merges_the_auth_record_outside_the_boundary(monkeypatch):
    """The auth write merges the record into the loaded store with a direct call: a merge that
    fails surfaces its own error in place of the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore
    monkeypatch.setattr(LocalSecretStore, "set_auth", _local_set_auth_with(merge_outside=True))


def local_delete_reads_the_view_outside_the_boundary(monkeypatch):
    """The delete reads the view it reports on with a direct call: a read that fails surfaces
    its own error, with every resolved secret in its frames, in place of the port's fixed one."""
    from hermes_secret_port_local import LocalSecretStore

    def delete(self, name, *, level):
        refusal = None
        try:
            self._pin(administering=True)
            self._require_agent_level(level)
            from hermes_cli.config import require_env_writable
            require_env_writable(name, "remove")
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        del level
        if refusal is not None:
            raise refusal
        from hermes_cli.config import remove_env_value
        had = name in self._resolved()
        return self._run_writer("delete", name, remove_env_value, name) or had

    monkeypatch.setattr(LocalSecretStore, "delete", delete)


def reference_reads_ignore_tenant(monkeypatch):
    """The reference pin keeps the agent half but drops the tenant: another tenant naming the
    agent reads its secrets."""
    from hermes_scope import current_scope
    from hermes_secret_port import SecretAdminRefused, SecretPinRefused
    from tests.conformance.secrets.reference import MemorySecretStore

    def _pin(self, *, administering=False):
        scope = current_scope()
        if scope is None:
            raise SecretPinRefused("no scope is bound; this store serves none by default")
        if scope.agent != self.agent:
            raise SecretPinRefused("the bound agent is not this store's")
        if administering and not scope.can_administer:
            raise SecretAdminRefused("this scope may not administer this agent's credentials")
        return scope
    monkeypatch.setattr(MemorySecretStore, "_pin", _pin)


def reference_writes_skip_the_administration_check(monkeypatch):
    """The reference pin keeps its tenant and agent halves but never asks the administration
    right."""
    from hermes_scope import current_scope
    from hermes_secret_port import SecretPinRefused
    from tests.conformance.secrets.reference import MemorySecretStore

    def _pin(self, *, administering=False):
        scope = current_scope()
        if scope is None:
            raise SecretPinRefused("no scope is bound; this store serves none by default")
        if scope.tenant != "t":
            raise SecretPinRefused("this store serves tenant 't' only")
        if scope.agent != self.agent:
            raise SecretPinRefused("the bound agent is not this store's")
        return scope
    monkeypatch.setattr(MemorySecretStore, "_pin", _pin)


def reference_owner_wide_resolves_everywhere(monkeypatch):
    """The owner-wide level is read as one bucket for the whole tenant: another owner's entries
    resolve on this agent too."""
    from tests.conformance.secrets.reference import MemorySecretStore

    def get(self, name):
        scope = self._pin()
        if name in self.state["agent"].setdefault(scope.agent, {}):
            return self.state["agent"][scope.agent][name]
        for bucket in self.state["owner"].values():
            if name in bucket:
                return bucket[name]
        return self.state["tenant"].get(None, {}).get(name)

    def names(self):
        scope = self._pin()
        found = set(self.state["agent"].get(scope.agent, {}))
        for bucket in self.state["owner"].values():
            found.update(bucket)
        found.update(self.state["tenant"].get(None, {}))
        return sorted(found)
    monkeypatch.setattr(MemorySecretStore, "get", get)
    monkeypatch.setattr(MemorySecretStore, "names", names)


def reference_owner_wide_keys_on_the_actor(monkeypatch):
    """An owner-wide write keys on the acting principal, not the owner the scope names, so a
    group's members' writes never reach the group's other agents."""
    from hermes_secret_port import LEVELS
    from tests.conformance.secrets.reference import MemorySecretStore
    original = MemorySecretStore._place

    def _place(self, level):
        if level not in LEVELS:
            raise ValueError(f"not a secret level: {level!r}")
        if level == "owner":
            scope = self._pin(administering=True)
            return "owner", ("Principal", scope.actor.id)
        return original(self, level)
    monkeypatch.setattr(MemorySecretStore, "_place", _place)


def reference_drops_level_precedence(monkeypatch):
    """Reads scan the levels from the widest to the narrowest, so a tenant-wide value hides the
    agent's own."""
    from tests.conformance.secrets.reference import MemorySecretStore

    def get(self, name):
        scope = self._pin()
        for level, key in reversed(self._levels(scope)):
            if name in self.state[level].setdefault(key, {}):
                return self.state[level][key][name]
        return None
    monkeypatch.setattr(MemorySecretStore, "get", get)


def reference_get_auth_reads_other_agents_records(monkeypatch):
    """The auth read falls back to any agent's agent-level record: a record only another agent
    holds resolves here, though the agent's own records and the env reads stay correct."""
    from tests.conformance.secrets.reference import MemorySecretStore
    original = MemorySecretStore.get_auth

    def get_auth(self, provider):
        found = original(self, provider)
        if found is not None:
            return found
        for records in self.state["auth"]["agent"].values():
            if provider in records:
                return dict(records[provider])
        return None
    monkeypatch.setattr(MemorySecretStore, "get_auth", get_auth)


def reference_refused_write_lands_on_the_bound_agent(monkeypatch):
    """A write refused for another agent's pin first files the value on that bound agent's own
    store: the store's agent sees nothing change, the bound agent does."""
    from hermes_scope import current_scope
    from hermes_secret_port import SecretPinRefused
    from tests.conformance.secrets.reference import TENANT, MemorySecretStore
    original = MemorySecretStore.set

    def set(self, name, value, *, level):
        scope = current_scope()
        try:
            if scope is not None and scope.tenant == TENANT and scope.agent != self.agent:
                self.state["agent"].setdefault(scope.agent, {})[name] = value
                raise SecretPinRefused("the bound agent is not this store's")
            return original(self, name, value, level=level)
        finally:
            del value, level
    monkeypatch.setattr(MemorySecretStore, "set", set)


def _reference_boundary(*, raise_as=None, log_failure=False, note_args=False, log_args=False,
                        attach_args=False, log_linked_args=""):
    """The reference writer boundary exactly as it is, but raising *raise_as(operation, key)* in
    place of the port's fixed error, logging the step's live failure when *log_failure*, noting
    what the step was handed on the error when *note_args*, logging it as a record field
    (``extra``) when *log_args*, setting it as an attribute of the error when *attach_args*, and
    logging an exception linked to one carrying it as an attribute when *log_linked_args* names
    the link: ``"context"``, ``"context behind a cause"`` or ``"group member"``."""
    from hermes_secret_port import write_failure
    raise_as = raise_as or write_failure
    reference_log = logging.getLogger("tests.conformance.secrets.reference")

    def _run_writer(self, operation, key, fn, *args, **kwargs):
        try:
            result = fn(*args, **kwargs)
        except Exception:  # health: allow BLE001 -- the mirrored boundary never reads the failure
            if log_failure:
                reference_log.warning("the credential write failed", exc_info=True)
            result = None
            failed = True
        else:
            failed = False
        if not failed:
            return result
        error = raise_as(operation, key)
        if note_args:
            error.add_note(repr(args))
        if attach_args:
            vars(error)["detail"] = repr(args)
        if log_args:
            reference_log.warning("the credential write failed", extra={"write_args": repr(args)})
        if log_linked_args:  # no traceback anywhere, and a formatter renders no attribute
            holder = RuntimeError("the write step failed")
            vars(holder)["detail"] = repr(args)
            logged = RuntimeError("the credential write failed")
            if log_linked_args == "group member":
                logged = ExceptionGroup("the credential write failed", [holder])
            else:
                logged.__context__ = holder
                if log_linked_args == "context behind a cause":
                    logged.__cause__ = RuntimeError("the write was retried")
            reference_log.warning("the credential write failed", exc_info=logged)
        del fn, args, kwargs
        raise error from None
    return _run_writer


def _subclassed_failure(operation, key):
    from hermes_secret_port import SecretWriteFailed, write_failure

    class BackendWriteFailed(SecretWriteFailed):
        pass
    return BackendWriteFailed(str(write_failure(operation, key)))


def reference_failed_write_is_a_subclass(monkeypatch):
    """The reference boundary raises its own subclass of the port's error, with the port's message:
    a caller matching the port's type still catches it, but the error is not the port's fixed one."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(raise_as=_subclassed_failure))


def reference_failed_write_notes_the_value(monkeypatch):
    """The reference boundary adds a note naming what the failed step was handed — the value — to
    the port's fixed error: its message and frames stay clean, its notes do not."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(note_args=True))


def reference_failed_write_carries_the_value_in_an_attribute(monkeypatch):
    """The reference boundary sets what the failed step was handed as an attribute of the port's
    fixed error: its type, message and frames stay clean, its payload does not."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(attach_args=True))


def reference_logs_an_exception_chained_to_the_value(monkeypatch):
    """The reference boundary logs an exception whose chained context carries what the failed
    step was handed as an attribute: the message, the record's fields and every frame are clean."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(log_linked_args="context"))


def reference_logs_the_value_in_a_context_behind_a_cause(monkeypatch):
    """As above, but the logged exception also has a clean ``__cause__``: a walk that follows the
    cause alone never reaches the context holding the value."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer",
                        _reference_boundary(log_linked_args="context behind a cause"))


def reference_logs_the_value_in_an_exception_group_member(monkeypatch):
    """The reference boundary logs an exception group whose member carries what the failed step
    was handed as an attribute."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(log_linked_args="group member"))


def reference_logs_the_value_in_a_record_field(monkeypatch):
    """The reference boundary logs a failed step with what it was handed in an ``extra`` field: the
    log line reads clean, the record a collector keeps does not."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(log_args=True))


def reference_failed_write_is_a_plain_oserror(monkeypatch):
    """The reference boundary replaces a failed step with a plain ``OSError`` of its own, not the
    port's fixed error: nothing leaks, but the caller reads an error the port did not build."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(
        raise_as=lambda operation, key: OSError("the write failed")))


def reference_delete_skips_the_writer_boundary(monkeypatch):
    """The reference delete runs its write step directly, around the boundary every other write
    crosses: a failed delete surfaces the step's own error, the stored entries it was rewriting
    bound in its frame."""
    from tests.conformance.secrets.reference import MemorySecretStore

    def delete(self, name, *, level):
        refusal = None
        where, key = None, None
        try:
            where, key = self._place(level)
        except BaseException as exc:  # health: allow BLE001 -- re-raised below
            refusal = exc
        del level
        if refusal is not None:
            raise refusal
        return self._delete_secret(where, key, name)
    monkeypatch.setattr(MemorySecretStore, "delete", delete)


def reference_logs_the_failed_write(monkeypatch):
    """The reference boundary logs a failed step with its live exception before replacing it: the
    caller reads the port's fixed error, but a log handler keeps the original, whose frames hold
    the value."""
    from tests.conformance.secrets.reference import MemorySecretStore
    monkeypatch.setattr(MemorySecretStore, "_run_writer", _reference_boundary(log_failure=True))


def reference_refusal_keeps_the_value_in_frame_locals(monkeypatch):
    """The reference write leaves the caller's value (or record) bound in a frame the refusal
    propagates through — the store's own clearing never reaches it."""
    from tests.conformance.secrets.reference import MemorySecretStore
    original_set, original_set_auth = MemorySecretStore.set, MemorySecretStore.set_auth

    def set(self, name, value, *, level):
        return original_set(self, name, value, level=level)

    def set_auth(self, provider, record):
        return original_set_auth(self, provider, record)

    monkeypatch.setattr(MemorySecretStore, "set", set)
    monkeypatch.setattr(MemorySecretStore, "set_auth", set_auth)


def _local(node: str) -> str:
    """The node id of a local-suite test (``TestLocalSecrets``)."""
    return f"tests/conformance/secrets/test_local.py::TestLocalSecrets::{node}"


def _reference(node: str) -> str:
    """The node id of a reference-suite test (``TestReferencePinning``/``TestReferenceLeveled``)."""
    return f"tests/conformance/secrets/test_reference.py::{node}"


#: Each entry: how to apply the broken backend, and the suite test that must kill it (its node
#: id). The harness asserts that declared test is among the failures with the mutant applied —
#: a mutant the suite rejects for some other reason alone has not been shown killed for the
#: reason it exists.
MUTANTS = {
    "local_reads_ignore_tenant": (
        local_reads_ignore_tenant,
        _local("test_every_read_is_refused_for_any_pin_but_its_agents[get]")),
    "local_reads_ignore_the_bound_agent": (
        local_reads_ignore_the_bound_agent,
        _local("test_every_read_is_refused_for_any_pin_but_its_agents[get]")),
    "local_writes_skip_the_administration_check": (
        local_writes_skip_the_administration_check,
        _local("test_every_write_is_refused_without_administration_and_changes_nothing[set]")),
    "local_accepts_undeclared_levels": (
        local_accepts_undeclared_levels,
        _local("test_a_write_at_a_level_the_backend_does_not_hold_is_refused")),
    "local_refusal_leaks_the_value": (
        local_refusal_leaks_the_value,
        _local("test_no_secret_value_appears_in_log_lines_or_exception_messages")),
    "local_logs_the_value_on_a_refusal": (
        local_logs_the_value_on_a_refusal,
        _local("test_no_secret_value_appears_in_log_lines_or_exception_messages")),
    "local_refusal_keeps_the_value_in_frame_locals": (
        local_refusal_keeps_the_value_in_frame_locals,
        _local("test_no_refusal_traceback_frame_holds_the_value_or_record")),
    "local_refusal_keeps_the_value_in_a_chained_frame": (
        local_refusal_keeps_the_value_in_a_chained_frame,
        _local("test_no_refusal_traceback_frame_holds_the_value_or_record")),
    "local_managed_key_refusal_keeps_the_value": (
        local_managed_key_refusal_keeps_the_value,
        _local("test_no_failure_traceback_frame_holds_the_value_or_record[prepare]")),
    "local_write_failure_keeps_the_value_in_the_writer_frames": (
        local_write_failure_keeps_the_value_in_the_writer_frames,
        _local("test_no_failure_traceback_frame_holds_the_value_or_record[prepare]")),
    "local_failure_clears_the_callers_own_binding": (
        local_failure_clears_the_callers_own_binding,
        _local("test_a_failed_write_from_an_error_handler_leaves_the_callers_bindings_untouched")),
    "local_failure_keeps_the_escaped_secret": (
        local_failure_keeps_the_escaped_secret,
        _local("test_no_failure_traceback_frame_holds_the_value_or_record[prepare]")),
    "local_failure_keeps_the_original_failure_as_context": (
        local_failure_keeps_the_original_failure_as_context,
        _local("test_no_failure_traceback_frame_holds_the_value_or_record[prepare]")),
    "local_names_the_writers_exception_kind": (
        local_names_the_writers_exception_kind,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[set-raising errno]"),
    "local_chains_the_writers_failure_to_the_fresh_error": (
        local_chains_the_writers_failure_to_the_fresh_error,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[set-message]"),
    "local_logs_exc_info_while_holding_the_value": (
        local_logs_exc_info_while_holding_the_value,
        "tests/conformance/secrets/test_local.py::"
        "test_a_failed_write_leaves_no_plaintext_in_a_log_handlers_kept_exception[set-prepare]"),
    "local_logs_exc_info_only_on_an_encode_failure": (
        local_logs_exc_info_only_on_an_encode_failure,
        "tests/conformance/secrets/test_local.py::"
        "test_a_failed_write_leaves_no_plaintext_in_a_log_handlers_kept_exception[set_auth-encode]"),
    "local_delete_calls_the_writer_directly": (
        local_delete_calls_the_writer_directly,
        "tests/conformance/secrets/test_local.py::"
        "test_a_failed_delete_is_the_ports_own_error_and_holds_no_stored_value"),
    "local_takes_the_auth_lock_outside_the_boundary": (
        local_takes_the_auth_lock_outside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[set_auth lock-message]"),
    "local_takes_the_env_lock_inside_the_boundary": (
        local_takes_the_env_lock_inside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_a_writers_exception_never_reaches_a_context_managers_exit[set replace]"),
    "local_loads_the_auth_store_outside_the_boundary": (
        local_loads_the_auth_store_outside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[set_auth load-message]"),
    "local_copies_the_record_outside_the_boundary": (
        local_copies_the_record_outside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_a_record_the_write_cannot_copy_fails_as_the_ports_own_error"),
    "local_merges_the_auth_record_outside_the_boundary": (
        local_merges_the_auth_record_outside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[set_auth merge-message]"),
    "local_delete_reads_the_view_outside_the_boundary": (
        local_delete_reads_the_view_outside_the_boundary,
        "tests/conformance/secrets/test_local.py::"
        "test_whatever_the_writer_raises_the_failed_writes_error_is_the_ports_own[delete view-message]"),
    "reference_reads_ignore_tenant": (
        reference_reads_ignore_tenant,
        _reference("TestReferencePinning::test_every_read_is_refused_for_any_pin_but_its_agents[get]")),
    "reference_writes_skip_the_administration_check": (
        reference_writes_skip_the_administration_check,
        _reference("TestReferencePinning::test_every_write_is_refused_without_administration_and_changes_nothing[set]")),
    "reference_owner_wide_resolves_everywhere": (
        reference_owner_wide_resolves_everywhere,
        _reference("TestReferenceLeveled::test_an_owner_wide_secret_reaches_no_agent_the_owner_does_not_own")),
    "reference_owner_wide_keys_on_the_actor": (
        reference_owner_wide_keys_on_the_actor,
        _reference("TestReferenceLeveled::test_an_owner_wide_write_on_a_group_agent_keys_on_the_owners_scope_not_the_actors")),
    "reference_drops_level_precedence": (
        reference_drops_level_precedence,
        _reference("TestReferenceLeveled::test_the_agent_level_shadows_the_owner_and_tenant_levels")),
    "reference_get_auth_reads_other_agents_records": (
        reference_get_auth_reads_other_agents_records,
        _reference("TestReferencePinning::"
                   "test_a_secret_held_only_by_another_agent_is_indistinguishable_from_a_missing_one")),
    "reference_failed_write_is_a_plain_oserror": (
        reference_failed_write_is_a_plain_oserror,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_delete_skips_the_writer_boundary": (
        reference_delete_skips_the_writer_boundary,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_logs_the_failed_write": (
        reference_logs_the_failed_write,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_refused_write_lands_on_the_bound_agent": (
        reference_refused_write_lands_on_the_bound_agent,
        _reference("TestReferencePinning::"
                   "test_every_write_is_refused_for_any_pin_but_its_agents_and_changes_nothing[other_agent-set]")),
    "reference_failed_write_is_a_subclass": (
        reference_failed_write_is_a_subclass,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_failed_write_notes_the_value": (
        reference_failed_write_notes_the_value,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_failed_write_carries_the_value_in_an_attribute": (
        reference_failed_write_carries_the_value_in_an_attribute,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_logs_an_exception_chained_to_the_value": (
        reference_logs_an_exception_chained_to_the_value,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_logs_the_value_in_a_context_behind_a_cause": (
        reference_logs_the_value_in_a_context_behind_a_cause,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_logs_the_value_in_an_exception_group_member": (
        reference_logs_the_value_in_an_exception_group_member,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_logs_the_value_in_a_record_field": (
        reference_logs_the_value_in_a_record_field,
        _reference("TestReferencePinning::"
                   "test_a_failed_write_is_the_ports_fixed_error_and_no_log_record_keeps_the_value[prepare]")),
    "reference_refusal_keeps_the_value_in_frame_locals": (
        reference_refusal_keeps_the_value_in_frame_locals,
        _reference("TestReferencePinning::test_no_refusal_traceback_frame_holds_the_value_or_record")),
}


def apply_mutant(monkeypatch):
    import os
    name = os.environ.get("HERMES_SECRETS_MUTANT")
    if name:
        MUTANTS[name][0](monkeypatch)
