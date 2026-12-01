"""Broken leveled reference backends the conformance suite must reject (``mutants.py``).

Each passed an earlier version of the suite:
``reference_reads_ignore_tenant`` drops the tenant half of the pin,
``reference_writes_skip_the_administration_check`` drops the administration check,
``reference_owner_wide_resolves_everywhere`` resolves another owner's entries,
``reference_owner_wide_keys_on_the_actor`` keys an owner-wide write on the acting principal,
``reference_drops_level_precedence`` reads the tenant-wide value over the agent's own,
``reference_get_auth_reads_other_agents_records`` resolves another agent's auth record,
``reference_failed_write_is_a_plain_oserror`` fails a write with an error the port did not
build, ``reference_delete_skips_the_writer_boundary`` runs the delete's step around the
boundary, ``reference_logs_the_failed_write`` logs a failed step with its live exception,
``reference_failed_write_is_a_subclass`` raises its own subclass of the port's error,
``reference_failed_write_notes_the_value`` notes the value on the port's error,
``reference_failed_write_carries_the_value_in_an_attribute`` sets it as an attribute of that
error, ``reference_logs_an_exception_chained_to_the_value`` logs an exception chained to one
holding it (``reference_logs_the_value_in_a_context_behind_a_cause`` behind a clean cause,
``reference_logs_the_value_in_an_exception_group_member`` as a group's member),
``reference_logs_the_value_in_a_record_field`` logs the value in a record's ``extra``, and
``reference_refused_write_lands_on_the_bound_agent`` files a refused write on the bound agent.

Each mutant is declared in :data:`REFERENCE_MUTANTS` next to the suite test that must kill it.
"""

import logging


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


def _reference(node: str) -> str:
    """The node id of a reference-suite test (``TestReferencePinning``/``TestReferenceLeveled``)."""
    return f"tests/conformance/secrets/test_reference.py::{node}"


#: The reference backend's mutants, each with the suite test that must kill it (the shape
#: ``mutants.MUTANTS`` documents).
REFERENCE_MUTANTS = {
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
