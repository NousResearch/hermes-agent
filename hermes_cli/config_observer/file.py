"""The file deployment's observer source: read the user and managed layer files, evaluate, freeze.

Reads go through ``hermes_cli.config_backend.read_layer_bytes`` (the one config-read seam): bounded,
uncached, revalidated across the read, never blocking on a non-regular file. Contract, stricter than
the writer's loader by approved decision: an unreadable (any stat/open/read error, a path the OS
cannot take, a FIFO or device), undecodable, unparsable, unbuildable or non-mapping user or managed
layer is ``Unavailable`` (the writer serves last-good / ignores the overlay); an ABSENT user file is
an empty user layer; no managed directory means no managed layer. :func:`acquire_file` never raises
for any file content or file-system state. No logger, backup, cache, lock, thread, scope or
bootstrap: the writer's caches and recovery state stay untouched.
"""
from __future__ import annotations

from pathlib import Path
from hermes_cli.config_backend import CONFIG_FILENAME, read_layer_bytes
from hermes_cli.config_observer.evaluate import Evaluated, Parsed, evaluate, parse_layer, refusal
from hermes_cli.config_observer.inputs import ObserverContext
from hermes_cli.config_observer.model import (
    POLICY_VERSION, Code, ConfigSnapshot, Layer, Ready, Reason, SnapshotOutcome, SnapshotToken, Unavailable,
    new_serial, thaw)

_UNREADABLE = {Layer.USER: Reason.USER_UNREADABLE, Layer.MANAGED: Reason.MANAGED_UNREADABLE}
_Layer = tuple[dict, tuple] | Unavailable


def _read_layer(path: Path, layer: Layer, ctx: ObserverContext) -> _Layer:
    """``(mapping, version)`` of one layer file (``({}, ("absent",))`` when it does not exist)."""
    try:
        read = read_layer_bytes(path, max_bytes=ctx.budget.max_bytes)
    except (OSError, ValueError):  # ValueError: a path the OS cannot take (NUL byte, unencodable name)
        return Unavailable(_UNREADABLE[layer], refusal(Code.UNREADABLE, layer).diagnostics)
    if not read.present:
        return {}, ("absent",)
    if read.truncated:
        return refusal(Code.BYTES_EXCEEDED, layer)
    if not read.stable:
        return Unavailable(Reason.INPUTS_CHANGED, refusal(Code.INPUT_CHANGED, layer).diagnostics)
    parsed = parse_layer(read.data, layer, ctx.budget)
    if not isinstance(parsed, Parsed):
        return parsed
    if parsed.root is None:
        return {}, read.version
    if not isinstance(parsed.root, dict):
        return refusal(Code.ROOT_NOT_MAPPING, layer)
    return parsed.root, read.version


def _user_layer(ctx: ObserverContext) -> _Layer:
    if ctx.policy.worker_document is not None:
        try:
            return thaw(ctx.policy.worker_document), ("worker",)
        except RecursionError:  # captured within budget, but this call stack cannot recurse that deep
            return refusal(Code.DEPTH_EXCEEDED, Layer.USER)
    if ctx.policy.ignore_user_config:
        return {}, ("ignored",)
    return _read_layer(Path(ctx.scope.home_key) / CONFIG_FILENAME, Layer.USER, ctx)


def _managed_layer(ctx: ObserverContext) -> _Layer:
    if ctx.managed_dir is None:
        return {}, ("none",)
    return _read_layer(Path(ctx.managed_dir) / CONFIG_FILENAME, Layer.MANAGED, ctx)


def acquire_file(ctx: ObserverContext) -> SnapshotOutcome:
    """One snapshot of a file deployment's effective user config for ``ctx.scope``."""
    if not ctx.capability.reads_files or ctx.deployment.kind != "file":
        return Unavailable(Reason.DEPLOYMENT_NOT_FILE, refusal(Code.DEPLOYMENT_NOT_FILE, Layer.DEPLOYMENT).diagnostics)
    user = _user_layer(ctx)
    if isinstance(user, Unavailable):
        return user
    managed = _managed_layer(ctx)
    if isinstance(managed, Unavailable):
        return managed
    evaluated = evaluate(user[0], managed[0], ctx.env, ctx.budget)
    if not isinstance(evaluated, Evaluated):
        return evaluated
    token = SnapshotToken(source="file", scope=ctx.scope, deployment=ctx.deployment, layers=(user[1], managed[1]),
                          env_generation=ctx.env.generation, policy_version=POLICY_VERSION, serial=new_serial())
    return Ready(ConfigSnapshot(scope=ctx.scope, deployment=ctx.deployment, token=token,
                                document=evaluated.document, diagnostics=evaluated.diagnostics,
                                env_generation=ctx.env.generation, deadline=None))
