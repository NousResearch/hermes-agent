"""Config observer: side-effect-free snapshots of a profile's effective user config.

An observer gets ``Ready(snapshot)`` or a typed ``Unavailable(reason)``; never last-good, defaults or
an empty mapping in place of config it could not validate. It reads only the layer files its
context names (file deployment) or a generation the writer published (other deployments), and
runs no logger, backup, credential, network, thread, bootstrap or config lock. The writer's loaders
(``config_effective``, ``config``) are unchanged and remain the only path with recovery and warnings.

- ``model``: snapshot, token, outcome, diagnostic, budget and reason types; freeze/thaw.
- ``inputs``: owner-captured env views, run policy and the acquisition context.
- ``evaluate``: parse (shared YAML 1.1 policy), measure (domain, cycles, budget), effective document.
- ``file``: the file deployment's source (``acquire_file``).
- ``published``: writer-published slots (``LayerPublisher``) and ``peek_published``.
- ``errors``: ``ObserverConfigUnavailable`` (the canonical error) and ``require``.
- ``reader``: ``bind_reader``, a persistence reader's provider and SQLite options from one snapshot.

No module here is wired into an existing reader yet (candidate S1 of #88701).
"""
from hermes_cli.config_observer.errors import ObserverConfigUnavailable, require
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import EnvInputs, ObserverContext, ObserverPolicy, capture_env, capture_policy
from hermes_cli.config_observer.model import (
    Budget, Code, ConfigSnapshot, DeploymentDescriptor, Diagnostic, Layer, Ready, Reason, ScopeIdentity,
    SnapshotOutcome, SnapshotToken, Unavailable, thaw)
from hermes_cli.config_observer.published import LayerPublisher, PublishedLayers, peek_published

__all__ = [
    "Budget", "Code", "ConfigSnapshot", "DeploymentDescriptor", "Diagnostic", "EnvInputs", "Layer", "LayerPublisher",
    "ObserverConfigUnavailable", "ObserverContext", "ObserverPolicy", "PublishedLayers", "Ready", "Reason",
    "ScopeIdentity", "SnapshotOutcome", "SnapshotToken", "Unavailable", "acquire_file", "capture_env",
    "capture_policy", "peek_published", "require", "thaw",
]
