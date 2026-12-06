"""The observer's explicit inputs, captured by their owner as private immutable values.

An observer reads no process env, binds no scope and selects no deployment. The owner that has
those (a host, a request handler, a test) captures them here: the env views that ``${VAR}`` refs
of the user and managed layers expand against, the run policy (``--ignore-user-config``, a frozen
worker's config document), the managed directory and the budget. Baseline semantics are the
owner's to reproduce: today both layers expand through the same lookup (``_env_ref_lookup``, so
the same ``BoundSecrets`` under a profile scope); capture both views from it unless an approved
decision says otherwise.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

from hermes_cli.config_observer.evaluate import measure
from hermes_cli.config_observer.model import Budget, DeploymentDescriptor, Layer, ScopeIdentity, freeze

_ENV_GENERATIONS = itertools.count(1)


@dataclass(frozen=True)
class EnvInputs:
    """Env views for the user and managed layers and the one generation they were captured at.
    Build with :func:`capture_env`; the views are read-only copies nobody else holds."""
    user: Mapping[str, str]
    managed: Mapping[str, str]
    generation: int


def _copy_view(view: Mapping[str, str]) -> Mapping[str, str]:
    copied = dict(view)
    for name, value in copied.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise TypeError("env views map str names to str values")
    return MappingProxyType(copied)


def capture_env(user: Mapping[str, str], managed: Mapping[str, str]) -> EnvInputs:
    """Copy both views now and give them one new generation, so a later change to the caller's
    mappings can neither reach a snapshot nor keep an old token."""
    return EnvInputs(user=_copy_view(user), managed=_copy_view(managed), generation=next(_ENV_GENERATIONS))


@dataclass(frozen=True)
class ObserverPolicy:
    """``ignore_user_config``: the user file is not read (an empty user layer, managed still
    applies). ``worker_document``: a frozen-policy worker's owner-supplied document IS the user
    layer (deeply frozen; None when the run has none). The first wins, as in the writer."""
    ignore_user_config: bool
    worker_document: Optional[Mapping[str, Any]]


def capture_policy(*, ignore_user_config: bool, worker_document: Any, budget: Budget) -> ObserverPolicy:
    """Freeze the run policy; a worker document outside *budget* or the document domain is the
    owner's input error (``ValueError``), not a snapshot outcome."""
    frozen = None
    if worker_document is not None:
        if not isinstance(worker_document, dict) or measure(worker_document, budget, Layer.USER) is not None:
            raise ValueError("the worker config document must be a mapping within the budget")
        frozen = freeze(worker_document)
    return ObserverPolicy(ignore_user_config=bool(ignore_user_config), worker_document=frozen)


@dataclass(frozen=True)
class ObserverContext:
    """Everything one acquisition may use. ``managed_dir`` None means no managed scope."""
    scope: ScopeIdentity
    deployment: DeploymentDescriptor
    env: EnvInputs
    policy: ObserverPolicy
    managed_dir: Optional[Path]
    budget: Budget
