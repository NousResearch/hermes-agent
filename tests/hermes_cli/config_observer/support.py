"""Shared builders for config-observer tests.

``TEST_BUDGET`` is a test fixture value, not a product limit: budgets are an owner decision and
production code has no default for them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from hermes_cli.config_backend import ObserverCapability
from hermes_cli.config_observer.inputs import ObserverContext, capture_env, capture_policy
from hermes_cli.config_observer.model import Budget, DeploymentDescriptor, ScopeIdentity

TEST_BUDGET = Budget(max_bytes=64 * 1024, max_nodes=5_000, max_depth=64, max_aliases=64)
FILE_DEPLOYMENT = DeploymentDescriptor(kind="file", origin="", instance="")


def context(home: Path, *, profile: str = "default", deployment: DeploymentDescriptor = FILE_DEPLOYMENT,
            user_env: Optional[Mapping[str, str]] = None, managed_env: Optional[Mapping[str, str]] = None,
            managed_dir: Optional[Path] = None, ignore_user_config: bool = False,
            worker_document=None, budget: Budget = TEST_BUDGET, admission_epoch: int = 0) -> ObserverContext:
    """A test context; its capability follows the descriptor's kind (a host derives both from one capture)."""
    user_view = dict(user_env or {})
    return ObserverContext(
        scope=ScopeIdentity(home_key=str(Path(home).resolve()), profile=profile),
        deployment=deployment,
        env=capture_env(user_view, dict(managed_env) if managed_env is not None else user_view),
        policy=capture_policy(ignore_user_config=ignore_user_config, worker_document=worker_document,
                              budget=budget),
        managed_dir=managed_dir,
        budget=budget,
        capability=ObserverCapability(kind=deployment.kind, reads_files=deployment.kind == "file", known=True),
        admission_epoch=admission_epoch,
    )
