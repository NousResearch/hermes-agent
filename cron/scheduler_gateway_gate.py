"""Headless tick gate — thin compatibility re-export.

The pre-flight gateway health gate (``cron/gateway_health_gate.py``) replaced this module's body:
the bounded health ping and the skip semantics live there now. This shim keeps the old import
path working for callers written against the legacy gate.
"""
import logging

from cron.gateway_health_gate import (
    GATEWAY_NOT_RUNNING_HINT as GATEWAY_DOWN_HINT,
    filter_due_jobs as refuse_agent_jobs_without_gateway,
)

logger = logging.getLogger(__name__)

__all__ = ["GATEWAY_DOWN_HINT", "refuse_agent_jobs_without_gateway"]
