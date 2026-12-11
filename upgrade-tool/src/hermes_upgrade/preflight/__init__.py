"""Offline preflight: checks combines refusals defined by problem; capabilities tests SQLite;
space budgets storage; liveness discovers evidence; records interprets it; process reads birth
times and namespaces; locks probes existing OS locks; stores queries SQLite lock ranges; ledger
reads quiescent ledger snapshots without recovering originals.
"""

from hermes_upgrade.preflight.checks import check_all, required_capabilities
from hermes_upgrade.preflight.problem import Problem
from hermes_upgrade.preflight.writable import writability

__all__ = ["Problem", "check_all", "required_capabilities", "writability"]
