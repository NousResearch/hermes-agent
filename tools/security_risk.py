"""Security risk model + confirmation policy + ensemble gate.

Ported from OpenHands ``software-agent-sdk`` (``sdk/security/risk.py``,
``confirmation_policy.py``, ``ensemble.py``):

- :class:`SecurityRisk` is a magnitude enum UNKNOWN/LOW/MEDIUM/HIGH where UNKNOWN
  is deliberately **not magnitude-comparable** (comparing raises ValueError), so
  an unknown verdict can never silently sort below a known risk — fail-closed.
- :class:`ConfirmRisky` maps a risk to "requires human confirmation" via a
  threshold; HIGH always confirms and UNKNOWN confirms by default.
- :class:`EnsembleGate` fuses several detectors by max severity; a detector that
  raises contributes HIGH (analyzer error = worst case), never a crash.
- :func:`classify_tool_call` wires Hermes' existing detectors (semantic safety
  floors, hardline/dangerous command patterns, and the structural shell AST
  audit in :mod:`tools.shell_ast_audit`) into one verdict per tool call.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)


class SecurityRisk(enum.IntEnum):
    UNKNOWN = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3

    def _comparable(self, other: SecurityRisk):
        if not isinstance(other, SecurityRisk):
            return NotImplemented
        if self is SecurityRisk.UNKNOWN or other is SecurityRisk.UNKNOWN:
            raise ValueError(
                "SecurityRisk.UNKNOWN is not magnitude-comparable (fail-closed): "
                "an unknown verdict must never sort below a known risk"
            )
        return int(self), int(other)

    def __lt__(self, other):
        a, b = self._comparable(other)
        return a < b

    def __le__(self, other):
        a, b = self._comparable(other)
        return a <= b

    def __gt__(self, other):
        a, b = self._comparable(other)
        return a > b

    def __ge__(self, other):
        a, b = self._comparable(other)
        return a >= b


@dataclass(frozen=True)
class ConfirmRisky:
    """Confirmation policy: confirm HIGH always, UNKNOWN when ``confirm_unknown``,
    anything else at or above ``threshold``."""

    threshold: SecurityRisk = SecurityRisk.MEDIUM
    confirm_unknown: bool = True

    def should_require_confirmation(self, risk: SecurityRisk) -> bool:
        if risk is SecurityRisk.HIGH:
            return True
        if risk is SecurityRisk.UNKNOWN:
            return self.confirm_unknown
        return risk >= self.threshold


Detector = Callable[[str, dict], SecurityRisk]


@dataclass
class EnsembleGate:
    """Fuse detectors by max severity. A raising detector contributes HIGH and is
    logged — an internal analyzer error must fail closed, not open the gate."""

    detectors: list[Detector] = field(default_factory=list)
    propagate_unknown: bool = False

    def security_risk(self, tool_name: str, args: dict) -> SecurityRisk:
        results: list[SecurityRisk] = []
        for detector in self.detectors:
            try:
                risk = detector(tool_name, args)
            except Exception:
                logger.exception("security detector %r failed (fail-closed -> HIGH)", detector)
                results.append(SecurityRisk.HIGH)
                continue
            results.append(risk if isinstance(risk, SecurityRisk) else SecurityRisk.HIGH)
        concrete = [r for r in results if r is not SecurityRisk.UNKNOWN]
        if not concrete:
            return SecurityRisk.UNKNOWN
        if self.propagate_unknown and any(r is SecurityRisk.UNKNOWN for r in results):
            return SecurityRisk.UNKNOWN
        return max(concrete)


_COMMAND_ARG_KEYS = ("command", "cmd")


def classify_tool_call(tool_name: str, args: dict) -> tuple[SecurityRisk, list[str]]:
    """One risk verdict + detector IDs for a tool call, fusing Hermes' existing
    detectors: semantic safety floors, hardline/dangerous command regexes, and the
    structural shell AST audit. Reads (no command arg) stay LOW."""
    ids: list[str] = []

    def floor_detector(name: str, a: dict) -> SecurityRisk:
        from tools.approval_semantic_floors import semantic_floor_hit

        hit = semantic_floor_hit(name, a)
        if hit is not None:
            ids.append(f"floor.{hit[0]}")
            return SecurityRisk.HIGH
        return SecurityRisk.LOW

    def shell_detector(name: str, a: dict) -> SecurityRisk:
        command = next((a[k] for k in _COMMAND_ARG_KEYS if isinstance(a.get(k), str)), None)
        if command is None:
            return SecurityRisk.LOW
        from approval.detection.patterns import detect_dangerous_command, detect_hardline_command
        from tools.shell_ast_audit import scan_shell_command

        if detect_hardline_command(command)[0]:
            ids.append("hardline")
        if detect_dangerous_command(command)[0]:
            ids.append("dangerous")
        scan = scan_shell_command(command)
        ids.extend(f"shell.{d}" for d in scan.detectors)
        if scan.detectors:
            return scan.risk
        if "hardline" in ids:
            return SecurityRisk.HIGH
        if "dangerous" in ids:
            return SecurityRisk.MEDIUM
        return SecurityRisk.LOW

    gate = EnsembleGate(detectors=[floor_detector, shell_detector])
    risk = gate.security_risk(tool_name, args)
    return risk, ids
