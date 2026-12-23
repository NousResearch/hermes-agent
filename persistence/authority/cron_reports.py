"""Values for an already completed cron report delivered through the session FIFO."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..conversation.sessions import SessionRecord
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import HistoryActor
from .vocabulary import OwnerRule

REPORT_PRINCIPAL = "cron-report"
REPORT_RECEIPT_PREFIX = "gateway.cron_report.v1:"


@dataclass(frozen=True)
class CronReportTarget:
    pinned: str
    profile: str
    actor: HistoryActor
    owner: OwnerRule
    has_message_route: Callable[[SessionRecord], bool]
