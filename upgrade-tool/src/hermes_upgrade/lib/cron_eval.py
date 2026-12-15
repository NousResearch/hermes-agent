"""Select with evaluator(target), never the source release or an installed croniter.

is_valid checks constructor acceptance only, not whether an occurrence exists.
Use next(ev.following(expr, base)) for one get_next(datetime), or keep that
iterator for consecutive cadence samples and wall retries. Pass the exact tagged
base: aware with machine-supplied zone/offset, or naive wall time where the
release strips the zone. No normalization, fold choice or clock lookup here.
previous(expr, dt) takes the unshifted lattice candidate; it does the string
conversion and one-second shift. Iteration and previous raise CronError on
failure; the pass decides whether that means a match, fallback or failed scan.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, cast

from hermes_upgrade import RELEASES
from hermes_upgrade._vendor import croniter_6_0_0, croniter_6_2_4


class CronError(ValueError):
    """Scheduling failed; never include stored values in the diagnostic."""


@dataclass(frozen=True, slots=True)
class Evaluator:
    version: Literal['6.0.0', '6.2.4']

    @property
    def _cron(self) -> type[croniter_6_0_0.croniter] | type[croniter_6_2_4.croniter]:
        return croniter_6_0_0.croniter if self.version == '6.0.0' else croniter_6_2_4.croniter

    def is_valid(self, expr: str) -> bool:
        # Default expansion ignores the start timestamp. Avoid the constructor's time() fallback.
        try:
            self._cron(expr, 0.0)
        except Exception:
            return False
        return True

    def following(self, expr: str, base: datetime) -> Iterator[datetime]:
        try:
            cursor = self._cron(expr, base)
            while True:
                yield cast(datetime, cursor.get_next(datetime))
        except Exception:
            raise CronError('cron evaluation failed') from None

    def previous(self, expr: object, dt: datetime) -> datetime:
        try:
            cursor = self._cron(str(expr), dt + timedelta(seconds=1))
            return cast(datetime, cursor.get_prev(datetime))
        except Exception:
            raise CronError('cron evaluation failed') from None


def evaluator(target: str) -> Evaluator:
    if target not in RELEASES:
        raise CronError('unsupported target release')
    return Evaluator('6.0.0' if RELEASES.index(target) < RELEASES.index('0.22.6') else '6.2.4')
