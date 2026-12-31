"""Profile-local IMAP restart state. Never store headers, credentials or bodies."""

import hashlib
import imaplib
import json
import logging

from hermes_constants import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)


def _number(imap: imaplib.IMAP4, key: str) -> int:
    _, values = imap.response(key)
    if not values or not values[0] or not values[0].isdigit() or int(values[0]) < 1:
        raise imaplib.IMAP4.error(f"Missing or invalid INBOX {key}")
    return int(values[0])


class InboxCheckpoint:
    """Keep the first outstanding UID and any later successes across a fetch gap."""

    def __init__(self, host: str, port: int, address: str):
        account = hashlib.sha256(f"{host.lower()}:{port}\0{address}".encode()).hexdigest()
        self.path = get_hermes_home() / "state" / f"email-inbox-{account}.json"
        self.validity = 0
        self.start = 0
        self.done: set[bytes] = set()

    def restore(self, imap: imaplib.IMAP4) -> None:
        epoch = _number(imap, "UIDVALIDITY")
        end = _number(imap, "UIDNEXT")
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            saved = None
        if saved is not None and saved["uidvalidity"] == epoch:
            start, done = saved["next_uid"], saved["consumed"]
            if not (type(start) is int and 1 <= start <= end and isinstance(done, list)
                    and all(type(n) is int and start <= n < end for n in done)):
                raise ValueError("Invalid INBOX checkpoint")
            self.validity, self.start = epoch, start
            self.done = {str(n).encode() for n in done}
            logger.info("[Email] Restored INBOX checkpoint for restart recovery")
            return
        # UIDVALIDITY changes invalidate every old UID. Never replay a replacement mailbox.
        self._save(epoch, end, set())
        logger.info("[Email] Initialized INBOX checkpoint at current mailbox boundary")

    def boundary(self, imap: imaplib.IMAP4) -> int:
        if _number(imap, "UIDVALIDITY") != self.validity:
            raise imaplib.IMAP4.error("INBOX UIDVALIDITY changed, reconnecting")
        end = _number(imap, "UIDNEXT")
        if end < self.start:
            raise imaplib.IMAP4.error("INBOX UIDNEXT moved backwards")
        return end

    def advance(self, end: int, candidates: set[bytes], seen: set[bytes]) -> None:
        # UIDNEXT was captured before SEARCH. Do not skip arrivals racing this poll.
        pending = candidates - seen
        start = min(end, min(map(int, pending), default=end))
        done = {uid for uid in self.done | seen if int(uid) >= start}
        if start != self.start or done != self.done:
            self._save(self.validity, start, done)

    def _save(self, epoch: int, start: int, done: set[bytes]) -> None:
        data = {"uidvalidity": epoch, "next_uid": start, "consumed": sorted(map(int, done))}
        atomic_json_write(self.path, data, mode=0o600, fsync_dir=True)
        self.validity, self.start, self.done = epoch, start, done
