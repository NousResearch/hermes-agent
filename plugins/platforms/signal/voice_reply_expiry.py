"""Persist deletion receipts for automatically spoken Signal replies."""

import asyncio
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DAY_MS = 86_400_000


def expiry_minutes(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 1380:
        raise ValueError("Signal voice_reply_expiry_minutes must be an integer from 0 to 1380")
    return value


class VoiceReplyExpiry:
    def __init__(self, path: Path, account: str):
        self.path = path
        self.account = account

    def _remember(self, target: str, sent: int, minutes: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS pending (
                account TEXT NOT NULL, target TEXT NOT NULL, sent INTEGER NOT NULL,
                due INTEGER NOT NULL, PRIMARY KEY (account, target, sent))""")
            db.execute("INSERT OR IGNORE INTO pending VALUES (?, ?, ?, ?)",
                       (self.account, target, sent, sent + minutes * 60_000))

    async def remember(self, target: str, sent: int, minutes: int) -> None:
        await asyncio.to_thread(self._remember, target, sent, minutes)

    def _due(self) -> list[tuple[str, int]]:
        if not self.path.is_file():
            return []
        now = int(time.time() * 1000)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM pending WHERE account = ? AND sent <= ?", (self.account, now - DAY_MS))
            return db.execute("SELECT target, sent FROM pending WHERE account = ? AND due <= ? "
                              "ORDER BY due LIMIT 32", (self.account, now)).fetchall()

    def _settle(self, target: str, sent: int, done: bool) -> None:
        key = (self.account, target, sent)
        with closing(sqlite3.connect(self.path)) as db, db:
            if done:
                db.execute("DELETE FROM pending WHERE account = ? AND target = ? AND sent = ?", key)
            else:
                db.execute("UPDATE pending SET due = ? WHERE account = ? AND target = ? AND sent = ?",
                           (int(time.time() * 1000) + 60_000, *key))

    async def process_due(self, remove) -> None:
        """Close the database before each RPC. A cancelled send leaves the receipt for restart."""
        for target, sent in await asyncio.to_thread(self._due):
            # A slow earlier RPC can carry the next receipt past Signal's 24-hour limit.
            expired = int(time.time() * 1000) >= sent + DAY_MS
            done = expired or await remove(target, sent)
            await asyncio.to_thread(self._settle, target, sent, done)
