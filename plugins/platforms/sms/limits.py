"""Opt-in Twilio admission. Reserve before POST, including when its outcome may be unknown."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import logging
from pathlib import Path
import sqlite3
import time

from hermes_cli.config import ConfigStore

logger = logging.getLogger(__name__)

_BASIC = frozenset(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./"
    "0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")
_EXTENDED = frozenset("\f^{}\\[~]|€")


@dataclass(frozen=True)
class Limits:
    monthly_cents: int = 2000
    reserve_cents: int = 200
    warning_cents: int = 1500
    segment_cents: int = 2
    daily_segments: int = 100
    burst_messages: int = 10
    burst_minutes: int = 5
    duplicate_minutes: int = 5

    @property
    def cutoff(self) -> int:
        return self.monthly_cents - self.reserve_cents

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            minimum = 0 if field.name in {"reserve_cents", "warning_cents", "duplicate_minutes"} else 1
            maximum = 1440 if field.name.endswith("_minutes") else 100_000_000
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(field.name)
        if self.cutoff < self.segment_cents or self.warning_cents > self.cutoff:
            raise ValueError("invalid send cutoff")


def read_limits(home: Path, config) -> Limits | None:
    # A live adapter can outlast a dashboard edit. Read the sending profile, even on a
    # routed turn whose active home belongs to the receiving conversation instead.
    doc = ConfigStore.for_home(home).read("effective", on_error="raise", backup=False)
    sms = doc.get("platforms", {}).get("sms", {})
    fallback = getattr(config, "extra", {}).get("send_limits", {})
    raw = sms.get("extra", {}).get("send_limits", sms.get("send_limits", fallback))
    if not isinstance(raw, dict):
        raise ValueError("invalid send_limits")
    if not raw or raw.get("enabled") is False:
        return None
    if raw.get("enabled") is not True:
        raise ValueError("expected explicit opt-in")
    return Limits(**{k: v for k, v in raw.items() if k != "enabled"})


def segments(text: str) -> int:
    """GSM-7 or UTF-16 units, with escape and surrogate pairs kept together."""
    if not text:
        raise ValueError("empty message")
    if all(c in _BASIC or c in _EXTENDED for c in text):
        widths = [2 if c in _EXTENDED else 1 for c in text]
        single, multi = 160, 153
    else:
        widths = [2 if ord(c) > 0xffff else 1 for c in text]
        single, multi = 70, 67
    if sum(widths) <= single:
        return 1
    count, used = 1, 0
    for width in widths:
        if used + width > multi:
            count += 1
            used = 0
        used += width
    return count


def reported_cents(data: dict, sid: str, period: str) -> int:
    record, = data["usage_records"]
    if (record["account_sid"] != sid or record["category"] != "totalprice"
            or record["price_unit"].lower() != "usd" or record["start_date"] != period + "-01"):
        raise ValueError("unexpected usage record")
    price = Decimal(str(record["price"]))
    if not price.is_finite() or not 0 <= price <= 10**9:
        raise ValueError("invalid price")
    return int((price * 100).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class Reservation:
    account: str
    period: str
    observed: int
    digest: str
    segments: int
    messages: int

    @classmethod
    def for_send(cls, sid: str, period: str, observed: int, recipient: str, chunks: list[str]) -> Reservation:
        digest = sha256((recipient + "\0" + "".join(chunks).strip()).encode()).hexdigest()
        return cls(sha256(sid.encode()).hexdigest(), period, observed, digest, sum(map(segments, chunks)), len(chunks))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS months (
    account TEXT, month TEXT, cents INTEGER NOT NULL, warned INTEGER NOT NULL, PRIMARY KEY(account, month)
);
CREATE TABLE IF NOT EXISTS sends (
    account TEXT, stamp INTEGER, digest TEXT, segments INTEGER, messages INTEGER
);
CREATE INDEX IF NOT EXISTS by_time ON sends(account,stamp);
"""


def _rate_check(db, limits: Limits, item: Reservation, now: int, midnight: int) -> str | None:
    # Keep a full day even for short windows, so increasing a limit's window still sees prior sends.
    db.execute("DELETE FROM sends WHERE stamp<=?", (now - 86400,))
    daily, burst, duplicate = db.execute(
        "SELECT TOTAL(CASE WHEN stamp>=? THEN segments END), TOTAL(CASE WHEN stamp>? THEN messages END),"
        " MAX(CASE WHEN digest=? THEN stamp END) FROM sends WHERE account=?",
        (midnight, now - limits.burst_minutes * 60, item.digest, item.account),
    ).fetchone()
    if daily + item.segments > limits.daily_segments:
        return "daily segment limit"
    if burst + item.messages > limits.burst_messages:
        return "burst limit"
    if duplicate is not None and duplicate > now - limits.duplicate_minutes * 60:
        return "duplicate message"
    return None


def reserve(home: Path, limits: Limits, item: Reservation) -> str | None:
    """Serialize gateway and standalone senders. Provider lag must never refund local reservations."""
    folder = home / "sms"
    folder.mkdir(mode=0o700, exist_ok=True)
    with closing(sqlite3.connect(folder / "limits.db", timeout=2)) as db, db:
        db.executescript(_SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        now = int(time.time())
        today = datetime.fromtimestamp(now, UTC)
        if item.period != today.strftime("%Y-%m"):
            return "usage period changed"
        midnight = int(today.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
        estimated, warned = db.execute(
            "SELECT cents, warned FROM months WHERE account=? AND month=?", (item.account, item.period),
        ).fetchone() or (0, 0)
        estimated = max(item.observed, estimated)
        charge = limits.segment_cents * item.segments
        reason = ("monthly budget" if estimated + charge > limits.cutoff
                  else _rate_check(db, limits, item, now, midnight))
        if not reason:
            estimated += charge
            db.execute("INSERT INTO sends VALUES(?,?,?,?,?)",
                       (item.account, now, item.digest, item.segments, item.messages))
        if limits.warning_cents and estimated >= limits.warning_cents and not warned:
            logger.warning("[sms] Twilio warning threshold reached. Estimated usage $%.2f, cutoff $%.2f UTC month.",
                           estimated / 100, limits.cutoff / 100)
            warned = 1
        db.execute("INSERT OR REPLACE INTO months VALUES(?,?,?,?)", (item.account, item.period, estimated, warned))
        return reason
