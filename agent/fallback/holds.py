"""Profile-owned opaque route holds. No transport, identity or secret resolution.

Only gateway agents opt in, using their already-bound persistence handle. Epoch
seconds survive process restart; local deadlines prevent wall-clock jumps from
shortening a hold during a process lifetime. CAS makes prune and max-merge one
operation, including first creation. A store failure never means 'available'.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import time
from datetime import datetime
from uuid import uuid4

import hermes_time
from agent.fallback.state import read_state, reset_epoch


class RouteUnavailable(RuntimeError):
    """No permitted route is eligible, or cooldown persistence is unavailable."""


def entry_id(provider: str, name: str, model: str) -> str:
    """Hash only allowlisted config labels, never a URL, key, or runtime error."""
    labels = [str(provider).strip().lower(), str(name), str(model)]
    return hashlib.sha256(json.dumps(labels, separators=(",", ":")).encode()).hexdigest()


class EntryHolds:
    """One bounded, versioned state_meta value in the bound profile store."""

    def __init__(self, repository):
        self.repository = repository
        self.local: dict[str, float] = {}
        self.providers: dict[str, str] = {}
        self.clears: dict[str, int] = {}

    def update(self, entry: str | None = None, until: float = 0) -> dict[str, float]:
        key = "fallback:cooldowns:v1"
        now = time.time()
        for _ in range(32):
            raw = self.repository.get(key)
            try:
                entries, providers, clears = read_state(raw)
                entries = {k: float(v) for k, v in entries.items() if float(v) > now}
                if entry is not None:
                    entries[entry] = max(entries.get(entry, 0), until)
                providers = {k: self.providers.get(k) or providers.get(k, "") for k in entries}
                value = json.dumps({"version": 2, "entries": entries, "providers": providers, "clears": clears},
                                   sort_keys=True, separators=(",", ":"))
                if len(entries) > 256 or len(clears) > 256 or len(value) > 262144:
                    raise ValueError("cooldown state is full")
            except (ValueError, TypeError, KeyError) as error:
                raise RouteUnavailable("Cooldown state unavailable") from error
            if raw is None and not entries and not clears:
                return entries  # lazy creation
            if raw == value or self.repository.replace(key, raw, value):
                self._observe_clears(providers, clears)
                return entries
        raise RouteUnavailable("Cooldown state contention; no request sent")

    def _observe_clears(self, providers: dict, clears: dict) -> None:
        # A durable generation invalidates cached monotonic holds too, including
        # after another process pruned their expired epoch during a clock jump.
        changed = {p for p, generation in clears.items() if self.clears.get(p, 0) != generation}
        self.local = {k: v for k, v in self.local.items() if "" not in changed and self.providers.get(k) not in changed}
        self.providers.update(providers)
        self.clears = clears

    def clear_provider(self, provider: str, *aliases: str) -> int | None:
        """CAS clear; None means unreadable state was explicitly discarded.

        Only this operator path may recover corruption. Its global generation
        revokes cached monotonic holds whose labels the unreadable value lost.
        """
        labels = {p.strip().lower() for p in (provider, *aliases) if p.strip()}
        if not labels:
            raise ValueError("provider label required")
        key = "fallback:cooldowns:v1"
        for _ in range(32):
            raw = self.repository.get(key)
            try:
                entries, providers, clears = read_state(raw)
            except (ValueError, TypeError, KeyError):
                entries, providers, clears = {}, {}, {"": uuid4().int}
                count = None
            else:
                entries = {k: v for k, v in entries.items() if float(v) > time.time()}
                if any(not providers.get(k) for k in entries):
                    raise RouteUnavailable("Unlabelled legacy holds need route rebinding before scoped clear")
                removed = {k for k in entries if providers[k] in labels}
                count = len(removed)
                entries = {k: v for k, v in entries.items() if k not in removed}
                providers = {k: v for k, v in providers.items() if k in entries}
                for label in labels:
                    clears[label] = clears.get(label, 0) + 1
            value = json.dumps({"version": 2, "entries": entries, "providers": providers, "clears": clears},
                               sort_keys=True, separators=(",", ":"))
            try:
                read_state(value)
            except (ValueError, TypeError, KeyError) as error:
                raise RouteUnavailable("Cooldown state is full") from error
            if self.repository.replace(key, raw, value):
                self._observe_clears(providers, clears)
                return count
        raise RouteUnavailable("Cooldown state contention; reset not applied")

    def remaining(self, entry: str) -> float:
        epoch = self.update().get(entry, 0)
        mono = hermes_time.deadline_clock()
        self.local = {k: v for k, v in self.local.items() if v > mono}
        deadline = max(self.local.get(entry, 0), mono + max(0, epoch - time.time()))
        if deadline > mono:
            if entry not in self.local and len(self.local) >= 256:
                raise RouteUnavailable("Local cooldown state is full")
            self.local[entry] = deadline
        else:
            self.local.pop(entry, None)
        return max(0, deadline - mono)

    def record(self, entry: str, reset_at) -> float:
        now = time.time()
        parsed = reset_epoch(reset_at)
        until = parsed if parsed is not None and parsed > now else now + 300
        self.update(entry, until)
        return self.remaining(entry)


class RouteCooldowns:
    """Gateway binding: stable provider + config name/slot + model labels.

    Names (or unique provider/model labels) survive reordering. Ambiguous
    duplicate labels are refused rather than transferring a hold to another
    entry. Underlying account changes within an entry are outside this contract.
    """

    def __init__(self, store, primary: dict):
        self.holds = EntryHolds(store.state_meta)
        self.blocked_until = 0.0
        self.admission_error = ""
        self.pending = None
        provider = primary.get("provider") or ""
        requested = primary.get("requested_provider") or ""
        label = requested if provider == "custom" and requested not in ("", "auto", "custom") else provider
        self.provider = str(label).strip().lower()
        self.primary = entry_id(label, "primary", primary.get("model") or "")
        self.holds.providers[self.primary] = self.provider

    def candidate(self, entry: dict, _position: int) -> str:
        provider = str(entry.get("provider") or "").strip().lower()
        opaque = entry_id(provider, entry.get("name") or "fallback", entry.get("model") or "")
        self.holds.providers[opaque] = provider
        return opaque

    def candidates(self, agent) -> list[str | None]:
        ids = [self.candidate(e, i) for i, e in enumerate(agent._fallback_chain)]
        # Refuse only the ambiguous entries, never an unrelated healthy route.
        counts = {entry: ids.count(entry) for entry in set(ids)}
        return [entry if counts[entry] == 1 else None for entry in ids]

    def stage(self, agent, reset_at) -> None:
        """Recovery declined; defer the write until a fallback walk leaves the entry."""
        if any(self.candidates(agent)):
            self.pending = (self.current(agent), reset_at)

    def leaving(self, agent) -> float | None:
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] == self.current(agent):
            self.record(agent, pending[1])
        return self.holds.remaining(self.current(agent)) if agent._fallback_chain else None

    def current(self, agent) -> str:
        return getattr(agent, "_cooldown_entry_id", None) or self.primary

    def record(self, agent, reset_at) -> float:
        """Called only for an actual 429, not a billing verdict/402."""
        seconds = self.holds.record(self.current(agent), reset_at)
        if self.current(agent) == self.primary:
            agent._rate_limited_until = max(getattr(agent, "_rate_limited_until", 0) or 0,
                                          hermes_time.deadline_clock() + seconds)
        return seconds

    def prepare(self, agent) -> bool:
        """True when durable admission owns this turn; do not restore the primary."""
        self.blocked_until = 0.0
        self.admission_error = ""
        self.pending = None
        try:
            return self._prepare_held_primary(agent)
        except (RouteUnavailable, OSError) as error:
            # Turn admission runs outside the API exception handler. Defer the
            # refusal to before_send so it becomes the normal terminal verdict.
            self.admission_error = str(error)
            return True

    def _prepare_held_primary(self, agent) -> bool:
        remaining = self.holds.remaining(self.primary)
        if remaining <= 0:
            # An explicit clear also revokes the cached primary cooldown.
            agent._rate_limited_until = 0
            return False
        allowed = self.candidates(agent)
        agent._rate_limited_until = max(getattr(agent, "_rate_limited_until", 0) or 0,
                                      hermes_time.deadline_clock() + remaining)
        if self.current(agent) in allowed and not self.holds.remaining(self.current(agent)):
            agent._fallback_index = allowed.index(self.current(agent)) + 1
            return True
        agent._fallback_index = 0
        if not agent._try_activate_fallback():
            remaining_holds = [self.holds.remaining(e) for e in [self.primary, *allowed] if e is not None]
            self.blocked_until = time.time() + min(v for v in remaining_holds if v > 0)
        return True

    def before_send(self, agent) -> None:
        self.pending = None  # same-entry retry, not a fallback departure
        if self.admission_error:
            raise RouteUnavailable(f"{self.admission_error}. No request sent. "
                                   f"Recover timer state: hermes auth reset {shlex.quote(self.provider)}")
        if self.blocked_until:
            raise RouteUnavailable(self.explanation(agent, self.blocked_until))
        try:
            remaining = self.holds.remaining(self.current(agent))
        except (RouteUnavailable, OSError) as error:
            raise RouteUnavailable(f"Cooldown state unavailable. No request sent. "
                                   f"Recover timer state: hermes auth reset {shlex.quote(self.provider)}") from error
        if remaining > 0:
            # Payload is already assembled for this entry. Never swap its client
            # underneath that payload; stop rather than send to a held route.
            raise RouteUnavailable(self.explanation(agent, time.time() + remaining))

    def explanation(self, agent, until: float) -> str:
        primary_remaining = self.holds.remaining(self.primary)
        provider = self.provider if primary_remaining else self.holds.providers.get(self.current(agent), self.provider)
        subject = "Primary" if primary_remaining else "Route"
        if primary_remaining:
            until = time.time() + primary_remaining
        zone = hermes_time.get_timezone()
        local = datetime.fromtimestamp(until, tz=zone)
        if zone is None:
            local = local.astimezone()
        reset = local.strftime("%Y-%m-%d %H:%M:%S (%z)")
        availability = "no fallback available" if agent._fallback_chain else "no fallback configured"
        return (f"All permitted routes held or unavailable. {subject} {provider} rate-limited until {reset}; "
                f"{availability}. No request sent. Clear now: hermes auth reset {shlex.quote(provider)}")