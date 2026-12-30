"""Secure single-holder browser human-handoff lease registry and blind-secret fill helpers.

Security invariants:
- Capability tokens are 256-bit random URL-safe strings; ONLY their SHA-256 hex digest is stored
  in memory, never persisted to disk, never logged, and never returned in model-facing tool output.
- While a handoff lease is active for a ``task_id``, agent browser tools (``browser_exec``,
  ``browser_cdp``, ``browser_dialog``, ``browser_vault``) fail closed on that task so the agent
  cannot race or observe human input while the user is typing credentials.
- Any secret submitted through the blind-secret endpoint is registered immediately with
  ``agent.redact.register_vault_redaction_value`` inside the handoff session's exact profile home
  before being written into the live CDP page, so no later browser snapshot, log line, or tool
  return can echo the secret back to the model.
- Completed handoffs immediately revoke write/control capability and serve at most a single frozen
  snapshot captured at completion time for a hard bounded TTL (never a live camera on the tab).
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import json
import logging
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


class HandoffConflictError(RuntimeError):
    """Raised when another human controller already holds the target browser lease."""


def _screen_lease_module() -> Any:
    """Return optional ``browser.screen_lease`` module (#173122) when present, else None."""
    mod = sys.modules.get("browser.screen_lease")
    if mod is not None:
        return mod
    try:
        return importlib.import_module("browser.screen_lease")
    except ModuleNotFoundError:
        return None


def _targets_conflict(lease_target: Optional[str], query_target: Optional[str]) -> bool:
    """True when two target identifiers refer to the same tab (or either is unscoped)."""
    lt = (lease_target or "").strip()
    qt = (query_target or "").strip()
    if lt and qt:
        return lt == qt
    return True


def _lease_is_human(lease: Any) -> bool:
    return getattr(lease, "holder", None) == "human"

DEFAULT_HANDOFF_TIMEOUT_S = 600.0
MIN_HANDOFF_TIMEOUT_S = 30.0
MAX_HANDOFF_TIMEOUT_S = 1800.0
COMPLETED_VIEW_TTL_S = 600.0
SECURITY_DISCLOSURE = (
    "You will sign in or act inside the agent's browser session. "
    "Some sites may show a new-device alert. Passwords, codes, and cards typed here "
    "never enter chat history or model context."
)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()


def _site_label(url: str, fallback: str = "") -> str:
    if fallback and fallback.strip():
        return fallback.strip()[:120]
    try:
        parsed = urlparse(url or "")
        if parsed.netloc:
            return parsed.netloc[:120]
    except ValueError:
        logger.debug("handoff _site_label could not parse url")
    return "browser"


@contextlib.contextmanager
def _scoped_profile_home(profile_home: str):
    """Temporarily bind the profile scope to the handoff session's owning profile."""
    if not profile_home:
        yield
        return
    from agent.runtime_scope import bind_profile_scope  # health: allow PLC0415 -- optional runtime scope binding

    with bind_profile_scope(profile_home):
        yield


@dataclass
class HandoffSession:
    """In-memory state for one human browser handoff."""

    handoff_id: str
    token_hash: str
    task_id: str
    session_id: str
    owner_user_id: str
    site: str
    reason: str
    mode: str  # "takeover" | "secret"
    created_at: float
    expires_at: float
    profile_home: str = ""
    target_id: str = ""
    generation: int = 0
    screen_lease_epoch: Optional[int] = None
    owns_screen_lease: bool = False
    status: str = "active"  # "active" | "completed" | "cancelled" | "expired"
    fields_filled: list[str] = field(default_factory=list)
    saved_to_vault: bool = False
    completed_by: str = ""
    completed_snapshot: Optional[dict[str, str]] = field(default=None, repr=False)
    completed_view_expires_at: float = 0.0
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _on_settle: list[Callable[[HandoffSession], None]] = field(default_factory=list, repr=False)

    def add_settle_callback(self, cb: Callable[[HandoffSession], None]) -> None:
        with self._lock:
            already = self.status != "active"
            if not already:
                self._on_settle.append(cb)
        if already:
            try:
                cb(self)
            except Exception:  # health: allow BLE001 -- settle observers must not break handoff completion
                logger.debug("handoff settle callback error", exc_info=True)

    def is_active(self, *, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        expired_now = False
        with self._lock:
            if self.status != "active":
                return False
            if t >= self.expires_at:
                self.status = "expired"
                self._done_event.set()
                cbs = list(self._on_settle)
                self._on_settle.clear()
                expired_now = True
            else:
                return True
        if expired_now:
            self._release_screen_lease()
        for cb in cbs:
            try:
                cb(self)
            except Exception:  # health: allow BLE001 -- expire observers must not break timeout path
                logger.debug("handoff expire callback error", exc_info=True)
        return False

    def touch(self) -> None:
        """Refresh bridged ``browser.screen_lease`` activity while the human is interacting."""
        if not self.owns_screen_lease or not self.is_active():
            return
        sl = _screen_lease_module()
        if sl is None or not hasattr(sl, "touch"):
            return
        try:
            with _scoped_profile_home(self.profile_home):
                sl.touch(self.handoff_id, epoch=self.screen_lease_epoch)
        except Exception:  # health: allow BLE001 -- optional lease bridge refresh must not break input
            logger.debug("handoff screen_lease touch failed", exc_info=True)

    def _release_screen_lease(self) -> None:
        if not self.owns_screen_lease:
            return
        sl = _screen_lease_module()
        if sl is None or not hasattr(sl, "release"):
            return
        try:
            with _scoped_profile_home(self.profile_home):
                sl.release(self.handoff_id, epoch=self.screen_lease_epoch)
        except Exception:  # health: allow BLE001 -- optional lease bridge release must not break settle
            logger.debug("handoff screen_lease release failed", exc_info=True)

    def can_view_completed(self, *, now: Optional[float] = None) -> bool:
        """True only while a completed handoff is inside its hard read-only grace TTL."""
        t = time.monotonic() if now is None else now
        with self._lock:
            if self.status != "completed":
                return False
            if t >= self.completed_view_expires_at:
                self.completed_snapshot = None
                return False
            return True

    def complete(
        self,
        *,
        completed_by: str = "human",
        snapshot: Optional[dict[str, Any]] = None,
    ) -> bool:
        frozen: Optional[dict[str, str]] = None
        if isinstance(snapshot, dict) and snapshot.get("ok"):
            frozen = {
                "url": str(snapshot.get("url") or ""),
                "title": str(snapshot.get("title") or ""),
                "jpeg_b64": str(snapshot.get("jpeg_b64") or ""),
            }
        return self._settle("completed", completed_by=completed_by, snapshot=frozen)

    def cancel(self, *, reason: str = "cancelled") -> bool:
        return self._settle("cancelled", completed_by=reason)

    def _settle(
        self,
        new_status: str,
        *,
        completed_by: str = "",
        snapshot: Optional[dict[str, str]] = None,
    ) -> bool:
        with self._lock:
            if self.status != "active":
                return False
            self.status = new_status
            self.completed_by = completed_by
            if new_status == "completed":
                self.completed_snapshot = snapshot
                self.completed_view_expires_at = time.monotonic() + COMPLETED_VIEW_TTL_S
            self._done_event.set()
            cbs = list(self._on_settle)
            self._on_settle.clear()
        self._release_screen_lease()
        for cb in cbs:
            try:
                cb(self)
            except Exception:  # health: allow BLE001 -- settle observers must not break handoff completion
                logger.debug("handoff settle callback error", exc_info=True)
        return True

    def record_blind_fill(self, filled_fields: list[str], *, saved_to_vault: bool = False) -> None:
        with self._lock:
            for name in filled_fields:
                if name not in self.fields_filled:
                    self.fields_filled.append(name)
            if saved_to_vault:
                self.saved_to_vault = True

    def wait(
        self,
        *,
        cancelled: Callable[[], bool],
        heartbeat: Optional[Callable[[], None]] = None,
    ) -> str:
        """Block the agent thread until human taps 'I'm done', turn cancels, or TTL expires."""
        while not self._done_event.wait(min(1.0, max(0.0, self.expires_at - time.monotonic()))):
            if cancelled():
                self.cancel(reason="turn_interrupted")
                break
            if time.monotonic() >= self.expires_at:
                self.is_active()
                break
            if heartbeat is not None:
                heartbeat()
        with self._lock:
            return self.status

    def public_summary(self) -> dict[str, Any]:
        """Safe metadata for UI / model — NEVER contains raw tokens or secret values."""
        with self._lock:
            remaining = max(0, int(self.expires_at - time.monotonic())) if self.status == "active" else 0
            return {
                "handoff_id": self.handoff_id,
                "site": self.site,
                "reason": self.reason,
                "mode": self.mode,
                "target_id": self.target_id,
                "generation": self.generation,
                "status": self.status,
                "remaining_seconds": remaining,
                "fields_filled": list(self.fields_filled),
                "saved_to_vault": self.saved_to_vault,
                "security_note": SECURITY_DISCLOSURE,
            }


class HandoffRegistry:
    """Thread-safe process-wide registry of active browser human-handoff leases."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._create_lock = threading.Lock()
        self._by_id: dict[str, HandoffSession] = {}
        self._by_token_hash: dict[str, HandoffSession] = {}
        # Keyed by (profile_home, task_id) so multiplexed secondary profiles never collide with
        # or supersede another profile's active handoff.
        self._active_by_task: dict[tuple[str, str], HandoffSession] = {}
        self._generation = 0

    def create(
        self,
        *,
        task_id: str,
        reason: str,
        site: str = "",
        mode: str = "takeover",
        session_id: str = "",
        owner_user_id: str = "",
        profile_home: str = "",
        target_id: str = "",
        timeout_s: float = DEFAULT_HANDOFF_TIMEOUT_S,
    ) -> tuple[HandoffSession, str]:
        """Create a new active handoff lease; returns ``(session, raw_token)``.

        Binds the lease to ``(task_id, target_id, generation)``, coordinates with optional
        ``browser.screen_lease`` (#173122) so dual human controllers cannot collide on the same
        tab, and supersedes any prior ``browser_handoff`` lease on the same ``task_id``.
        """
        clamped_timeout = max(MIN_HANDOFF_TIMEOUT_S, min(MAX_HANDOFF_TIMEOUT_S, float(timeout_s)))
        clean_mode = mode if mode in ("takeover", "secret") else "takeover"
        clean_target = (target_id or "").strip()
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        handoff_id = f"ho_{secrets.token_hex(6)}"
        effective_home = (profile_home or "").strip() or str(get_hermes_home())
        effective_task = task_id or "default"

        # Serialize check -> optional screen_lease acquire -> commit on a dedicated lock distinct
        # from ``self._lock`` so ``is_active()`` expiry callbacks never self-deadlock on ``_lock``
        # and concurrent ``create()`` calls cannot race or invert screen_lease epochs.
        task_key = (effective_home, effective_task)
        with self._create_lock:
            now = time.monotonic()
            with self._lock:
                self._prune_locked(now)
                prev = self._active_by_task.get(task_key)
                peers = [
                    (other_key, other_sess)
                    for other_key, other_sess in self._active_by_task.items()
                    if other_key != task_key and other_key[0] == effective_home
                ]

            # Check ALL active peer handoffs in the same profile OUTSIDE ``self._lock`` (including
            # unscoped target_id="" peers via ``_targets_conflict``) so two tasks never share control.
            for _other_key, other_sess in peers:
                if _targets_conflict(other_sess.target_id, clean_target) and other_sess.is_active(now=now):
                    raise HandoffConflictError(
                        f"Another human handoff ({other_sess.handoff_id}) already controls this browser target."
                    )

            prev_id = prev.handoff_id if (prev is not None and prev.is_active(now=now)) else None

            # Bridge with browser.screen_lease (#173122) when present:
            # - Refuse if another human viewer already holds the same target (or unscoped profile).
            # - If another human holds an UNRELATED target, leave their screen_lease untouched
            #   (do not clobber or later release it).
            # - Otherwise acquire atomically so screen_lease.assert_agent_may_act() blocks the
            #   agent and non-holder viewers stop streaming.
            screen_lease_epoch: Optional[int] = None
            owns_screen_lease = False
            sl = _screen_lease_module()
            if sl is not None and hasattr(sl, "get") and hasattr(sl, "acquire"):
                with _scoped_profile_home(effective_home):
                    cur = sl.get()
                    other_human_holds = _lease_is_human(cur) and getattr(cur, "viewer_id", None) != prev_id
                    if other_human_holds:
                        if _targets_conflict(getattr(cur, "target_id", None), clean_target):
                            raise HandoffConflictError(
                                "Another human viewer already controls this browser via Browser Screen."
                            )
                        # Unrelated target held by another human: do not overwrite their lease.
                    else:
                        acquired = sl.acquire(
                            handoff_id,
                            target_id=clean_target or None,
                            reason=(reason or "browser_handoff").strip()[:200],
                            idle_timeout_s=clamped_timeout,
                        )
                        screen_lease_epoch = getattr(acquired, "epoch", None)
                        owns_screen_lease = True

            with self._lock:
                self._generation += 1
                generation = self._generation
                sess = HandoffSession(
                    handoff_id=handoff_id,
                    token_hash=token_hash,
                    task_id=effective_task,
                    session_id=session_id or "",
                    owner_user_id=str(owner_user_id or ""),
                    site=_site_label(site, fallback=site),
                    reason=(reason or "Complete sign-in or confirmation in the browser.").strip()[:500],
                    mode=clean_mode,
                    created_at=now,
                    expires_at=now + clamped_timeout,
                    profile_home=effective_home,
                    target_id=clean_target,
                    generation=generation,
                    screen_lease_epoch=screen_lease_epoch,
                    owns_screen_lease=owns_screen_lease,
                )
                prev = self._active_by_task.get(task_key)
                self._by_id[handoff_id] = sess
                self._by_token_hash[token_hash] = sess
                self._active_by_task[task_key] = sess
            if prev is not None and prev is not sess:
                prev.cancel(reason="superseded")
            sess.add_settle_callback(self._on_session_settled)
            return sess, raw_token

    def _on_session_settled(self, sess: HandoffSession) -> None:
        task_key = (sess.profile_home, sess.task_id)
        with self._lock:
            if self._active_by_task.get(task_key) is sess:
                self._active_by_task.pop(task_key, None)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - COMPLETED_VIEW_TTL_S
        stale_ids = [
            hid for hid, s in self._by_id.items()
            if s.status != "active" and (
                (s.status == "completed" and now >= s.completed_view_expires_at)
                or (s.status != "completed" and s.created_at < cutoff)
            )
        ]
        for hid in stale_ids:
            s = self._by_id.pop(hid, None)
            if s is not None:
                self._by_token_hash.pop(s.token_hash, None)

    def get_by_id(self, handoff_id: str) -> Optional[HandoffSession]:
        with self._lock:
            return self._by_id.get(handoff_id)

    def verify_token(self, raw_token: str, *, require_active: bool = True) -> Optional[HandoffSession]:
        """Look up a handoff session by capability token using constant-time digest check."""
        if not raw_token or len(raw_token) < 16 or len(raw_token) > 256:
            return None
        digest = _hash_token(raw_token)
        with self._lock:
            sess = self._by_token_hash.get(digest)
        if sess is None or not hmac.compare_digest(sess.token_hash, digest):
            return None
        if require_active and not sess.is_active():
            return None
        return sess

    def active_for_task(self, task_id: str, *, profile_home: str = "") -> Optional[HandoffSession]:
        """Return the active handoff lease locking ``(profile_home, task_id)``, or None."""
        eff_home = (profile_home or "").strip() or str(get_hermes_home())
        eff_task = task_id or "default"
        with self._lock:
            sess = self._active_by_task.get((eff_home, eff_task))
        if sess is None:
            return None
        if not sess.is_active():
            return None
        return sess

    def active_for_target(self, target_id: str, *, profile_home: str = "") -> Optional[HandoffSession]:
        """Return the active handoff lease bound to CDP ``target_id`` in ``profile_home``, or None."""
        clean = (target_id or "").strip()
        if not clean:
            return None
        eff_home = (profile_home or "").strip() or str(get_hermes_home())
        with self._lock:
            sessions = [s for (home, _task), s in self._active_by_task.items() if home == eff_home]
        for sess in sessions:
            if (sess.target_id == clean or not sess.target_id) and sess.is_active():
                return sess
        return None

    def active_for_resource(
        self,
        *,
        task_id: str = "",
        target_id: str = "",
        profile_home: str = "",
    ) -> Optional[HandoffSession]:
        """Unified ownership check matching by ``task_id`` or bound CDP ``target_id`` within ``profile_home``."""
        eff_home = (profile_home or "").strip() or str(get_hermes_home())
        if task_id:
            by_task = self.active_for_task(task_id, profile_home=eff_home)
            if by_task is not None:
                return by_task
        if target_id:
            return self.active_for_target(target_id, profile_home=eff_home)
        return None

    def has_active_for_profile(self, profile_home: str = "") -> bool:
        """True if any active human handoff exists under ``profile_home`` (protects against janitor reap)."""
        eff_home = (profile_home or "").strip() or str(get_hermes_home())
        with self._lock:
            sessions = [s for (home, _task), s in self._active_by_task.items() if home == eff_home]
        return any(s.is_active() for s in sessions)

    def cancel_task(self, task_id: str, *, reason: str = "browser_closed", profile_home: str = "") -> None:
        eff_task = task_id or "default"
        if profile_home:
            sess = self.active_for_task(eff_task, profile_home=profile_home)
            if sess is not None:
                sess.cancel(reason=reason)
            return
        with self._lock:
            matches = [s for (_home, t), s in self._active_by_task.items() if t == eff_task]
        for sess in matches:
            if sess.is_active():
                sess.cancel(reason=reason)

    def clear_all(self) -> None:
        with self._lock:
            sessions = list(self._by_id.values())
            self._by_id.clear()
            self._by_token_hash.clear()
            self._active_by_task.clear()
        for s in sessions:
            s.cancel(reason="reset")


HANDOFF_REGISTRY = HandoffRegistry()


def active_handoff_refusal(task_id: Optional[str], *, target_id: str = "") -> Optional[str]:
    """Return a refusal string while a human owns ``task_id`` / ``target_id``, else None.

    Shared by ``browser_exec``, ``browser_cdp``, ``browser_dialog``, and ``browser_vault`` so no
    sibling browser tool can observe or race the tab while the user is entering credentials.
    Also consults optional ``browser.screen_lease`` (#173122) when present, leaving unrelated
    browsers/targets usable when both leases carry distinct ``target_id`` values.
    """
    eff_task = task_id or "default"
    resolved_target = (target_id or "").strip()
    if not resolved_target:
        sup_mod = sys.modules.get("browser.supervisor")
        reg = getattr(sup_mod, "SUPERVISOR_REGISTRY", None) if sup_mod is not None else None
        sup = reg.get(eff_task) if reg is not None else None
        if sup is not None and hasattr(sup, "current_page_target_id"):
            resolved_target = (sup.current_page_target_id() or "").strip()

    if HANDOFF_REGISTRY.active_for_resource(task_id=eff_task, target_id=resolved_target) is not None:
        return (
            "A human browser_handoff session is currently active on this tab. "
            "Wait until the user taps 'I\\'m done' before running browser tools."
        )
    sl = _screen_lease_module()
    if sl is not None and hasattr(sl, "get"):
        try:
            cur = sl.get()
            if _lease_is_human(cur) and _targets_conflict(getattr(cur, "target_id", None), resolved_target):
                return (
                    "A human currently holds control of this browser tab via Browser Screen. "
                    "Wait until they hand control back before running browser tools."
                )
        except Exception:  # health: allow BLE001 -- degraded lease check must not crash tool call
            logger.debug("screen_lease check in active_handoff_refusal failed", exc_info=True)
    return None


def is_secret_entry_streaming_blocked(
    viewer_id: str = "",
    *,
    task_id: str = "",
    target_id: str = "",
) -> bool:
    """True when another surface must NOT stream frames of ``task_id`` / ``target_id``.

    Prevents a second Browser Screen viewer from observing the tab while the active handoff holder
    is typing passwords, 2FA codes, or payment details.
    """
    sess = HANDOFF_REGISTRY.active_for_resource(task_id=task_id, target_id=target_id)
    if sess is None:
        return False
    return (viewer_id or "") != sess.handoff_id


# ---------------------------------------------------------------------------
# Model-blind secret injection into the active CDP page (never echoes secrets)
# ---------------------------------------------------------------------------

_BLIND_FILL_JS_TEMPLATE = r"""
(() => {
  const payload = __PAYLOAD__;
  const filled = [];
  const isVisible = (el) => {
    if (!el || el.disabled || el.readOnly) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const setNative = (el, value) => {
    const proto = el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    el.focus();
    if (desc && typeof desc.set === 'function') {
      desc.set.call(el, value);
    } else {
      el.value = value;
    }
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  };
  const inputs = Array.from(document.querySelectorAll('input, textarea')).filter(isVisible);
  const metaText = (el) => [
    el.type, el.name, el.id, el.autocomplete, el.placeholder,
    el.getAttribute('aria-label') || ''
  ].join(' ').toLowerCase();

  if (payload.identifier) {
    const el = inputs.find((i) => {
      const t = (i.type || 'text').toLowerCase();
      if (!['email', 'text', 'tel'].includes(t)) return false;
      const m = metaText(i);
      return /email|user|login|account|identifier|phone/.test(m);
    }) || inputs.find((i) => ['email', 'text'].includes((i.type || 'text').toLowerCase()));
    if (el) { setNative(el, payload.identifier); filled.push('identifier'); }
  }
  if (payload.password) {
    const el = inputs.find((i) => (i.type || '').toLowerCase() === 'password');
    if (el) { setNative(el, payload.password); filled.push('password'); }
  }
  if (payload.code) {
    const codeStr = String(payload.code).trim();
    const otpBoxes = inputs.filter((i) => {
      const ml = parseInt(i.getAttribute('maxlength') || '0', 10);
      return ml === 1 && ['text', 'tel', 'number', 'password'].includes((i.type || 'text').toLowerCase());
    });
    if (otpBoxes.length >= codeStr.length && codeStr.length >= 4) {
      for (let idx = 0; idx < codeStr.length; idx++) {
        setNative(otpBoxes[idx], codeStr[idx]);
      }
      filled.push('code');
    } else {
      const el = inputs.find((i) => /one-time-code|otp|code|totp|token|verify|2fa|mfa/.test(metaText(i)))
        || inputs.find((i) => ['tel', 'number', 'text'].includes((i.type || 'text').toLowerCase()));
      if (el) { setNative(el, codeStr); filled.push('code'); }
    }
  }
  if (payload.card_number) {
    const el = inputs.find((i) => /cc-number|card.?num|cardnumber/.test(metaText(i)));
    if (el) { setNative(el, payload.card_number); filled.push('card_number'); }
  }
  if (payload.card_exp) {
    const el = inputs.find((i) => /cc-exp|expir|mm.?yy/.test(metaText(i)));
    if (el) { setNative(el, payload.card_exp); filled.push('card_exp'); }
  }
  if (payload.card_cvc) {
    const el = inputs.find((i) => /cc-csc|cvc|cvv|security.?code/.test(metaText(i)));
    if (el) { setNative(el, payload.card_cvc); filled.push('card_cvc'); }
  }
  return { filled };
})()
"""


def _save_login_to_profile_vault(
    supervisor: Any,
    payload: dict[str, str],
    *,
    expected_url: str = "",
) -> tuple[bool, str]:
    """Save a filled login to the owning profile's encrypted VaultStore.

    Refuses to save if the tab navigated to a different origin during injection.
    """
    identifier = (payload.get("identifier") or "").strip()
    password = payload.get("password") or ""
    if not identifier or not password:
        return False, "Saving to Vault requires both an email/username and a password."
    try:
        state = supervisor.get_page_state(timeout=3.0)
        url = str(state.get("url") or "")
        from agent.vault_store import VaultStore, normalize_origin
        origin = normalize_origin(url)
        if not origin:
            return False, "Could not determine page origin for Vault save."
        if expected_url:
            expected_origin = normalize_origin(expected_url)
            if expected_origin and expected_origin != origin:
                return False, "Page origin changed during fill; login was not saved to Vault."
        id_type = "email" if "@" in identifier else "username"
        store = VaultStore()
        store.add_item(
            kind="login",
            label=_site_label(url),
            secret={
                "identifier_type": id_type,
                "identifier": identifier,
                "password": password,
            },
            origin=origin,
        )
        return True, ""
    except Exception:  # health: allow BLE001 -- vault errors must never echo credential payloads
        logger.debug("blind handoff save_to_vault failed", exc_info=True)
        return False, "Could not save login to Vault (check Vault unlock/configuration)."


def complete_handoff_with_snapshot(
    sess: HandoffSession,
    *,
    completed_by: str = "user",
    supervisor: Any = None,
) -> bool:
    """Capture one frozen completion snapshot (best-effort) and settle ``sess`` as completed.

    Shared by HTTP ``/done``, Desktop card ``I'm done``, and Telegram inline ``I'm done`` so
    State-3 ``Open computer`` always renders the frozen browser frame.
    """
    frozen: Optional[dict[str, Any]] = None
    if sess.is_active():
        sup = supervisor
        if sup is None:
            sup_mod = sys.modules.get("browser.supervisor")
            reg = getattr(sup_mod, "SUPERVISOR_REGISTRY", None) if sup_mod is not None else None
            sup = reg.get(sess.task_id) if reg is not None else None
        if sup is not None and hasattr(sup, "capture_handoff_frame"):
            try:
                snap = sup.capture_handoff_frame()
                if snap.get("ok"):
                    frozen = {
                        "ok": True,
                        "url": snap.get("url", ""),
                        "title": snap.get("title", ""),
                        "jpeg_b64": snap.get("jpeg_b64", ""),
                    }
            except Exception:  # health: allow BLE001 -- snapshot failure must never block completion
                logger.debug("handoff completion snapshot failed", exc_info=True)
    return sess.complete(completed_by=completed_by, snapshot=frozen)


def register_live_typed_secret(text: str, *, profile_home: str = "") -> None:
    """Register live keyboard text typed during takeover for exact profile-scoped redaction."""
    if not text or len(text.strip()) < 2:
        return
    try:
        with _scoped_profile_home(profile_home):
            from agent.redact import register_vault_redaction_value
            register_vault_redaction_value(text)
    except Exception:  # health: allow BLE001 -- redaction registration must not echo typed text
        logger.debug("handoff live keyboard redaction registration failed", exc_info=True)


def inject_blind_secrets_into_supervisor(
    supervisor: Any,
    *,
    identifier: str = "",
    password: str = "",
    code: str = "",
    card_number: str = "",
    card_exp: str = "",
    card_cvc: str = "",
    save_to_vault: bool = False,
    profile_home: str = "",
) -> dict[str, Any]:
    """Inject user-supplied secrets directly into the active CDP tab without model exposure.

    Every secret value is registered with ``register_vault_redaction_value`` inside
    ``profile_home`` BEFORE injection so no subsequent browser read/log can reveal it.
    Only saves to Vault when a password field was actually filled and the page origin did not change.
    """
    from agent.redact import register_vault_redaction_value

    before_url = ""
    if save_to_vault and hasattr(supervisor, "get_page_state"):
        try:
            before_url = str((supervisor.get_page_state(timeout=2.5) or {}).get("url") or "")
        except Exception:  # health: allow BLE001 -- best-effort pre-fill origin capture
            before_url = ""

    payload: dict[str, str] = {}
    with _scoped_profile_home(profile_home):
        for key, val in (
            ("identifier", identifier),
            ("password", password),
            ("code", code),
            ("card_number", card_number),
            ("card_exp", card_exp),
            ("card_cvc", card_cvc),
        ):
            cleaned = (val or "").strip() if key != "password" else (val or "")
            if cleaned:
                payload[key] = cleaned
                if key != "identifier":
                    register_vault_redaction_value(cleaned)

        if not payload:
            return {
                "ok": False,
                "error": "no_fields_provided",
                "filled_fields": [],
                "saved_to_vault": False,
                "save_error": "",
            }

        js = _BLIND_FILL_JS_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))
        try:
            res = supervisor.evaluate_runtime(js, return_by_value=True, timeout=6.0)
        except Exception:  # health: allow BLE001 -- secret-bearing CDP boundary must never echo payload or traceback
            return {
                "ok": False,
                "error": "cdp_fill_failed",
                "filled_fields": [],
                "saved_to_vault": False,
                "save_error": "",
            }

        val = res.get("result") if isinstance(res, dict) and res.get("ok") else None
        filled = list(val.get("filled", [])) if isinstance(val, dict) else []

        saved = False
        save_error = ""
        if save_to_vault and "password" in filled and payload.get("password"):
            saved, save_error = _save_login_to_profile_vault(supervisor, payload, expected_url=before_url)

    return {
        "ok": bool(filled),
        "filled_fields": filled,
        "saved_to_vault": saved,
        "save_error": save_error,
        "error": "" if filled else "no_matching_inputs_found",
    }
