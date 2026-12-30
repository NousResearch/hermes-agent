// The gateway tags every event — and therefore every native notification —
// with the *runtime* session id (the key under which the session lives in the
// gateway's in-memory `_sessions` map). The chat route, however, is keyed by
// the *stored* session id (`stored_session_id`), which is a different value:
// a brand-new chat gets a runtime id immediately but its stored id is assigned
// when the first turn persists. Navigating to a runtime id therefore tries to
// resume a stored session that does not exist ("session not found") and
// strands the user, who experiences it as the running session being destroyed.
//
// `runtimeIdByStoredSessionId` maps stored -> runtime; this resolves the
// reverse so notification-click navigation lands on the real route. The id is
// returned unchanged when no mapping is known — it may already be a stored id
// (e.g. a notification for a session this window never opened), in which case
// the normal resume/REST lookup handles it.
export function storedSessionIdForNotification(
  id: string,
  runtimeIdByStoredSessionId: ReadonlyMap<string, string>
): string {
  for (const [storedId, runtimeId] of runtimeIdByStoredSessionId) {
    if (runtimeId === id) {
      return storedId
    }
  }

  return id
}

// A typed or pasted id of a saved chat, as opposed to a title. The shapes Hermes gives chats:
//  - `local-` + a sha256: chats started on this device (persistence/authority/bindings.py);
//  - `YYYYMMDD_HHMMSS_` + 6, 8 (messaging) or 12 (imported) hex digits (session_rules/session_ids.py);
//  - 32 hex digits.
// Lowercase only, as they are minted: the lookup ignores case but the resume does not.
const SESSION_ID_RE = /^(?:local-[a-f0-9]{64}|\d{8}_\d{6}_(?:[a-f0-9]{6}|[a-f0-9]{8}|[a-f0-9]{12})|[a-f0-9]{32})$/

export function isSessionIdCandidate(value: string): boolean {
  return SESSION_ID_RE.test(value.trim())
}
