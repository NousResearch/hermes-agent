import { atom } from 'nanostores'

/**
 * Per-session input history browse state.
 *
 * The user-text ring is **derived from the live session messages** on each
 * keypress — it is not mirrored anywhere. This keeps a single source of truth
 * and avoids the entire class of seeding/dedup bugs that come from trying to
 * keep a parallel ring in sync with submit/queue/voice paths.
 *
 * We persist the cursor, the saved draft, and the edits banked while browsing:
 *   - `cursor` — index into the derived user-text ring (0 = newest, larger = older).
 *     `-1` means "not browsing".
 *   - `draftSnapshot` — the composer text at the moment the user started
 *     browsing, so ArrowDown back to the "present" restores it.
 *   - `edits` — per entry index, the text the user had in the composer when
 *     they stepped away from that entry. Recalling history must never destroy
 *     an in-progress edit: stepping back onto an entry restores its edit.
 */
export interface SessionBrowseState {
  cursor: number
  draftSnapshot: string
  edits: Record<number, string>
}

const $perSessionBrowse = atom<Record<string, SessionBrowseState>>({})

function ensure(sessionId: string): SessionBrowseState {
  const all = { ...$perSessionBrowse.get() }
  let s = all[sessionId]

  if (!s) {
    s = { cursor: -1, draftSnapshot: '', edits: {} }
    all[sessionId] = s
    $perSessionBrowse.set(all)
  }

  return s
}

function persist() {
  $perSessionBrowse.set({ ...$perSessionBrowse.get() })
}

function valid(sessionId: string | null | undefined): sessionId is string {
  return typeof sessionId === 'string' && sessionId.length > 0
}

/**
 * Derive the user-text ring (newest first) from session messages.
 * The caller is responsible for providing already-session-scoped messages.
 */
export function deriveUserHistory<T extends { role: string }>(
  messages: readonly T[],
  getText: (m: T) => string
): string[] {
  const out: string[] = []

  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!

    if (m.role !== 'user') {
      continue
    }

    const t = getText(m).trim()

    if (t) {
      out.push(t)
    }
  }

  return out
}

/** Keep what the user changed in the entry being left. An emptied composer is not kept: clearing it must
 *  not hide the sent message. Unchanged text is not either, so it cannot stand in for another entry later. */
function bankEdit(s: SessionBrowseState, text: string, history: readonly string[]) {
  if (text.trim() && text.trim() !== history[s.cursor]) {
    s.edits[s.cursor] = text
  } else if (text.trim()) {
    delete s.edits[s.cursor]
  }
}

/**
 * Start browsing backward, or step to the next older entry.
 * Returns the text to place in the composer, or null if already at the oldest
 * entry (or the ring is empty).
 * An edit made to the entry being left is kept and restored on the way back.
 */
export function browseBackward(
  sessionId: string | null | undefined,
  currentDraft: string,
  history: readonly string[]
): string | null {
  if (!valid(sessionId) || history.length === 0) {
    return null
  }

  const s = ensure(sessionId)

  if (s.cursor === -1) {
    s.draftSnapshot = currentDraft
    s.cursor = 0
  } else {
    bankEdit(s, currentDraft, history)

    if (s.cursor >= history.length - 1) {
      persist()

      return null
    }

    s.cursor += 1
  }

  persist()

  return s.edits[s.cursor] ?? history[s.cursor]!
}

/**
 * Browse forward toward the present. When reaching the "newest" entry the
 * saved draft is restored and the cursor resets.
 * An edit made to the entry being left is kept here too.
 */
export function browseForward(
  sessionId: string | null | undefined,
  currentDraft: string,
  history: readonly string[]
): { text: string; returnedToPresent: boolean } | null {
  if (!valid(sessionId)) {
    return null
  }

  const s = ensure(sessionId)

  if (s.cursor === -1) {
    return null
  }

  bankEdit(s, currentDraft, history)

  if (s.cursor > 0) {
    s.cursor -= 1
    persist()

    return { text: s.edits[s.cursor] ?? history[s.cursor]!, returnedToPresent: false }
  }

  // At newest; moving forward restores the saved draft.
  const text = s.draftSnapshot
  s.cursor = -1
  s.draftSnapshot = ''
  persist()

  return { text, returnedToPresent: true }
}

/** Clear browse state for a session (e.g. on session switch or new submit). */
export function resetBrowseState(sessionId: string | null | undefined) {
  if (!valid(sessionId)) {
    return
  }

  const all = { ...$perSessionBrowse.get() }
  const existing = all[sessionId]

  if (!existing) {
    return
  }

  all[sessionId] = { cursor: -1, draftSnapshot: '', edits: {} }
  $perSessionBrowse.set(all)
}

/** True if the user is currently browsing history for this session. */
export function isBrowsingHistory(sessionId: string | null | undefined): boolean {
  if (!valid(sessionId)) {
    return false
  }

  const s = $perSessionBrowse.get()[sessionId]

  return s ? s.cursor >= 0 : false
}

/** Change the draft a browsing session returns to. Returns it, or null when the session is not browsing. */
export function updateBrowsedDraft(
  sessionId: string | null | undefined,
  update: (draft: string) => string
): string | null {
  if (!valid(sessionId) || !isBrowsingHistory(sessionId)) {
    return null
  }

  const s = ensure(sessionId)
  s.draftSnapshot = update(s.draftSnapshot)
  persist()

  return s.draftSnapshot
}

export { $perSessionBrowse }
