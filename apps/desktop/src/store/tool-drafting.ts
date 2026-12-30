import { atom, computed } from 'nanostores'

// The tool whose arguments the model is streaming right now, and when it
// started. Generating a large payload (a 45 KB write_file) takes seconds during
// which the tool has not begun and the transcript has nothing to say.
// Per-session because a transcript may be a tile, and a tile must never narrate
// the primary chat's work.
const keyFor = (sessionId: string | null | undefined): string => sessionId ?? ''

export interface DraftingTool {
  /** When the reply holding the call ended. The call now starts within moments, or never will. */
  closedAt?: number
  name: string
  since: number
}

/** How long a closed draft may wait for its tool to start before it counts as abandoned. A start usually follows within
 * 60 ms; the slowest of 55 measured on a real gateway, under load, took 1.4 s. */
export const DRAFT_START_GRACE_MS = 2_000

export const $draftingToolSessions = atom<Record<string, DraftingTool>>({})

/** What `sessionId` is drafting, if anything. */
export function sessionDraftingTool(sessionId: null | string) {
  return computed($draftingToolSessions, sessions => sessions[keyFor(sessionId)] ?? null)
}

export function setSessionDraftingTool(sessionId: string | null | undefined, name: string): void {
  const key = keyFor(sessionId)
  const sessions = $draftingToolSessions.get()

  if (!name) {
    if (!(key in sessions)) {
      return
    }

    const next = { ...sessions }
    delete next[key]
    $draftingToolSessions.set(next)

    return
  }

  // Re-announcing the same tool keeps the original timestamp, so the elapsed
  // count reads as one continuous wait rather than restarting. After its reply
  // closed it is a new call, not the same one.
  if (sessions[key]?.name === name && sessions[key].closedAt === undefined) {
    return
  }

  $draftingToolSessions.set({ ...sessions, [key]: { name, since: Date.now() } })
}

/** The reply that holds the draft has ended: its call is about to start, or was thrown away. */
export function closeSessionDraftingTool(sessionId: string): void {
  const sessions = $draftingToolSessions.get()
  const draft = sessions[keyFor(sessionId)]

  if (draft && draft.closedAt === undefined) {
    $draftingToolSessions.set({ ...sessions, [keyFor(sessionId)]: { ...draft, closedAt: Date.now() } })
  }
}
